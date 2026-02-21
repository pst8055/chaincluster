"""Memo Correlation clustering heuristic for Hedera Hashgraph.

Hedera transactions support an optional **memo** field (a UTF-8 string
up to 100 bytes, stored as base64 in the Mirror Node API).  Exchanges
and custodians use this field to identify individual users, similar to
Stellar memos and XRP destination tags.

Forensic insight
----------------
1. **Same memo to same exchange** -- If two accounts send HBAR to the
   same exchange account with the same memo, those accounts very likely
   belong to the same exchange customer.

2. **Deposit-then-withdrawal correlation** -- If account A deposits to
   exchange E, and shortly after E sends to account B, there is a
   weaker link between A and B as the same exchange customer.

3. **Memo pattern analysis** -- Some entities use structured memos
   (e.g. UUIDs, sequential IDs, or prefixed strings).  Accounts sharing
   the same memo format pattern may be related.

Confidence levels
-----------------
- Same memo to same exchange account:    0.60 - 0.80
- Deposit/withdrawal temporal match:     0.55 - 0.70

Known exchange accounts
-----------------------
A representative set of Hedera exchange deposit accounts is included.
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple
import base64

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Well-known Hedera exchange deposit accounts
# ---------------------------------------------------------------------------

KNOWN_EXCHANGE_ACCOUNTS: Dict[str, str] = {
    "0.0.362440": "Binance",
    "0.0.340571": "Binance Hot",
    "0.0.47819": "Coinbase",
    "0.0.612888": "Coinbase Prime",
    "0.0.68078": "Crypto.com",
    "0.0.71590": "OKX",
    "0.0.127311": "Bittrex",
    "0.0.97676": "Gate.io",
    "0.0.2807805": "Upbit",
    "0.0.838151": "MEXC",
    "0.0.200000": "Huobi",
}

# Confidence constants
SAME_MEMO_BASE = 0.60
SAME_MEMO_MAX = 0.80
DEPOSIT_WITHDRAWAL_BASE = 0.55
DEPOSIT_WITHDRAWAL_MAX = 0.70

# Time window for deposit/withdrawal correlation (seconds)
DEPOSIT_WITHDRAWAL_WINDOW = 86400  # 24 hours


def _decode_memo(memo_base64: str) -> str:
    """Decode a base64-encoded memo field to UTF-8 string.

    Returns empty string if decoding fails.
    """
    if not memo_base64:
        return ""
    try:
        decoded = base64.b64decode(memo_base64)
        return decoded.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


class HederaMemoHeuristic(BaseHeuristic):
    """Cluster Hedera accounts based on shared memo usage.

    Examines transaction memos sent to known exchange accounts and
    correlates senders that use the same memo.

    Parameters
    ----------
    exchange_accounts : dict, optional
        Override the default known exchange account mapping.  Keys are
        Hedera account IDs (0.0.X); values are exchange names.
    """

    def __init__(
        self,
        exchange_accounts: Dict[str, str] | None = None,
    ) -> None:
        self._exchanges = exchange_accounts or KNOWN_EXCHANGE_ACCOUNTS

    @property
    def name(self) -> str:
        return "hedera_memo_correlation"

    @property
    def chain(self) -> str:
        return "hedera"

    @property
    def description(self) -> str:
        return (
            "Clusters Hedera accounts that send to the same exchange "
            "account with the same memo, indicating they belong to "
            "the same exchange customer."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single-transaction analysis cannot reveal memo correlation.
        Use analyze_transactions for meaningful results."""
        return []

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Hedera transactions for memo correlation.

        Returns merge proposals from:
        1. Same memo to same exchange correlation
        2. Deposit-then-withdrawal temporal correlation
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_same_memo_senders(txs))
        proposals.extend(self._detect_deposit_withdrawal(txs))
        return proposals

    def _detect_same_memo_senders(self, txs: list) -> List[MergeProposal]:
        """Find accounts that send to the same exchange with the same memo."""
        # Key: (exchange_account, memo) -> list of sender records
        memo_groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", True):
                continue

            memo_raw = tx.get("memo", "")
            memo_text = _decode_memo(memo_raw)
            if not memo_text:
                continue

            sender = tx.get("sender", "")
            if not sender or sender in self._exchanges:
                continue

            # Check if any output goes to a known exchange
            for output in tx.get("outputs", []):
                dest = output.get("address", "")
                if dest in self._exchanges:
                    group_key = (dest, memo_text)
                    memo_groups[group_key].append({
                        "sender": sender,
                        "txid": tx.get("txid", ""),
                        "block_time": tx.get("block_time"),
                        "memo": memo_text,
                    })

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for (exchange_acct, memo), entries in memo_groups.items():
            unique_senders = sorted({e["sender"] for e in entries})
            if len(unique_senders) < 2:
                continue

            exchange_name = self._exchanges.get(exchange_acct, "unknown exchange")
            confidence = min(
                SAME_MEMO_MAX,
                SAME_MEMO_BASE + 0.04 * (len(unique_senders) - 2),
            )

            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    pair = (unique_senders[i], unique_senders[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=entries[0]["txid"],
                            chain=self.chain,
                            reasoning=(
                                f"Both accounts sent HBAR to {exchange_name} "
                                f"({exchange_acct}) with memo "
                                f"\"{memo[:32]}...\" -- likely same customer."
                            ),
                            metadata={
                                "pattern": "same_memo_correlation",
                                "exchange_account": exchange_acct,
                                "exchange_name": exchange_name,
                                "memo": memo,
                                "sender_count": len(unique_senders),
                            },
                        )
                    )

        return proposals

    def _detect_deposit_withdrawal(self, txs: list) -> List[MergeProposal]:
        """Link depositors with withdrawal recipients at the same exchange."""
        deposits: Dict[str, List[dict]] = defaultdict(list)
        withdrawals: Dict[str, List[dict]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", True):
                continue

            sender = tx.get("sender", "")
            block_time = tx.get("block_time")
            if not sender or block_time is None:
                continue

            memo_raw = tx.get("memo", "")
            memo_text = _decode_memo(memo_raw)

            for output in tx.get("outputs", []):
                dest = output.get("address", "")
                if dest in self._exchanges and sender not in self._exchanges:
                    deposits[dest].append({
                        "sender": sender,
                        "txid": tx.get("txid", ""),
                        "block_time": block_time,
                        "memo": memo_text,
                    })

            if sender in self._exchanges:
                for output in tx.get("outputs", []):
                    recipient = output.get("address", "")
                    if recipient and recipient not in self._exchanges:
                        withdrawals[sender].append({
                            "recipient": recipient,
                            "txid": tx.get("txid", ""),
                            "block_time": block_time,
                        })

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for exchange_acct in set(deposits.keys()) & set(withdrawals.keys()):
            exchange_name = self._exchanges.get(exchange_acct, "unknown exchange")

            for deposit in deposits[exchange_acct]:
                depositor = deposit["sender"]
                deposit_time = deposit["block_time"]

                for withdrawal in withdrawals[exchange_acct]:
                    recipient = withdrawal["recipient"]
                    withdrawal_time = withdrawal["block_time"]

                    time_delta = withdrawal_time - deposit_time
                    if time_delta < 0 or time_delta > DEPOSIT_WITHDRAWAL_WINDOW:
                        continue
                    if depositor == recipient:
                        continue

                    pair = tuple(sorted((depositor, recipient)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    time_factor = 1.0 - (time_delta / DEPOSIT_WITHDRAWAL_WINDOW)
                    confidence = (
                        DEPOSIT_WITHDRAWAL_BASE
                        + time_factor * (DEPOSIT_WITHDRAWAL_MAX - DEPOSIT_WITHDRAWAL_BASE)
                    )

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=deposit["txid"],
                            chain=self.chain,
                            reasoning=(
                                f"Account {depositor[:12]}... deposited to "
                                f"{exchange_name}, and {recipient[:12]}... "
                                f"received withdrawal {time_delta}s later."
                            ),
                            metadata={
                                "pattern": "deposit_withdrawal_correlation",
                                "exchange_account": exchange_acct,
                                "exchange_name": exchange_name,
                                "deposit_txid": deposit["txid"],
                                "withdrawal_txid": withdrawal["txid"],
                                "time_delta_seconds": time_delta,
                                "deposit_memo": deposit["memo"],
                            },
                        )
                    )

        return proposals

    def is_known_exchange(self, account_id: str) -> bool:
        """Return True if *account_id* is a known exchange account."""
        return account_id in self._exchanges

    def get_exchange_name(self, account_id: str) -> str:
        """Return the exchange name for *account_id*, or empty string."""
        return self._exchanges.get(account_id, "")
