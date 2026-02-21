"""Memo Correlation clustering heuristic for Stellar (XLM).

On the Stellar network, exchanges typically use a single deposit address
and require users to attach a unique **memo** (text or numeric ID) to
identify which customer made the deposit.  This creates a powerful
forensic signal:

    If two distinct Stellar addresses send payments to the **same
    exchange address** with the **same memo**, those addresses very
    likely belong to the same entity (the exchange assigned that memo
    to one customer).

Memo types
----------
Stellar supports four memo types attached at the transaction level:

- ``text``   -- UTF-8 string, max 28 bytes (most common for exchanges)
- ``id``     -- unsigned 64-bit integer
- ``hash``   -- 32-byte hash (SHA-256)
- ``return`` -- 32-byte hash (used for refund routing)

Exchanges almost exclusively use ``text`` and ``id`` memos.

Confidence levels
-----------------
- Same memo (text/id) to same exchange address:  0.65 - 0.85
- Deposit-then-withdrawal temporal correlation:  0.60 - 0.75

Known exchange addresses
------------------------
A representative set of well-known Stellar exchange deposit addresses
is included.  Production deployments should ingest a comprehensive,
regularly-updated exchange address database.
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Well-known Stellar exchange deposit addresses
# ---------------------------------------------------------------------------

KNOWN_EXCHANGE_ADDRESSES: Dict[str, str] = {
    # Binance
    "GCO2IP3MJNUOKS4PUDI4C7LGGMQDJGXG3COYX3WSB4HHNAHKYV5YL3VC": "Binance",
    # Coinbase
    "GB6YPGW5JFMMP2QB2USQ33EUWTXVL4ZT5ITUNCY3YKVWOJPP57CANOF3": "Coinbase",
    # Kraken
    "GA2HGBJIJKI6O4XEM7CZWY5PS6GKSXL6D34ERAJYQSPYA6X6AI7HYW36": "Kraken",
    # Bitfinex
    "GDV4KECLSZLKRVG4IRCUVUQMXCNRGQYUAHICD4M3S7IGNHOPBXQBHLED": "Bitfinex",
    # Huobi
    "GCEGERI7COJYNNID6CYSIJ6YAGIC3SCISQNMCMAXDP5AFRBG6DCNKFAD": "Huobi",
    # OKX (formerly OKEx)
    "GCZYLNGU27HJZBHPEMZMPBR3BEF2FCBOPJSHYPBA7JBDGFBQSAEVA3SJ": "OKX",
    # Bitstamp
    "GC5LOR3BK6KIOK7GKAUD5EGHQCMFOGHJTC7I3ELB66PTDFNZI13V3MQD": "Bitstamp",
    # Upbit
    "GCVHEKSRASJBD6O2Z532LWH4N2ZLCBVDLLTLKSYCSMBLOYTNMEEGUARD": "Upbit",
    # Crypto.com
    "GDOPDMAB6HXIITXCPTG7KPYP5KHDZ7TCHAHVP7YJPFIMMZGISQMJHFQD": "Crypto.com",
    # Lobstr
    "GCEGK2TVHBNEU6C2GUGIYTD7KPHV2JBMCS2CC5QJVW6376XJRIAAAALP": "Lobstr",
}

# Confidence constants
SAME_MEMO_BASE_CONFIDENCE = 0.65
SAME_MEMO_MAX_CONFIDENCE = 0.85
DEPOSIT_WITHDRAWAL_BASE_CONFIDENCE = 0.60
DEPOSIT_WITHDRAWAL_MAX_CONFIDENCE = 0.75

# Time window for deposit/withdrawal correlation (seconds)
DEPOSIT_WITHDRAWAL_WINDOW = 86400  # 24 hours


class MemoCorrelationHeuristic(BaseHeuristic):
    """Cluster Stellar addresses based on shared memo usage.

    Examines payment transactions to known exchange addresses and
    correlates senders that use the same memo.  Also detects
    deposit-then-withdrawal patterns linking depositors with
    subsequent withdrawal recipients.

    Parameters
    ----------
    exchange_addresses : dict, optional
        Override the default known exchange address mapping.  Keys are
        Stellar G-addresses; values are human-readable exchange names.
    """

    def __init__(
        self,
        exchange_addresses: Dict[str, str] | None = None,
    ) -> None:
        self._exchanges = exchange_addresses or KNOWN_EXCHANGE_ADDRESSES

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "stellar_memo_correlation"

    @property
    def chain(self) -> str:
        return "stellar"

    @property
    def description(self) -> str:
        return (
            "Clusters Stellar addresses that send to the same exchange "
            "address using the same memo (text or id), indicating they "
            "belong to the same exchange customer."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """A single transaction cannot reveal memo correlation on its own.

        Memo correlation requires comparing across multiple transactions
        to the same exchange.  Use :meth:`analyze_transactions` for
        meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis -- primary entry point
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Stellar transactions for memo correlation patterns.

        Returns merge proposals from:
        1. Same memo to same exchange correlation
        2. Deposit-then-withdrawal temporal correlation
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_same_memo_senders(txs))
        proposals.extend(self._detect_deposit_withdrawal(txs))
        return proposals

    # ------------------------------------------------------------------ #
    # Same memo detection
    # ------------------------------------------------------------------ #

    def _detect_same_memo_senders(self, txs: list) -> List[MergeProposal]:
        """Find addresses that send to the same exchange with the same memo.

        Groups payments by (exchange_address, memo_type, memo_value) and
        proposes merging all senders within each group.
        """
        # Key: (exchange_address, memo_type, memo_value) -> list of sender records
        memo_groups: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)

        for tx in txs:
            if not self._is_exchange_payment(tx):
                continue

            memo = tx.get("memo", {})
            memo_type = memo.get("memo_type", "none")
            memo_value = memo.get("memo_value", "")

            # Only text and id memos are meaningful for correlation
            if memo_type not in ("text", "id"):
                continue
            if not memo_value or memo_value.strip() == "":
                continue

            sender = tx.get("sender", "")
            if not sender:
                continue

            # Determine the exchange destination from outputs
            destination = self._get_exchange_destination(tx)
            if not destination:
                continue

            group_key = (destination, memo_type, memo_value.strip())
            memo_groups[group_key].append({
                "sender": sender,
                "txid": tx.get("txid", ""),
                "block_time": tx.get("block_time"),
                "memo_type": memo_type,
                "memo_value": memo_value.strip(),
            })

        # Generate proposals for groups with multiple distinct senders
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for (exchange_addr, memo_type, memo_value), entries in memo_groups.items():
            unique_senders = sorted({e["sender"] for e in entries})
            if len(unique_senders) < 2:
                continue

            exchange_name = self._exchanges.get(exchange_addr, "unknown exchange")

            # Confidence scales with the number of matching senders
            confidence = min(
                SAME_MEMO_MAX_CONFIDENCE,
                SAME_MEMO_BASE_CONFIDENCE + 0.04 * (len(unique_senders) - 2),
            )

            # Propose merging every pair of senders
            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    pair = (unique_senders[i], unique_senders[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    ref_txid = entries[0]["txid"]

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=ref_txid,
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses sent XLM to {exchange_name} "
                                f"({exchange_addr[:16]}...) with {memo_type} "
                                f"memo \"{memo_value}\" -- likely the same "
                                f"exchange customer."
                            ),
                            metadata={
                                "pattern": "same_memo_correlation",
                                "exchange_address": exchange_addr,
                                "exchange_name": exchange_name,
                                "memo_type": memo_type,
                                "memo_value": memo_value,
                                "sender_count": len(unique_senders),
                                "all_senders": unique_senders,
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Deposit-then-withdrawal detection
    # ------------------------------------------------------------------ #

    def _detect_deposit_withdrawal(self, txs: list) -> List[MergeProposal]:
        """Link depositors with withdrawal recipients at the same exchange.

        If address A deposits to exchange E within a time window, and
        exchange E later sends to address B within the same window,
        propose a weak link between A and B.
        """
        deposits: Dict[str, List[dict]] = defaultdict(list)
        withdrawals: Dict[str, List[dict]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", True):
                continue

            sender = tx.get("sender", "")
            block_time = tx.get("block_time")
            if not sender or block_time is None:
                continue

            # Check outputs for exchange destinations (deposit)
            for output in tx.get("outputs", []):
                dest = output.get("address", "")
                if dest in self._exchanges and sender not in self._exchanges:
                    memo = tx.get("memo", {})
                    deposits[dest].append({
                        "sender": sender,
                        "txid": tx.get("txid", ""),
                        "block_time": block_time,
                        "memo_type": memo.get("memo_type", "none"),
                        "memo_value": memo.get("memo_value", ""),
                    })

            # Check if sender is exchange (withdrawal)
            if sender in self._exchanges:
                for output in tx.get("outputs", []):
                    recipient = output.get("address", "")
                    if recipient and recipient not in self._exchanges:
                        withdrawals[sender].append({
                            "recipient": recipient,
                            "txid": tx.get("txid", ""),
                            "block_time": block_time,
                        })

        # Correlate deposits with subsequent withdrawals
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for exchange_addr in set(deposits.keys()) & set(withdrawals.keys()):
            exchange_name = self._exchanges.get(exchange_addr, "unknown exchange")

            for deposit in deposits[exchange_addr]:
                depositor = deposit["sender"]
                deposit_time = deposit["block_time"]

                for withdrawal in withdrawals[exchange_addr]:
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
                        DEPOSIT_WITHDRAWAL_BASE_CONFIDENCE
                        + time_factor * (
                            DEPOSIT_WITHDRAWAL_MAX_CONFIDENCE
                            - DEPOSIT_WITHDRAWAL_BASE_CONFIDENCE
                        )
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
                                f"Address {depositor[:16]}... deposited to "
                                f"{exchange_name}, and {recipient[:16]}... "
                                f"received a withdrawal {time_delta}s later -- "
                                f"possible same exchange customer."
                            ),
                            metadata={
                                "pattern": "deposit_withdrawal_correlation",
                                "exchange_address": exchange_addr,
                                "exchange_name": exchange_name,
                                "deposit_txid": deposit["txid"],
                                "withdrawal_txid": withdrawal["txid"],
                                "time_delta_seconds": time_delta,
                                "deposit_memo_type": deposit["memo_type"],
                                "deposit_memo_value": deposit["memo_value"],
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _is_exchange_payment(self, tx: dict) -> bool:
        """Return True if *tx* is a successful transaction to a known exchange."""
        if not tx.get("success", True):
            return False
        for output in tx.get("outputs", []):
            if output.get("address", "") in self._exchanges:
                return True
        return False

    def _get_exchange_destination(self, tx: dict) -> str:
        """Return the exchange address from the transaction outputs, or empty string."""
        for output in tx.get("outputs", []):
            addr = output.get("address", "")
            if addr in self._exchanges:
                return addr
        return ""

    def is_known_exchange(self, address: str) -> bool:
        """Return True if *address* is in the known exchange address set."""
        return address in self._exchanges

    def get_exchange_name(self, address: str) -> str:
        """Return the exchange name for *address*, or empty string."""
        return self._exchanges.get(address, "")
