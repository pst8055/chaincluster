"""Memo correlation clustering heuristic for Cosmos Hub.

Cosmos transactions support an arbitrary text ``memo`` field that is
included in the transaction body.  The most forensically significant
use of memos is for **exchange deposits**: centralised exchanges
(Binance, Coinbase, Kraken, etc.) assign each user a unique memo
(or "tag") that must be included when depositing ATOM to the
exchange's shared deposit address.

Forensic insight
----------------
1. **Same memo to same exchange** -- If two different cosmos1 addresses
   send ATOM to the same exchange deposit address with the *same* memo
   string, they almost certainly belong to the same user.  The exchange
   uses the memo to credit the correct account; sharing a memo means
   sharing an exchange account.

2. **Memo format fingerprinting** -- Different exchanges use different
   memo formats (numeric IDs, UUIDs, alphanumeric strings).  The
   format itself can help identify the exchange even if the deposit
   address is not yet labelled.

3. **Non-exchange memos** -- Some users include personal notes, wallet
   identifiers, or transaction references in memos.  While these are
   weaker signals than exchange memos, repeated distinctive memos
   across addresses suggest a relationship.

4. **Empty vs non-empty** -- The *absence* of a memo when sending to
   a known exchange address may indicate an error or a different
   deposit flow (e.g., via an aggregator).

Confidence levels
-----------------
- Same memo to same known exchange address:           0.75 - 0.80
- Same memo to same unknown-but-likely-exchange addr: 0.60 - 0.70
- Same distinctive non-exchange memo:                 0.55 - 0.65
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known Cosmos Hub exchange deposit addresses.
# These addresses receive deposits from many users, each identified
# by a unique memo/tag.
KNOWN_EXCHANGE_ADDRESSES: Dict[str, str] = {
    # Binance
    "cosmos1j20dknqqta30jpc0vrnl98l9ruw08mxrzdx0xt": "Binance",
    "cosmos1jkfnhnq40z23w57fprzcrqfqwun5ytg3wnclmg": "Binance",
    # Coinbase
    "cosmos1nm0rrq86ucezaf8uj35pq9fpw5r0lcp5wgkhnt": "Coinbase",
    "cosmos1c4gnh3hq4h2y7hcwzrm0kgzv2g28rpqfsmvyn": "Coinbase",
    # Kraken
    "cosmos1hrnl5pugag20gnu8zy3604el7svy4w4jvanz5e": "Kraken",
    "cosmos150lq0q8kkw0t3g98jma8k7jurv40a3kc7lwxz2": "Kraken",
    # Crypto.com
    "cosmos1t5u0jfg3ljsjrh2m9e47d4ny2hea7eehxrzdgd": "Crypto.com",
    # OKX
    "cosmos1p0n5j5296xhxqxw4rjq9grqhfactgrqm2ugk06": "OKX",
    # KuCoin
    "cosmos1d9ner6qemp75z5nsm3phwkqvdqyf6yzlc25zzx": "KuCoin",
    # Gate.io
    "cosmos1gf4wlksmv7hmkm0m5gk7y589e8rqyge8jr8mau": "Gate.io",
}

# Memos that are generic and should be ignored (not distinctive)
GENERIC_MEMOS: Set[str] = {
    "", "test", "memo", "transfer", "send", "deposit", "withdrawal",
    "payment", "tip", "donation", "0", "1",
}

# Confidence parameters
EXCHANGE_MEMO_CONFIDENCE = 0.80
LIKELY_EXCHANGE_MEMO_CONFIDENCE = 0.65
DISTINCTIVE_MEMO_CONFIDENCE = 0.55
PER_OCCURRENCE_BONUS = 0.03
MAX_EXCHANGE_CONFIDENCE = 0.80
MAX_GENERAL_CONFIDENCE = 0.65

# Minimum memo length to be considered "distinctive"
MIN_DISTINCTIVE_MEMO_LENGTH = 4

# If more than this many unique senders use the same
# (address, memo) pair, it is suspicious (likely an exchange address
# we have not labelled yet).
LIKELY_EXCHANGE_THRESHOLD = 5


class CosmosMemoHeuristic(BaseHeuristic):
    """Cluster Cosmos addresses based on transaction memo field correlation.

    Examines the ``memo`` field in Cosmos transactions to identify
    addresses that:
    - Deposit to the same exchange with the same memo/tag
    - Use the same distinctive memo string across transactions

    Parameters
    ----------
    known_exchanges : dict, optional
        Override the default mapping of exchange addresses to names.
    generic_memos : set, optional
        Override the default set of generic (non-distinctive) memos.
    """

    def __init__(
        self,
        known_exchanges: Dict[str, str] | None = None,
        generic_memos: Set[str] | None = None,
    ) -> None:
        self._known_exchanges = known_exchanges or KNOWN_EXCHANGE_ADDRESSES
        self._generic_memos = generic_memos or GENERIC_MEMOS

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "cosmos_memo_correlation"

    @property
    def chain(self) -> str:
        return "cosmos"

    @property
    def description(self) -> str:
        return (
            "Clusters Cosmos addresses that send transactions with the "
            "same memo to the same exchange or destination, indicating "
            "likely common ownership of an exchange account."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """A single transaction with a memo cannot reveal cross-address
        correlation on its own.  Returns an empty list; use
        :meth:`analyze_transactions` instead."""
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Cosmos transactions for memo correlation.

        Builds a mapping of (destination, memo) -> list of senders,
        then generates merge proposals for senders sharing the same
        memo to the same destination.
        """
        # (destination_address, memo) -> list of send records
        memo_map: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", True):
                continue

            memo = tx.get("memo", "").strip()
            if not memo:
                continue

            # Skip generic/common memos
            if memo.lower() in self._generic_memos:
                continue

            sender = tx.get("sender", "")
            if not sender:
                continue

            # Find destination addresses from outputs or messages
            destinations = set()
            for output in tx.get("outputs", []):
                dest = output.get("address", "")
                if dest and dest != sender:
                    destinations.add(dest)

            # Also check MsgSend messages
            for msg in tx.get("messages", []):
                to_addr = msg.get("to_address", "")
                if to_addr and to_addr != sender:
                    destinations.add(to_addr)

                # IBC transfers: receiver as destination
                receiver = msg.get("receiver", "")
                if receiver and receiver != sender:
                    destinations.add(receiver)

            for dest in destinations:
                memo_map[(dest, memo)].append({
                    "sender": sender,
                    "destination": dest,
                    "memo": memo,
                    "txid": tx.get("txid", ""),
                    "block_time": tx.get("block_time"),
                    "amount": tx.get("fee", 0),
                })

        return self._find_memo_correlations(memo_map)

    # ------------------------------------------------------------------ #
    # Core detection logic
    # ------------------------------------------------------------------ #

    def _find_memo_correlations(
        self,
        memo_map: Dict[Tuple[str, str], List[dict]],
    ) -> List[MergeProposal]:
        """Generate merge proposals from correlated memo usage."""
        proposals: List[MergeProposal] = []

        for (dest, memo), records in memo_map.items():
            # Group by sender
            sender_records: Dict[str, List[dict]] = defaultdict(list)
            for rec in records:
                sender_records[rec["sender"]].append(rec)

            unique_senders = sorted(sender_records.keys())
            if len(unique_senders) < 2:
                continue

            # Determine confidence based on destination type
            is_known_exchange = dest in self._known_exchanges
            exchange_name = self._known_exchanges.get(dest, "")

            # Detect likely-exchange addresses (many unique senders with memos)
            is_likely_exchange = (
                not is_known_exchange
                and len(unique_senders) >= LIKELY_EXCHANGE_THRESHOLD
            )

            # Assess memo distinctiveness
            is_distinctive = (
                len(memo) >= MIN_DISTINCTIVE_MEMO_LENGTH
                and memo.lower() not in self._generic_memos
            )

            if not is_distinctive:
                continue

            # Base confidence
            if is_known_exchange:
                base_conf = EXCHANGE_MEMO_CONFIDENCE
                max_conf = MAX_EXCHANGE_CONFIDENCE
            elif is_likely_exchange:
                base_conf = LIKELY_EXCHANGE_MEMO_CONFIDENCE
                max_conf = MAX_GENERAL_CONFIDENCE
            else:
                base_conf = DISTINCTIVE_MEMO_CONFIDENCE
                max_conf = MAX_GENERAL_CONFIDENCE

            # Generate pairwise proposals
            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    addr_a = unique_senders[i]
                    addr_b = unique_senders[j]

                    # Bonus for multiple occurrences from each address
                    occurrences = min(
                        len(sender_records[addr_a]),
                        len(sender_records[addr_b]),
                    )
                    confidence = min(
                        max_conf,
                        base_conf + PER_OCCURRENCE_BONUS * (occurrences - 1),
                    )

                    # Reference txid
                    ref_txid = (
                        sender_records[addr_a][0].get("txid", "")
                        or sender_records[addr_b][0].get("txid", "")
                    )

                    # Build reasoning
                    if is_known_exchange:
                        reasoning = (
                            f"Both addresses deposited to {exchange_name} "
                            f"({dest[:16]}...) with memo '{memo[:32]}'"
                            f"{'...' if len(memo) > 32 else ''}. "
                            f"Same exchange deposit memo strongly indicates "
                            f"common ownership."
                        )
                    elif is_likely_exchange:
                        reasoning = (
                            f"Both addresses sent to likely exchange address "
                            f"({dest[:16]}...) with memo '{memo[:32]}'"
                            f"{'...' if len(memo) > 32 else ''}. "
                            f"Shared deposit memo suggests common exchange "
                            f"account."
                        )
                    else:
                        reasoning = (
                            f"Both addresses sent to {dest[:16]}... with "
                            f"identical distinctive memo '{memo[:32]}'"
                            f"{'...' if len(memo) > 32 else ''}. "
                            f"Shared memo suggests a relationship."
                        )

                    proposals.append(MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=round(confidence, 3),
                        heuristic=self.name,
                        tx_id=ref_txid,
                        chain=self.chain,
                        reasoning=reasoning,
                        metadata={
                            "pattern": "memo_correlation",
                            "destination": dest,
                            "memo": memo,
                            "is_known_exchange": is_known_exchange,
                            "exchange_name": exchange_name,
                            "is_likely_exchange": is_likely_exchange,
                            "occurrences_a": len(sender_records[addr_a]),
                            "occurrences_b": len(sender_records[addr_b]),
                        },
                    ))

        return proposals
