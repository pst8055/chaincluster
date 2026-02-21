"""Destination Tag clustering heuristic for XRP Ledger.

XRP destination tags are numeric identifiers attached to payments that
allow exchanges and hosted wallets to distinguish individual users
sharing a single XRP address.  When a user deposits XRP to an
exchange, the exchange provides a unique destination tag so it can
credit the correct account.

Forensic insight
----------------
1. **Same destination tag, same entity** -- If multiple XRP addresses
   send payments to the same exchange address using the *same*
   destination tag, those sending addresses very likely belong to the
   same entity.  The exchange assigned that tag to one customer.

2. **Deposit-then-withdrawal correlation** -- If address A sends to an
   exchange with destination tag X, and later the exchange sends back
   to address B (often without a tag, or with a source tag), there is
   a weaker but still meaningful link between A and B as the same
   exchange customer.

Confidence levels
-----------------
- Same destination tag to same exchange:  0.70 - 0.80
- Deposit/withdrawal temporal correlation: 0.60 - 0.70

Known exchange addresses
------------------------
A small illustrative set of well-known XRP exchange addresses is
included.  Production deployments should ingest a comprehensive
address-tag database.
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known XRP exchange deposit addresses (public attribution).
# This is a representative subset -- production systems should
# maintain a full, regularly-updated mapping.
KNOWN_EXCHANGE_ADDRESSES: Dict[str, str] = {
    "rEb8TK3gBgk5auZkwc6sHnwrGVJH8DuaLh": "Binance",
    "rNxp4h8apvRis6mJf9Sh8C6iRxfrDWN7AV": "Binance Cold",
    "rLHzPsX6oXkzU2qL12kHCH8G8cnZv1rBJh": "Bitstamp",
    "rDsbeomae4FXwgQTJp9Rs64Qg9vDiTCdBv": "Bitstamp Hot",
    "rN7n3473SaZBCG4dFL83w7p1W9cgZw6gYj": "Coinbase",
    "rw2ciyaNshpHe7bCHo4bRHq4pqMDcdBo2B": "Coinbase Pro",
    "rLNaPoKeeBjZe2qs6x52yVPnpFXgMRKGQZ": "Coinbase Cold",
    "rGDreBvnHrX1get7na3J4oowN19ny4GzFn": "Kraken",
    "rLW9gnQo3BQhU6igk5keqYnH3TVrCxGRzm": "Kraken Hot",
    "rPVMhWBsfF9iMXYj3aAzJVkPDTFNSyWdKy": "Huobi",
    "r9cZA1mLK5R5Am25ArfXFmqgNwjZgnfk59": "Ripple",
    "rfkE1aSy9G8Upk4JssnwBxhEv5p4mn2KTy": "OKX",
    "rU2mEJSLqBRkYLVTv55rFTgQajkLTnT6mA": "Bittrex",
    "raQwCVAJVqjrVm1Nj5SFRcX8i22BhdC9WA": "Gate.io",
}

# Confidence constants
SAME_TAG_BASE_CONFIDENCE = 0.70
SAME_TAG_MAX_CONFIDENCE = 0.80
DEPOSIT_WITHDRAWAL_BASE_CONFIDENCE = 0.60
DEPOSIT_WITHDRAWAL_MAX_CONFIDENCE = 0.70

# Time window for deposit-then-withdrawal correlation (seconds)
DEPOSIT_WITHDRAWAL_WINDOW = 86400  # 24 hours


class DestinationTagHeuristic(BaseHeuristic):
    """Cluster XRP addresses based on shared destination tag usage.

    Examines payment transactions to known exchange addresses and
    correlates senders that use the same destination tag.  Also
    detects deposit-then-withdrawal patterns linking depositors
    with subsequent withdrawal recipients.

    Parameters
    ----------
    exchange_addresses : dict, optional
        Override the default known exchange address mapping.  Keys are
        XRP r-addresses; values are human-readable exchange names.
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
        return "xrp_destination_tag"

    @property
    def chain(self) -> str:
        return "xrp"

    @property
    def description(self) -> str:
        return (
            "Clusters XRP addresses that send to the same exchange "
            "address using the same destination tag, indicating they "
            "belong to the same exchange customer."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Minimal single-tx analysis.

        A single transaction cannot reveal destination-tag correlation
        on its own (we need at least two transactions sharing a tag).
        Returns an empty list; use :meth:`analyze_transactions` for
        meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis -- primary entry point
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of XRP transactions for destination tag patterns.

        Returns merge proposals from:
        1. Same destination tag correlation
        2. Deposit-then-withdrawal correlation
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_same_tag_senders(txs))
        proposals.extend(self._detect_deposit_withdrawal(txs))
        return proposals

    # ------------------------------------------------------------------ #
    # Same destination tag detection
    # ------------------------------------------------------------------ #

    def _detect_same_tag_senders(self, txs: list) -> List[MergeProposal]:
        """Find addresses that send to the same exchange with the same tag.

        Groups payments by (exchange_address, destination_tag) and
        proposes merging all senders within each group.
        """
        # Key: (exchange_address, destination_tag) -> list of sender addresses + tx info
        tag_groups: Dict[Tuple[str, int], List[dict]] = defaultdict(list)

        for tx in txs:
            if not self._is_exchange_payment(tx):
                continue

            destination = tx.get("destination", "")
            dest_tag = tx.get("destination_tag")
            sender = tx.get("sender", "")

            if dest_tag is None or not sender or not destination:
                continue

            tag_groups[(destination, dest_tag)].append({
                "sender": sender,
                "txid": tx.get("txid", ""),
                "block_time": tx.get("block_time"),
                "amount": tx.get("delivered_amount", tx.get("amount", {})),
            })

        # Generate proposals for groups with multiple distinct senders
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for (exchange_addr, tag), entries in tag_groups.items():
            unique_senders = sorted({e["sender"] for e in entries})
            if len(unique_senders) < 2:
                continue

            exchange_name = self._exchanges.get(exchange_addr, "unknown exchange")

            # Confidence scales with the number of matching senders
            # (more senders using the same tag = stronger evidence)
            confidence = min(
                SAME_TAG_MAX_CONFIDENCE,
                SAME_TAG_BASE_CONFIDENCE + 0.02 * (len(unique_senders) - 2),
            )

            # Propose merging every pair of senders
            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    pair = (unique_senders[i], unique_senders[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # Use the txid of the first entry as reference
                    ref_txid = entries[0]["txid"]

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=confidence,
                            heuristic=self.name,
                            tx_id=ref_txid,
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses sent XRP to {exchange_name} "
                                f"({exchange_addr[:12]}...) using destination "
                                f"tag {tag} -- likely the same exchange customer."
                            ),
                            metadata={
                                "pattern": "same_destination_tag",
                                "exchange_address": exchange_addr,
                                "exchange_name": exchange_name,
                                "destination_tag": tag,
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
        # Collect deposits and withdrawals per exchange
        deposits: Dict[str, List[dict]] = defaultdict(list)   # exchange -> list
        withdrawals: Dict[str, List[dict]] = defaultdict(list)  # exchange -> list

        for tx in txs:
            if tx.get("tx_type") != "Payment":
                continue
            if not tx.get("success", True):
                continue

            sender = tx.get("sender", "")
            destination = tx.get("destination", "")
            block_time = tx.get("block_time")

            if not sender or not destination or block_time is None:
                continue

            # Deposit: sender -> exchange
            if destination in self._exchanges and sender not in self._exchanges:
                deposits[destination].append({
                    "sender": sender,
                    "txid": tx.get("txid", ""),
                    "block_time": block_time,
                    "destination_tag": tx.get("destination_tag"),
                })

            # Withdrawal: exchange -> recipient
            if sender in self._exchanges and destination not in self._exchanges:
                withdrawals[sender].append({
                    "recipient": destination,
                    "txid": tx.get("txid", ""),
                    "block_time": block_time,
                    "source_tag": tx.get("source_tag"),
                })

        # Correlate deposits with subsequent withdrawals at the same exchange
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

                    # Withdrawal must come after deposit, within the window
                    time_delta = withdrawal_time - deposit_time
                    if time_delta < 0 or time_delta > DEPOSIT_WITHDRAWAL_WINDOW:
                        continue

                    # Don't link an address to itself
                    if depositor == recipient:
                        continue

                    pair = tuple(sorted((depositor, recipient)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # Confidence increases when the time gap is smaller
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
                                f"Address {depositor[:12]}... deposited to "
                                f"{exchange_name}, and {recipient[:12]}... "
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
                                "deposit_tag": deposit["destination_tag"],
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _is_exchange_payment(self, tx: dict) -> bool:
        """Return True if *tx* is a successful Payment to a known exchange."""
        if tx.get("tx_type") != "Payment":
            return False
        if not tx.get("success", True):
            return False
        destination = tx.get("destination", "")
        return destination in self._exchanges

    def is_known_exchange(self, address: str) -> bool:
        """Return True if *address* is in the known exchange address set."""
        return address in self._exchanges

    def get_exchange_name(self, address: str) -> str:
        """Return the exchange name for *address*, or empty string."""
        return self._exchanges.get(address, "")
