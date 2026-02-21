"""Cross-chain bridge correlation heuristic.

When a user bridges assets from one chain to another, the deposit on the
source chain and the withdrawal on the destination chain are causally
linked.  By matching deposits and withdrawals to known bridge contracts
-- filtered by amount similarity and temporal proximity -- we can propose
that the source-chain sender and destination-chain recipient are the
same entity.
"""

from typing import Dict, List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known bridge contract addresses (Ethereum mainnet).
KNOWN_BRIDGES: Dict[str, str] = {
    "0x3ee18B2214AFF97000D974cf647E7C347E8fa585": "Wormhole",
    "0x40ec5B33f54e0E8A33A975908C5BA1c14e5BbbDf": "Polygon Bridge",
    "0x99C9fc46f92E8a1c0deC1b1747d010903E884bE1": "Optimism Bridge",
    "0x3154Cf16ccdb4C6d922629664174b904d80F2C35": "Base Bridge",
}

# Lowercase lookup for case-insensitive matching
_BRIDGE_LOOKUP: Dict[str, str] = {
    addr.lower(): name for addr, name in KNOWN_BRIDGES.items()
}

# Default time window for correlating bridge deposits with withdrawals
DEFAULT_TIME_WINDOW = 3600  # seconds


class BridgeCorrelationHeuristic(BaseHeuristic):
    """Correlate cross-chain bridge deposits and withdrawals.

    This heuristic identifies transactions that interact with known
    bridge contracts and, given transaction sets from both the source
    and destination chains, proposes entity links between the sender
    on the source chain and the recipient on the destination chain.
    """

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "cross_chain_bridge_correlation"

    @property
    def chain(self) -> str:
        return "crosschain"

    @property
    def description(self) -> str:
        return (
            "Link addresses across chains by correlating bridge "
            "deposits and withdrawals via amount and timing."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Check if *tx* interacts with a known bridge contract.

        For a single-chain transaction this can only flag the bridge
        interaction; cross-chain linking requires
        :meth:`correlate_bridge_transfers`.
        """
        proposals: List[MergeProposal] = []
        interaction = self._identify_bridge_interaction(tx)
        if interaction is None:
            return proposals

        txid = tx.get("hash", tx.get("txid", ""))
        sender = tx.get("from", "")
        recipient = tx.get("to", "")

        # If both sender and recipient are identified, propose a link
        # through the bridge (low confidence -- single-chain only).
        if sender and recipient and sender.lower() != recipient.lower():
            proposals.append(
                MergeProposal(
                    address_a=sender,
                    address_b=recipient,
                    confidence=0.40,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Transaction {txid} interacts with "
                        f"{interaction['bridge_name']} bridge "
                        f"({interaction['direction']}, "
                        f"value={interaction['value']})"
                    ),
                    metadata=interaction,
                )
            )

        return proposals

    def correlate_bridge_transfers(
        self,
        source_txs: list,
        dest_txs: list,
        time_window: int = DEFAULT_TIME_WINDOW,
    ) -> List[MergeProposal]:
        """Match bridge deposits on the source chain with withdrawals
        on the destination chain.

        Matching criteria:
        - Similar amounts (within 1% tolerance for bridge fees).
        - Temporal proximity (deposit before withdrawal, within *time_window*).
        - At least one side interacts with a known bridge contract.

        Confidence ranges from 0.6 to 0.8 depending on the precision of
        the amount match and the time gap.
        """
        deposits = []
        for tx in source_txs:
            interaction = self._identify_bridge_interaction(tx)
            if interaction and interaction["direction"] == "deposit":
                deposits.append({
                    "tx": tx,
                    "interaction": interaction,
                    "sender": tx.get("from", ""),
                    "time": tx.get("timestamp", tx.get("block_time", 0)),
                    "value": interaction["value"],
                })

        withdrawals = []
        for tx in dest_txs:
            interaction = self._identify_bridge_interaction(tx)
            if interaction and interaction["direction"] == "withdrawal":
                withdrawals.append({
                    "tx": tx,
                    "interaction": interaction,
                    "recipient": tx.get("to", tx.get("from", "")),
                    "time": tx.get("timestamp", tx.get("block_time", 0)),
                    "value": interaction["value"],
                })

        proposals: List[MergeProposal] = []
        used_withdrawals: set = set()

        for dep in deposits:
            best_match = None
            best_confidence = 0.0

            for idx, wdr in enumerate(withdrawals):
                if idx in used_withdrawals:
                    continue

                if not self._match_by_amount(dep["value"], wdr["value"]):
                    continue

                if not self._match_by_timing(dep["time"], wdr["time"], time_window):
                    continue

                # Calculate confidence based on match quality
                amount_ratio = (
                    min(dep["value"], wdr["value"])
                    / max(dep["value"], wdr["value"])
                    if max(dep["value"], wdr["value"]) > 0
                    else 0.0
                )
                time_delta = abs(wdr["time"] - dep["time"])
                time_score = 1.0 - (time_delta / time_window) if time_window > 0 else 1.0

                confidence = 0.60 + 0.10 * amount_ratio + 0.10 * time_score
                confidence = round(min(confidence, 0.80), 3)

                if confidence > best_confidence:
                    best_confidence = confidence
                    best_match = (idx, wdr)

            if best_match is not None:
                idx, wdr = best_match
                used_withdrawals.add(idx)
                dep_txid = dep["tx"].get("hash", dep["tx"].get("txid", ""))
                wdr_txid = wdr["tx"].get("hash", wdr["tx"].get("txid", ""))

                proposals.append(
                    MergeProposal(
                        address_a=dep["sender"],
                        address_b=wdr["recipient"],
                        confidence=best_confidence,
                        heuristic=self.name,
                        tx_id=f"{dep_txid}->{wdr_txid}",
                        chain=self.chain,
                        reasoning=(
                            f"Bridge deposit ({dep['interaction']['bridge_name']}, "
                            f"{dep['value']}) matched with withdrawal "
                            f"({wdr['interaction']['bridge_name']}, {wdr['value']}) "
                            f"within {time_window}s window"
                        ),
                        metadata={
                            "deposit_tx": dep_txid,
                            "withdrawal_tx": wdr_txid,
                            "deposit_value": dep["value"],
                            "withdrawal_value": wdr["value"],
                            "time_delta_seconds": abs(wdr["time"] - dep["time"]),
                            "bridge": dep["interaction"]["bridge_name"],
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _match_by_amount(
        deposit_value: float,
        withdrawal_value: float,
        tolerance: float = 0.01,
    ) -> bool:
        """Return True if deposit and withdrawal values are within *tolerance*."""
        if deposit_value <= 0 or withdrawal_value <= 0:
            return False
        ratio = min(deposit_value, withdrawal_value) / max(deposit_value, withdrawal_value)
        return ratio >= (1.0 - tolerance)

    @staticmethod
    def _match_by_timing(
        deposit_time: int,
        withdrawal_time: int,
        max_delay: int,
    ) -> bool:
        """Return True if withdrawal happens after deposit within *max_delay*."""
        delta = withdrawal_time - deposit_time
        return 0 <= delta <= max_delay

    @staticmethod
    def _identify_bridge_interaction(tx: dict) -> Optional[dict]:
        """Determine if *tx* interacts with a known bridge contract.

        Returns
        -------
        dict or None
            ``{bridge_name, direction, value}`` if a bridge interaction
            is detected, otherwise ``None``.
        """
        to_addr = (tx.get("to") or "").lower()
        from_addr = (tx.get("from") or "").lower()
        value = tx.get("value", 0)

        # Normalise value -- accept both wei (int) and ETH (float)
        if isinstance(value, int) and value > 1e15:
            value = value / 1e18  # wei -> ETH

        # Check if recipient is a known bridge (deposit direction)
        if to_addr in _BRIDGE_LOOKUP:
            return {
                "bridge_name": _BRIDGE_LOOKUP[to_addr],
                "direction": "deposit",
                "value": value,
            }

        # Check if sender is a known bridge (withdrawal direction)
        if from_addr in _BRIDGE_LOOKUP:
            return {
                "bridge_name": _BRIDGE_LOOKUP[from_addr],
                "direction": "withdrawal",
                "value": value,
            }

        # Check input data for bridge method signatures
        input_data = tx.get("input", tx.get("data", ""))
        if isinstance(input_data, str) and len(input_data) > 10:
            # Common bridge deposit method selectors
            bridge_selectors = {
                "0x9a7a3e31": "depositETH",
                "0xa9059cbb": "transfer",
                "0xe11013dd": "depositETHTo",
            }
            selector = input_data[:10].lower()
            if selector in bridge_selectors:
                # Try matching the to-address against known bridges
                if to_addr in _BRIDGE_LOOKUP:
                    return {
                        "bridge_name": _BRIDGE_LOOKUP[to_addr],
                        "direction": "deposit",
                        "value": value,
                    }

        return None
