"""IBC transfer clustering heuristic for Cosmos Hub.

Inter-Blockchain Communication (IBC) is the core cross-chain protocol
in the Cosmos ecosystem.  IBC ``MsgTransfer`` messages move tokens
between Cosmos SDK chains (e.g., Osmosis, Juno, Evmos, Stride,
Celestia, dYdX) through *channels* and *ports*.

Forensic insight
----------------
IBC transfers are powerful clustering signals because:

1. **Shared destination addresses** -- If two cosmos1 addresses both
   IBC-transfer tokens to the *same* destination address on another
   chain (e.g., the same osmo1 or juno1 address), those source
   addresses are likely controlled by the same entity.

2. **Channel/port fingerprinting** -- The specific set of IBC channels
   an address interacts with reveals which chains the entity uses.
   Addresses sharing rare or unusual channel patterns may be linked.

3. **Timing and amount correlation** -- IBC transfers that are close
   in time with similar amounts to the same destination chain
   strengthen the linking signal.

4. **Memo correlation** -- IBC transfers can carry memos (e.g., for
   swap instructions on Osmosis).  Matching memos across source
   addresses suggest shared tooling or identity.

Confidence levels
-----------------
- Same destination address on another chain:            0.55 - 0.65
- Same destination + same channel + timing correlation: 0.60 - 0.65
- Channel/port fingerprint overlap only:                0.40 - 0.50
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# IBC message type URL
MSG_IBC_TRANSFER = "/ibc.applications.transfer.v1.MsgTransfer"

# Well-known IBC channels from Cosmos Hub to popular chains.
# These channels are so common that matching on them alone is weak.
COMMON_CHANNELS: Set[str] = {
    "channel-0",     # Cosmos Hub <-> Osmosis
    "channel-141",   # Cosmos Hub <-> Osmosis (alternate)
    "channel-1",     # Cosmos Hub <-> Crypto.org
    "channel-3",     # Cosmos Hub <-> Juno (early)
    "channel-207",   # Cosmos Hub <-> Juno
    "channel-279",   # Cosmos Hub <-> Kava
}

# Maximum time difference (seconds) for timing correlation bonus
TIMING_WINDOW_SECONDS = 3600  # 1 hour

# Confidence parameters
BASE_CONFIDENCE_SHARED_DEST = 0.55
TIMING_BONUS = 0.05
CHANNEL_OVERLAP_BASE = 0.40
PER_RARE_CHANNEL_BONUS = 0.03
MAX_CONFIDENCE = 0.65
MIN_RARE_CHANNELS_FOR_LINK = 2


class IBCTransferHeuristic(BaseHeuristic):
    """Cluster Cosmos addresses based on IBC transfer patterns.

    Examines ``MsgTransfer`` messages to identify addresses that:
    - Transfer to the same destination address on another chain
    - Use the same set of rare IBC channels
    - Transfer at similar times with similar amounts

    Parameters
    ----------
    common_channels : set, optional
        Override the default set of common (non-distinctive) channels.
    timing_window : int, optional
        Maximum seconds between transfers for timing correlation.
    """

    def __init__(
        self,
        common_channels: Set[str] | None = None,
        timing_window: int = TIMING_WINDOW_SECONDS,
    ) -> None:
        self._common_channels = common_channels or COMMON_CHANNELS
        self._timing_window = timing_window

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "cosmos_ibc_transfer"

    @property
    def chain(self) -> str:
        return "cosmos"

    @property
    def description(self) -> str:
        return (
            "Clusters Cosmos addresses that IBC-transfer tokens to the "
            "same destination address on another chain, or share rare "
            "IBC channel usage patterns."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Minimal single-tx analysis.

        A single IBC transfer cannot reveal cross-address correlation
        on its own.  Returns an empty list; use
        :meth:`analyze_transactions` for meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis -- primary entry point
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Cosmos transactions for IBC transfer patterns.

        Extracts ``MsgTransfer`` messages and builds mappings for:
        1. Shared destination addresses across chains
        2. IBC channel usage fingerprints per source address

        Returns merge proposals for address pairs with correlated patterns.
        """
        # dest_map: (receiver_address, channel) -> list of transfer records
        dest_map: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        # channel_map: source_address -> set of channels used
        channel_map: Dict[str, Set[str]] = defaultdict(set)

        for tx in txs:
            if not tx.get("success", True):
                continue

            messages = tx.get("messages", [])
            for msg in messages:
                type_url = msg.get("type_url", "")
                if type_url != MSG_IBC_TRANSFER:
                    continue

                ibc_sender = msg.get("sender", "")
                receiver = msg.get("receiver", "")
                source_channel = msg.get("source_channel", "")
                source_port = msg.get("source_port", "transfer")

                if not ibc_sender or not receiver or not source_channel:
                    continue

                transfer_record = {
                    "sender": ibc_sender,
                    "receiver": receiver,
                    "source_channel": source_channel,
                    "source_port": source_port,
                    "txid": tx.get("txid", ""),
                    "block_time": tx.get("block_time"),
                    "token": msg.get("token", {}),
                    "memo": msg.get("memo", ""),
                }

                dest_map[(receiver, source_channel)].append(transfer_record)
                channel_map[ibc_sender].add(source_channel)

        proposals: List[MergeProposal] = []

        # Strategy 1: Shared destination address on another chain
        proposals.extend(self._find_shared_destinations(dest_map))

        # Strategy 2: Channel fingerprint overlap
        proposals.extend(self._find_channel_fingerprint_overlap(channel_map))

        return proposals

    # ------------------------------------------------------------------ #
    # Strategy 1: Shared IBC destination
    # ------------------------------------------------------------------ #

    def _find_shared_destinations(
        self,
        dest_map: Dict[Tuple[str, str], List[dict]],
    ) -> List[MergeProposal]:
        """Find source addresses that IBC-transfer to the same receiver."""
        proposals: List[MergeProposal] = []

        for (receiver, channel), records in dest_map.items():
            # Get unique senders
            sender_records: Dict[str, List[dict]] = defaultdict(list)
            for rec in records:
                sender_records[rec["sender"]].append(rec)

            unique_senders = sorted(sender_records.keys())
            if len(unique_senders) < 2:
                continue

            # Generate pairwise proposals
            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    addr_a = unique_senders[i]
                    addr_b = unique_senders[j]

                    confidence = BASE_CONFIDENCE_SHARED_DEST

                    # Timing correlation bonus
                    times_a = [
                        r["block_time"] for r in sender_records[addr_a]
                        if r["block_time"] is not None
                    ]
                    times_b = [
                        r["block_time"] for r in sender_records[addr_b]
                        if r["block_time"] is not None
                    ]

                    timing_correlated = False
                    if times_a and times_b:
                        for ta in times_a:
                            for tb in times_b:
                                if abs(ta - tb) <= self._timing_window:
                                    timing_correlated = True
                                    break
                            if timing_correlated:
                                break

                    if timing_correlated:
                        confidence = min(MAX_CONFIDENCE, confidence + TIMING_BONUS)

                    # Use the first txid from either side as reference
                    ref_txid = (
                        sender_records[addr_a][0].get("txid", "")
                        or sender_records[addr_b][0].get("txid", "")
                    )

                    proposals.append(MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=round(confidence, 3),
                        heuristic=self.name,
                        tx_id=ref_txid,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses IBC-transferred tokens to the "
                            f"same receiver '{receiver[:16]}...' via "
                            f"channel {channel}. "
                            f"{'Timing correlated within 1 hour. ' if timing_correlated else ''}"
                            f"Shared cross-chain destination suggests "
                            f"common ownership."
                        ),
                        metadata={
                            "pattern": "shared_ibc_destination",
                            "receiver": receiver,
                            "source_channel": channel,
                            "timing_correlated": timing_correlated,
                            "transfers_a": len(sender_records[addr_a]),
                            "transfers_b": len(sender_records[addr_b]),
                        },
                    ))

        return proposals

    # ------------------------------------------------------------------ #
    # Strategy 2: Channel fingerprint overlap
    # ------------------------------------------------------------------ #

    def _find_channel_fingerprint_overlap(
        self,
        channel_map: Dict[str, Set[str]],
    ) -> List[MergeProposal]:
        """Find addresses with overlapping rare IBC channel usage."""
        proposals: List[MergeProposal] = []

        # Count channel usage across all addresses
        channel_usage_count: Dict[str, int] = defaultdict(int)
        for channels in channel_map.values():
            for ch in channels:
                channel_usage_count[ch] += 1

        # Identify rare channels (not in common set, used by few addresses)
        rare_channels: Set[str] = set()
        for ch, count in channel_usage_count.items():
            if ch not in self._common_channels and count < 10:
                rare_channels.add(ch)

        if not rare_channels:
            return proposals

        # Build rare-channel fingerprints
        addresses = sorted(channel_map.keys())
        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]

                rare_a = channel_map[addr_a] & rare_channels
                rare_b = channel_map[addr_b] & rare_channels

                shared_rare = rare_a & rare_b
                if len(shared_rare) < MIN_RARE_CHANNELS_FOR_LINK:
                    continue

                confidence = min(
                    MAX_CONFIDENCE,
                    CHANNEL_OVERLAP_BASE
                    + PER_RARE_CHANNEL_BONUS * len(shared_rare),
                )

                shared_list = sorted(shared_rare)
                proposals.append(MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id="",
                    chain=self.chain,
                    reasoning=(
                        f"Addresses share {len(shared_rare)} rare IBC "
                        f"channel(s): {', '.join(shared_list[:5])}. "
                        f"Uncommon cross-chain activity pattern suggests "
                        f"a relationship."
                    ),
                    metadata={
                        "pattern": "channel_fingerprint_overlap",
                        "shared_rare_channels": shared_list,
                        "shared_count": len(shared_rare),
                    },
                ))

        return proposals
