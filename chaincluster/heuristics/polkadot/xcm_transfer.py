"""XCM transfer clustering heuristic for Polkadot.

XCM (Cross-Consensus Messaging) is Polkadot's native cross-chain
communication protocol.  XCM enables asset transfers between the
Polkadot relay chain and its parachains (e.g., Acala, Moonbeam,
Astar, Bifrost, Phala, etc.) as well as between parachains.

Key XCM operations
------------------
- ``XcmPallet.reserve_transfer_assets`` -- Transfer assets to a
  parachain while reserving them on the relay chain.
- ``XcmPallet.limited_teleport_assets`` -- Teleport assets to a
  parachain (burn on source, mint on destination).
- ``XcmPallet.send`` -- Send arbitrary XCM messages.

Forensic insight
----------------
1. **Shared parachain destinations** -- If two relay chain addresses
   both XCM-transfer assets to the same parachain destination address,
   they are likely controlled by the same entity.

2. **Parachain usage fingerprinting** -- The specific set of parachains
   an address interacts with via XCM forms a distinctive fingerprint.
   Addresses sharing rare parachain patterns may be linked.

3. **Timing and amount correlation** -- XCM transfers that are close
   in time with similar amounts strengthen the linking signal.

4. **Beneficiary matching** -- XCM messages specify a beneficiary
   (destination account) on the target parachain.  Two source addresses
   with the same beneficiary are almost certainly the same entity.

Confidence levels
-----------------
- Same beneficiary on same parachain:                0.55 - 0.65
- Same beneficiary + timing correlation:             0.60 - 0.65
- Parachain usage fingerprint overlap only:          0.40 - 0.50
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known parachain IDs on Polkadot
PARACHAIN_NAMES: Dict[int, str] = {
    1000: "Statemint/Asset Hub",
    2000: "Acala",
    2002: "Clover",
    2004: "Moonbeam",
    2006: "Astar",
    2011: "Equilibrium",
    2012: "Parallel",
    2013: "Litentry",
    2019: "Composable",
    2026: "Nodle",
    2030: "Bifrost",
    2031: "Centrifuge",
    2032: "Interlay",
    2034: "HydraDX",
    2035: "Phala",
    2037: "Unique",
    2039: "Integritee",
    2040: "Polkadex",
    2043: "OriginTrail",
    2046: "Darwinia",
    2048: "Bitgreen",
    2051: "Ajuna",
    2052: "Kylin",
    2056: "Aventus",
    2058: "Watr",
}

# Common parachains -- interactions with these alone are not distinctive
COMMON_PARACHAINS: Set[int] = {1000, 2000, 2004, 2006, 2034}

# Timing window for correlation (seconds)
TIMING_WINDOW_SECONDS = 3600  # 1 hour

# Confidence parameters
BASE_CONFIDENCE_SHARED_BENEFICIARY = 0.55
TIMING_BONUS = 0.05
PARACHAIN_FINGERPRINT_BASE = 0.40
PER_RARE_PARACHAIN_BONUS = 0.03
MAX_CONFIDENCE = 0.65
MIN_RARE_PARACHAINS_FOR_LINK = 2


class XCMTransferHeuristic(BaseHeuristic):
    """Cluster Polkadot addresses based on XCM transfer patterns.

    Examines XcmPallet calls (reserve_transfer_assets,
    limited_teleport_assets) to identify addresses that:
    - Transfer to the same beneficiary on a parachain
    - Interact with the same set of rare parachains
    - Transfer at similar times with similar amounts

    Parameters
    ----------
    common_parachains : set, optional
        Override the default set of common parachains.
    timing_window : int, optional
        Maximum seconds between transfers for timing bonus.
    """

    def __init__(
        self,
        common_parachains: Set[int] | None = None,
        timing_window: int = TIMING_WINDOW_SECONDS,
    ) -> None:
        self._common_parachains = common_parachains or COMMON_PARACHAINS
        self._timing_window = timing_window

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "polkadot_xcm_transfer"

    @property
    def chain(self) -> str:
        return "polkadot"

    @property
    def description(self) -> str:
        return (
            "Clusters Polkadot addresses based on XCM cross-chain "
            "transfer patterns, including shared parachain beneficiaries "
            "and rare parachain usage fingerprints."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """A single XCM transfer cannot reveal cross-address correlation.
        Returns empty list; use :meth:`analyze_transactions` instead."""
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Polkadot extrinsics for XCM transfer patterns.

        Extracts XcmPallet calls and builds mappings for:
        1. Shared beneficiaries on parachains
        2. Parachain usage fingerprints
        """
        # beneficiary_map: (parachain_id, beneficiary) -> list of records
        beneficiary_map: Dict[Tuple[int, str], List[dict]] = defaultdict(list)

        # parachain_map: sender_address -> set of parachain IDs
        parachain_map: Dict[str, Set[int]] = defaultdict(set)

        for tx in txs:
            if not tx.get("success", True):
                continue

            call_module = tx.get("call_module", "")
            call_function = tx.get("call_function", "")
            sender = tx.get("sender", "")

            if not sender:
                continue

            # Detect XCM transfer calls
            is_xcm = (
                call_module in ("XcmPallet", "PolkadotXcm", "Xcm")
                and call_function in (
                    "reserve_transfer_assets",
                    "limited_reserve_transfer_assets",
                    "limited_teleport_assets",
                    "teleport_assets",
                )
            )

            if not is_xcm:
                # Also check for utility batch calls containing XCM
                if call_module == "Utility" and call_function in ("batch", "batch_all"):
                    # Would need to parse nested calls -- skip for now
                    continue
                continue

            # Extract destination parachain and beneficiary from params
            params = tx.get("params", [])
            parachain_id, beneficiary = self._extract_xcm_dest(params)

            if parachain_id is None:
                continue

            record = {
                "sender": sender,
                "parachain_id": parachain_id,
                "beneficiary": beneficiary,
                "txid": tx.get("txid", ""),
                "block_time": tx.get("block_time"),
                "call_function": call_function,
            }

            if beneficiary:
                beneficiary_map[(parachain_id, beneficiary)].append(record)

            parachain_map[sender].add(parachain_id)

        proposals: List[MergeProposal] = []

        # Strategy 1: Shared beneficiary on parachain
        proposals.extend(self._find_shared_beneficiaries(beneficiary_map))

        # Strategy 2: Parachain fingerprint overlap
        proposals.extend(self._find_parachain_fingerprint_overlap(parachain_map))

        return proposals

    # ------------------------------------------------------------------ #
    # XCM parameter extraction
    # ------------------------------------------------------------------ #

    def _extract_xcm_dest(self, params: list) -> Tuple[int | None, str]:
        """Extract the destination parachain ID and beneficiary from
        XCM call parameters.

        Returns (parachain_id, beneficiary_address) or (None, "")
        if extraction fails.
        """
        parachain_id = None
        beneficiary = ""

        for param in params:
            if not isinstance(param, dict):
                continue

            param_name = param.get("name", "")
            value = param.get("value", {})

            if param_name == "dest":
                # dest is a MultiLocation: {parents: 0, interior: {X1: {Parachain: id}}}
                parachain_id = self._extract_parachain_id(value)

            elif param_name == "beneficiary":
                # beneficiary is a MultiLocation with an AccountId32
                beneficiary = self._extract_account_id(value)

        return parachain_id, beneficiary

    def _extract_parachain_id(self, dest: dict | str) -> int | None:
        """Extract parachain ID from a MultiLocation destination."""
        if isinstance(dest, (int, str)):
            try:
                return int(dest)
            except (ValueError, TypeError):
                return None

        if not isinstance(dest, dict):
            return None

        # Try direct parachain field
        interior = dest.get("interior", dest.get("Interior", {}))
        if isinstance(interior, dict):
            # X1: {Parachain: id}
            x1 = interior.get("X1", interior.get("x1", {}))
            if isinstance(x1, dict):
                para = x1.get("Parachain", x1.get("parachain"))
                if para is not None:
                    try:
                        return int(para)
                    except (ValueError, TypeError):
                        pass
            # Direct Parachain field
            para = interior.get("Parachain", interior.get("parachain"))
            if para is not None:
                try:
                    return int(para)
                except (ValueError, TypeError):
                    pass

        # Try top-level Parachain
        para = dest.get("Parachain", dest.get("parachain"))
        if para is not None:
            try:
                return int(para)
            except (ValueError, TypeError):
                pass

        return None

    def _extract_account_id(self, beneficiary: dict | str) -> str:
        """Extract account ID from a MultiLocation beneficiary."""
        if isinstance(beneficiary, str):
            return beneficiary

        if not isinstance(beneficiary, dict):
            return ""

        interior = beneficiary.get("interior", beneficiary.get("Interior", {}))
        if isinstance(interior, dict):
            x1 = interior.get("X1", interior.get("x1", {}))
            if isinstance(x1, dict):
                account = x1.get("AccountId32", x1.get("accountId32", {}))
                if isinstance(account, dict):
                    return account.get("id", account.get("Id", ""))
                if isinstance(account, str):
                    return account

        return ""

    # ------------------------------------------------------------------ #
    # Strategy 1: Shared beneficiary
    # ------------------------------------------------------------------ #

    def _find_shared_beneficiaries(
        self,
        beneficiary_map: Dict[Tuple[int, str], List[dict]],
    ) -> List[MergeProposal]:
        """Find source addresses with the same XCM beneficiary."""
        proposals: List[MergeProposal] = []

        for (para_id, beneficiary), records in beneficiary_map.items():
            sender_records: Dict[str, List[dict]] = defaultdict(list)
            for rec in records:
                sender_records[rec["sender"]].append(rec)

            unique_senders = sorted(sender_records.keys())
            if len(unique_senders) < 2:
                continue

            para_name = PARACHAIN_NAMES.get(para_id, f"Para#{para_id}")

            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    addr_a = unique_senders[i]
                    addr_b = unique_senders[j]

                    confidence = BASE_CONFIDENCE_SHARED_BENEFICIARY

                    # Timing bonus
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
                            f"Both addresses XCM-transferred to the same "
                            f"beneficiary '{beneficiary[:16]}...' on "
                            f"{para_name}. "
                            f"{'Timing correlated. ' if timing_correlated else ''}"
                            f"Shared parachain destination suggests "
                            f"common ownership."
                        ),
                        metadata={
                            "pattern": "shared_xcm_beneficiary",
                            "parachain_id": para_id,
                            "parachain_name": para_name,
                            "beneficiary": beneficiary,
                            "timing_correlated": timing_correlated,
                        },
                    ))

        return proposals

    # ------------------------------------------------------------------ #
    # Strategy 2: Parachain fingerprint overlap
    # ------------------------------------------------------------------ #

    def _find_parachain_fingerprint_overlap(
        self,
        parachain_map: Dict[str, Set[int]],
    ) -> List[MergeProposal]:
        """Find addresses with overlapping rare parachain usage."""
        proposals: List[MergeProposal] = []

        # Count parachain usage
        para_usage: Dict[int, int] = defaultdict(int)
        for parachains in parachain_map.values():
            for p in parachains:
                para_usage[p] += 1

        # Identify rare parachains
        rare_parachains: Set[int] = set()
        for p, count in para_usage.items():
            if p not in self._common_parachains and count < 10:
                rare_parachains.add(p)

        if not rare_parachains:
            return proposals

        addresses = sorted(parachain_map.keys())
        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]

                rare_a = parachain_map[addr_a] & rare_parachains
                rare_b = parachain_map[addr_b] & rare_parachains
                shared_rare = rare_a & rare_b

                if len(shared_rare) < MIN_RARE_PARACHAINS_FOR_LINK:
                    continue

                confidence = min(
                    MAX_CONFIDENCE,
                    PARACHAIN_FINGERPRINT_BASE
                    + PER_RARE_PARACHAIN_BONUS * len(shared_rare),
                )

                shared_names = [
                    PARACHAIN_NAMES.get(p, f"Para#{p}")
                    for p in sorted(shared_rare)
                ]

                proposals.append(MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id="",
                    chain=self.chain,
                    reasoning=(
                        f"Addresses share XCM activity with "
                        f"{len(shared_rare)} rare parachain(s): "
                        f"{', '.join(shared_names[:5])}. "
                        f"Uncommon cross-chain pattern suggests "
                        f"a relationship."
                    ),
                    metadata={
                        "pattern": "parachain_fingerprint_overlap",
                        "shared_parachains": sorted(shared_rare),
                        "shared_parachain_names": shared_names,
                        "shared_count": len(shared_rare),
                    },
                ))

        return proposals
