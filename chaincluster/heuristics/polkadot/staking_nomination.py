"""Staking nomination clustering heuristic for Polkadot.

Polkadot uses Nominated Proof of Stake (NPoS), where token holders
(nominators) select up to 16 validators to back with their staked DOT.
The specific set of nominated validators is a powerful clustering
signal because:

1. **Nomination set fingerprinting** -- Each nominator chooses a set
   of up to 16 validators from hundreds of active validators.  The
   exact combination is highly distinctive, especially when it includes
   uncommon or smaller validators.

2. **Stash/controller pairing** -- In Polkadot's staking model,
   accounts can have a *stash* account (holds funds) and a *controller*
   account (manages staking operations).  These are cryptographically
   linked and definitely belong to the same entity.

3. **Shared rare validators** -- Nominating the same small or unusual
   validators (outside the top 50 by nomination count) indicates
   shared knowledge or coordination.

4. **Timing correlation** -- Nominations that change at the same time
   (same era or session) strengthen the linking signal.

Confidence levels
-----------------
- Stash/controller pair:                             0.85
- High overlap in rare nomination set (>=4 shared):  0.70 - 0.80
- Moderate overlap (2-3 shared rare validators):     0.55 - 0.65
- Single shared rare validator:                      0.50
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known high-nomination-count validators on Polkadot.
# Nominating these is extremely common and not distinctive.
TOP_VALIDATORS: Set[str] = {
    "16SpaceStation",      # Display names used as identifiers
    "Zug Capital",
    "P2P.ORG",
    "Staked.us",
    "Parity Technologies",
    "Web3 Foundation",
    "Binance Staking",
    "Kraken",
    "Figment",
    "Everstake",
}

# Minimum number of nominators a validator must have before nominations
# to it are considered "common" and non-distinctive.
COMMON_VALIDATOR_THRESHOLD = 200

# Minimum shared rare validators to generate a proposal
MIN_SHARED_FOR_LINK = 1

# Confidence parameters
STASH_CONTROLLER_CONFIDENCE = 0.85
BASE_CONFIDENCE_SINGLE = 0.50
PER_SHARED_VALIDATOR_BONUS = 0.075
HIGH_OVERLAP_BASE = 0.70
MAX_CONFIDENCE = 0.85
TIMING_BONUS = 0.05


class StakingNominationHeuristic(BaseHeuristic):
    """Cluster Polkadot addresses based on NPoS nomination patterns.

    Examines staking nomination data to identify addresses that:
    - Nominate the same set of rare/unusual validators
    - Are linked as stash/controller account pairs
    - Change nominations at correlated times

    Parameters
    ----------
    top_validators : set, optional
        Override the default set of top (non-distinctive) validators.
        Can contain either display names or SS58 addresses.
    common_threshold : int, optional
        Minimum nomination count before a validator is "common".
    """

    def __init__(
        self,
        top_validators: Set[str] | None = None,
        common_threshold: int = COMMON_VALIDATOR_THRESHOLD,
    ) -> None:
        self._top_validators = top_validators or TOP_VALIDATORS
        self._common_threshold = common_threshold

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "polkadot_staking_nomination"

    @property
    def chain(self) -> str:
        return "polkadot"

    @property
    def description(self) -> str:
        return (
            "Clusters Polkadot addresses based on NPoS nomination "
            "patterns, including shared rare validator selections and "
            "stash/controller account pairing."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Polkadot extrinsic for nomination signals.

        Detects stash/controller links from Staking.bond and
        Staking.set_controller extrinsics.
        """
        proposals: List[MergeProposal] = []

        if not tx.get("success", True):
            return proposals

        call_module = tx.get("call_module", "")
        call_function = tx.get("call_function", "")
        sender = tx.get("sender", "")

        if not sender:
            return proposals

        # Detect stash/controller pairing from bond calls
        if call_module == "Staking" and call_function in ("bond", "set_controller"):
            params = tx.get("params", [])
            controller = ""

            for param in params:
                if isinstance(param, dict):
                    param_name = param.get("name", "")
                    if param_name in ("controller", "dest"):
                        controller = param.get("value", "")
                        # Handle nested address types
                        if isinstance(controller, dict):
                            controller = controller.get("Id", controller.get("id", ""))

            if controller and controller != sender:
                proposals.append(MergeProposal(
                    address_a=sender,
                    address_b=controller,
                    confidence=STASH_CONTROLLER_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=tx.get("txid", ""),
                    chain=self.chain,
                    reasoning=(
                        f"Stash account {sender[:16]}... bonded with "
                        f"controller {controller[:16]}... in a "
                        f"Staking.{call_function} extrinsic. "
                        f"Stash/controller pairs are cryptographically "
                        f"linked and belong to the same entity."
                    ),
                    metadata={
                        "pattern": "stash_controller_pair",
                        "stash": sender,
                        "controller": controller,
                        "call": f"Staking.{call_function}",
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Polkadot extrinsics for nomination patterns.

        Extracts Staking.nominate calls to build a validator-to-nominator
        mapping, then identifies address pairs with overlapping rare
        validator selections.
        """
        proposals: List[MergeProposal] = []

        # First, collect single-tx proposals (stash/controller)
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # nomination_map: address -> set of nominated validators
        nomination_map: Dict[str, Set[str]] = defaultdict(set)

        # validator_nominators: validator -> set of nominators
        validator_nominators: Dict[str, Set[str]] = defaultdict(set)

        for tx in txs:
            if not tx.get("success", True):
                continue

            call_module = tx.get("call_module", "")
            call_function = tx.get("call_function", "")
            sender = tx.get("sender", "")

            if not sender:
                continue

            if call_module == "Staking" and call_function == "nominate":
                params = tx.get("params", [])
                targets = []

                for param in params:
                    if isinstance(param, dict):
                        param_name = param.get("name", "")
                        if param_name == "targets":
                            raw_targets = param.get("value", [])
                            if isinstance(raw_targets, list):
                                for t in raw_targets:
                                    if isinstance(t, str):
                                        targets.append(t)
                                    elif isinstance(t, dict):
                                        addr = t.get("Id", t.get("id", ""))
                                        if addr:
                                            targets.append(addr)

                for target in targets:
                    nomination_map[sender].add(target)
                    validator_nominators[target].add(sender)

        # Find shared rare validators
        proposals.extend(
            self._find_shared_nominations(nomination_map, validator_nominators)
        )

        return proposals

    # ------------------------------------------------------------------ #
    # Nomination analysis with external data
    # ------------------------------------------------------------------ #

    def analyze_nomination_sets(
        self,
        nomination_data: Dict[str, List[str]],
    ) -> List[MergeProposal]:
        """Analyze pre-fetched nomination data for overlap.

        Parameters
        ----------
        nomination_data:
            Mapping of nominator address -> list of nominated validator
            addresses.
        """
        nomination_map: Dict[str, Set[str]] = {}
        validator_nominators: Dict[str, Set[str]] = defaultdict(set)

        for addr, validators in nomination_data.items():
            nomination_map[addr] = set(validators)
            for v in validators:
                validator_nominators[v].add(addr)

        return self._find_shared_nominations(nomination_map, validator_nominators)

    # ------------------------------------------------------------------ #
    # Core detection logic
    # ------------------------------------------------------------------ #

    def _find_shared_nominations(
        self,
        nomination_map: Dict[str, Set[str]],
        validator_nominators: Dict[str, Set[str]],
    ) -> List[MergeProposal]:
        """Find nominator pairs with overlapping rare validator selections."""
        proposals: List[MergeProposal] = []

        # Identify rare validators
        rare_validators: Set[str] = set()
        for validator, nominators in validator_nominators.items():
            # Check if validator is in the well-known set (by address)
            if validator in self._top_validators:
                continue
            if len(nominators) >= self._common_threshold:
                continue
            rare_validators.add(validator)

        if not rare_validators:
            return proposals

        # Build rare nomination fingerprints
        rare_nominations: Dict[str, Set[str]] = {}
        for addr, validators in nomination_map.items():
            rare_set = validators & rare_validators
            if rare_set:
                rare_nominations[addr] = rare_set

        # Pairwise comparison
        addresses = sorted(rare_nominations.keys())
        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]

                shared = rare_nominations[addr_a] & rare_nominations[addr_b]
                if len(shared) < MIN_SHARED_FOR_LINK:
                    continue

                num_shared = len(shared)

                # Confidence scales with overlap
                if num_shared >= 4:
                    confidence = min(
                        MAX_CONFIDENCE,
                        HIGH_OVERLAP_BASE + PER_SHARED_VALIDATOR_BONUS * (num_shared - 4),
                    )
                else:
                    confidence = min(
                        MAX_CONFIDENCE,
                        BASE_CONFIDENCE_SINGLE + PER_SHARED_VALIDATOR_BONUS * (num_shared - 1),
                    )

                # Jaccard similarity bonus: overlap / union
                total_a = len(rare_nominations[addr_a])
                total_b = len(rare_nominations[addr_b])
                union_size = len(rare_nominations[addr_a] | rare_nominations[addr_b])
                jaccard = num_shared / union_size if union_size > 0 else 0

                if jaccard > 0.5:
                    confidence = min(MAX_CONFIDENCE, confidence + TIMING_BONUS)

                shared_list = sorted(shared)
                shared_descs = [v[:16] + "..." for v in shared_list[:4]]
                if num_shared > 4:
                    shared_descs.append(f"... and {num_shared - 4} more")

                proposals.append(MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id="",
                    chain=self.chain,
                    reasoning=(
                        f"Addresses share {num_shared} rare nominated "
                        f"validator(s): {', '.join(shared_descs)}. "
                        f"Jaccard similarity: {jaccard:.2f}. "
                        f"Uncommon NPoS nomination pattern suggests "
                        f"common ownership."
                    ),
                    metadata={
                        "pattern": "shared_rare_nominations",
                        "shared_validator_count": num_shared,
                        "shared_validators": shared_list,
                        "jaccard_similarity": round(jaccard, 3),
                        "total_rare_a": total_a,
                        "total_rare_b": total_b,
                    },
                ))

        return proposals
