"""Delegation pattern clustering heuristic for Cosmos Hub.

On Cosmos Hub, token holders can *delegate* (stake) their ATOM to
validators using ``MsgDelegate``, and later *undelegate* with
``MsgUndelegate``.  Staking delegation patterns are a useful
clustering signal because:

1. **Shared rare validators** -- If two addresses delegate to the same
   small or uncommon validator (outside the top 20-30 by voting power),
   they may share operational knowledge or be controlled by the same
   entity.  Most users delegate to well-known validators; choosing a
   niche validator is distinctive.

2. **Timing correlation** -- Delegation transactions that occur close
   in time (within the same hour or block range) are more suspicious
   than delegations separated by weeks.

3. **Amount correlation** -- Delegations of identical or very similar
   amounts to the same validator at similar times are a strong signal
   of automated or coordinated behaviour.

4. **Delegation set fingerprinting** -- The full set of validators an
   address delegates to forms a fingerprint.  Two addresses sharing
   the same unusual combination of validators are likely related.

Confidence levels
-----------------
- Single shared rare validator:                   0.35
- Multiple shared rare validators:                0.35 - 0.50
- Timing-correlated delegations:                  +0.05 bonus
- Amount-correlated delegations:                  +0.05 bonus
- Maximum confidence for delegation patterns:     0.60
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Cosmos staking message type URLs
MSG_DELEGATE = "/cosmos.staking.v1beta1.MsgDelegate"
MSG_UNDELEGATE = "/cosmos.staking.v1beta1.MsgUndelegate"
MSG_BEGIN_REDELEGATE = "/cosmos.staking.v1beta1.MsgBeginRedelegate"

# Well-known top validators by voting power on Cosmos Hub.
# Delegations to these validators are extremely common and NOT
# considered distinctive for clustering purposes.
TOP_VALIDATORS: Set[str] = {
    "cosmosvaloper1sjllsnramtg3ewxqwwrwjxfgc4n4ef9u2lcnj0",  # Stake.fish
    "cosmosvaloper1c4k24jzdchahpp6geno5rvz6cegkmsqkzue4pc",  # Cosmostation
    "cosmosvaloper196ax4vc0lwpxndu9dyhvca7jhxp70rmcvrj90c",  # SG-1
    "cosmosvaloper1ey69r37gfxvxg62sh4r0ktpuc46pzjrm873ae8",  # Figment
    "cosmosvaloper14lultfckehtszvzw4ehu0apvsr77afvyfu6g98",   # Binance Staking
    "cosmosvaloper1z8zjv3lntpwxua0rtpvgrcwl0nm0tltgpgs6l7",  # Kraken
    "cosmosvaloper156gqf9837u7d4c4678yt3rl4ls9c5vuursrrzf",  # Binance
    "cosmosvaloper1qwl879nx9t6kef4supyazayf7vjhennyh568ys",  # Certus One
    "cosmosvaloper16k579jk6yt2cwmqx9dz5xvq9fug2tekvlu9qdv",  # Informal
    "cosmosvaloper1tflk30mq5vgqjdly92kkhhq3raev2hnz6eete3",  # Everstake
}

# Minimum number of delegators a validator must have before delegations
# to it are considered "common" and therefore non-distinctive.
COMMON_VALIDATOR_THRESHOLD = 50

# Timing window for correlation (seconds)
TIMING_WINDOW_SECONDS = 3600  # 1 hour

# Amount tolerance for correlation (fractional difference)
AMOUNT_TOLERANCE = 0.02  # 2%

# Confidence parameters
BASE_CONFIDENCE = 0.35
PER_SHARED_VALIDATOR_BONUS = 0.05
TIMING_BONUS = 0.05
AMOUNT_BONUS = 0.05
MAX_CONFIDENCE = 0.60


class DelegationPatternHeuristic(BaseHeuristic):
    """Cluster Cosmos addresses based on staking delegation behaviour.

    Examines ``MsgDelegate`` and ``MsgUndelegate`` messages to identify
    addresses that stake to the same rare/small validators, especially
    when the timing and amounts correlate.

    Parameters
    ----------
    top_validators : set, optional
        Override the default set of top (non-distinctive) validators.
    common_threshold : int, optional
        Minimum delegator count before a validator is "common".
    timing_window : int, optional
        Maximum seconds between delegations for timing bonus.
    amount_tolerance : float, optional
        Fractional tolerance for amount matching (e.g., 0.02 = 2%).
    """

    def __init__(
        self,
        top_validators: Set[str] | None = None,
        common_threshold: int = COMMON_VALIDATOR_THRESHOLD,
        timing_window: int = TIMING_WINDOW_SECONDS,
        amount_tolerance: float = AMOUNT_TOLERANCE,
    ) -> None:
        self._top_validators = top_validators or TOP_VALIDATORS
        self._common_threshold = common_threshold
        self._timing_window = timing_window
        self._amount_tolerance = amount_tolerance

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "cosmos_delegation_pattern"

    @property
    def chain(self) -> str:
        return "cosmos"

    @property
    def description(self) -> str:
        return (
            "Clusters Cosmos addresses that delegate to the same rare "
            "or unusual validators, with optional timing and amount "
            "correlation strengthening the signal."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """A single delegation cannot reveal cross-address correlation.
        Returns an empty list; use :meth:`analyze_transactions` instead."""
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Cosmos transactions for delegation patterns.

        Extracts MsgDelegate/MsgUndelegate messages and builds a
        validator-to-delegators mapping, then identifies address pairs
        sharing rare validators.
        """
        # validator -> list of delegation records
        validator_map: Dict[str, List[dict]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", True):
                continue

            messages = tx.get("messages", [])
            for msg in messages:
                type_url = msg.get("type_url", "")
                if type_url not in (MSG_DELEGATE, MSG_UNDELEGATE, MSG_BEGIN_REDELEGATE):
                    continue

                delegator = msg.get("delegator_address", "")
                validator = msg.get("validator_address", "")
                amount = msg.get("amount", {})

                if not delegator or not validator:
                    continue

                # For redelegate, also track the destination validator
                if type_url == MSG_BEGIN_REDELEGATE:
                    dst_validator = msg.get("validator_dst_address", "")
                    if dst_validator:
                        validator_map[dst_validator].append({
                            "delegator": delegator,
                            "validator": dst_validator,
                            "amount": amount.get("value", 0) if isinstance(amount, dict) else 0,
                            "txid": tx.get("txid", ""),
                            "block_time": tx.get("block_time"),
                            "action": "redelegate_to",
                        })

                amount_value = amount.get("value", 0) if isinstance(amount, dict) else 0

                validator_map[validator].append({
                    "delegator": delegator,
                    "validator": validator,
                    "amount": amount_value,
                    "txid": tx.get("txid", ""),
                    "block_time": tx.get("block_time"),
                    "action": type_url.rsplit(".", 1)[-1],
                })

        return self._find_shared_rare_validators(validator_map)

    # ------------------------------------------------------------------ #
    # Core detection logic
    # ------------------------------------------------------------------ #

    def _find_shared_rare_validators(
        self,
        validator_map: Dict[str, List[dict]],
    ) -> List[MergeProposal]:
        """Given a validator -> delegators mapping, find address pairs
        sharing rare validators."""
        # Filter to rare validators
        rare_validators: Dict[str, List[dict]] = {}
        for validator, records in validator_map.items():
            if validator in self._top_validators:
                continue
            unique_delegators = {r["delegator"] for r in records}
            if len(unique_delegators) >= self._common_threshold:
                continue
            rare_validators[validator] = records

        # Build pair -> shared validators map
        pair_data: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        for validator, records in rare_validators.items():
            # Group by delegator
            delegator_records: Dict[str, List[dict]] = defaultdict(list)
            for rec in records:
                delegator_records[rec["delegator"]].append(rec)

            unique_delegators = sorted(delegator_records.keys())
            if len(unique_delegators) < 2:
                continue

            for i in range(len(unique_delegators)):
                for j in range(i + 1, len(unique_delegators)):
                    pair = (unique_delegators[i], unique_delegators[j])
                    pair_data[pair].append({
                        "validator": validator,
                        "records_a": delegator_records[unique_delegators[i]],
                        "records_b": delegator_records[unique_delegators[j]],
                    })

        # Generate proposals
        proposals: List[MergeProposal] = []

        for (addr_a, addr_b), shared_validators in pair_data.items():
            num_shared = len(shared_validators)

            confidence = min(
                MAX_CONFIDENCE,
                BASE_CONFIDENCE + PER_SHARED_VALIDATOR_BONUS * (num_shared - 1),
            )

            # Check timing and amount correlation across all shared validators
            timing_correlated = False
            amount_correlated = False

            for sv in shared_validators:
                records_a = sv["records_a"]
                records_b = sv["records_b"]

                # Timing check
                times_a = [r["block_time"] for r in records_a if r["block_time"]]
                times_b = [r["block_time"] for r in records_b if r["block_time"]]
                for ta in times_a:
                    for tb in times_b:
                        if abs(ta - tb) <= self._timing_window:
                            timing_correlated = True
                            break
                    if timing_correlated:
                        break

                # Amount check
                amounts_a = [r["amount"] for r in records_a if r["amount"]]
                amounts_b = [r["amount"] for r in records_b if r["amount"]]
                for aa in amounts_a:
                    for ab in amounts_b:
                        if aa > 0 and ab > 0:
                            diff = abs(aa - ab) / max(aa, ab)
                            if diff <= self._amount_tolerance:
                                amount_correlated = True
                                break
                    if amount_correlated:
                        break

            if timing_correlated:
                confidence = min(MAX_CONFIDENCE, confidence + TIMING_BONUS)
            if amount_correlated:
                confidence = min(MAX_CONFIDENCE, confidence + AMOUNT_BONUS)

            # Build description of shared validators
            validator_descs = [
                sv["validator"][:16] + "..." for sv in shared_validators[:3]
            ]
            if num_shared > 3:
                validator_descs.append(f"... and {num_shared - 3} more")

            ref_txid = ""
            for sv in shared_validators:
                for r in sv["records_a"] + sv["records_b"]:
                    if r.get("txid"):
                        ref_txid = r["txid"]
                        break
                if ref_txid:
                    break

            proposals.append(MergeProposal(
                address_a=addr_a,
                address_b=addr_b,
                confidence=round(confidence, 3),
                heuristic=self.name,
                tx_id=ref_txid,
                chain=self.chain,
                reasoning=(
                    f"Addresses share delegations to {num_shared} rare "
                    f"validator(s): {', '.join(validator_descs)}. "
                    f"{'Timing correlated. ' if timing_correlated else ''}"
                    f"{'Amount correlated. ' if amount_correlated else ''}"
                    f"Uncommon staking behaviour suggests a relationship."
                ),
                metadata={
                    "pattern": "shared_rare_delegations",
                    "shared_validator_count": num_shared,
                    "timing_correlated": timing_correlated,
                    "amount_correlated": amount_correlated,
                    "shared_validators": [
                        sv["validator"] for sv in shared_validators
                    ],
                },
            ))

        return proposals
