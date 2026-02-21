"""ICP (Internet Computer) clustering heuristics.

This package provides heuristics specific to the Internet Computer protocol:

- **CanisterInteractionHeuristic** -- clusters principals by shared canister
  (smart contract) interaction patterns, with emphasis on rare canisters.
- **NeuronStakingHeuristic** -- clusters principals by NNS neuron staking
  patterns, hotkey sharing, dissolve delay matching, and governance operations.
- **ICRCTransferHeuristic** -- clusters principals by ICRC-1/ICRC-2 token
  transfer patterns including pass-through, consolidation, distribution,
  and approval relationships.
"""

from chaincluster.heuristics.icp.canister_interaction import CanisterInteractionHeuristic
from chaincluster.heuristics.icp.neuron_staking import NeuronStakingHeuristic
from chaincluster.heuristics.icp.icrc_transfer import ICRCTransferHeuristic

__all__ = [
    "CanisterInteractionHeuristic",
    "NeuronStakingHeuristic",
    "ICRCTransferHeuristic",
]
