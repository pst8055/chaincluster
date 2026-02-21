"""Heuristic that links addresses interacting with the same Solana programs.

If two addresses invoke the same on-chain program using the same instruction
types within a short time window, there is a weak-to-moderate signal that
they may be operated by the same entity.  The signal is strongest when the
program is unusual or specialised (i.e. not the System Program, Token
Program, or other ubiquitous infrastructure programs).
"""

from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known infrastructure programs that are too common to serve as a
# meaningful clustering signal on their own.
_COMMON_PROGRAMS: FrozenSet[str] = frozenset({
    "11111111111111111111111111111111",                   # System Program
    "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",      # SPL Token
    "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb",      # Token-2022
    "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL",     # ATA Program
    "ComputeBudget111111111111111111111111111111",        # Compute Budget
    "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr",     # Memo v2
    "Memo1UhkJBfCR6MNDh1n5hYDJmU3GkXUYGD5PXsDMq",      # Memo v1
    "Vote111111111111111111111111111111111111111",        # Vote Program
    "Stake11111111111111111111111111111111111111",        # Stake Program
    "SysvarRent111111111111111111111111111111111",        # Sysvar Rent
    "SysvarC1ock11111111111111111111111111111111",        # Sysvar Clock
})


class ProgramInteractionHeuristic(BaseHeuristic):
    """Clusters addresses that interact with the same Solana program using
    the same instruction types within a configurable time window.

    Confidence ranges from 0.3 (common programs, far apart in time) to
    0.5 (rare/specialised programs, close in time).

    The heuristic is particularly valuable for niche DeFi protocols,
    custom programs, or NFT minting contracts that attract a limited
    user base.
    """

    # Default time window: 1 hour.
    TIME_WINDOW_SECONDS: int = 3600

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.3
    _CONFIDENCE_MAX: float = 0.5

    # Boost applied when the program is not in the common set
    _RARE_PROGRAM_BOOST: float = 0.1

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "solana_program_interaction"

    @property
    def chain(self) -> str:
        return "solana"

    @property
    def description(self) -> str:
        return (
            "Links addresses that invoke the same Solana program with "
            "the same instruction types within a short time window."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry no cross-address signal."""
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Groups transactions by ``(program_id, instruction_type)`` and
        looks for distinct callers within the configured time window,
        proposing merges for each qualifying pair.
        """
        # program_id -> instruction_type -> [(caller, timestamp, tx_sig)]
        interaction_map: Dict[str, Dict[str, List[Tuple[str, int, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )

        for tx in txs:
            callers = self._extract_signers(tx)
            if not callers:
                continue

            timestamp = int(tx.get("block_time") or tx.get("block_timestamp", 0))
            tx_sig = tx.get("txid", tx.get("signature", ""))

            for ix in tx.get("instructions", []):
                program_id = ix.get("program_id", "")
                if not program_id:
                    continue

                ix_type = ix.get("type", ix.get("data", "unknown"))

                for caller in callers:
                    interaction_map[program_id][ix_type].append(
                        (caller, timestamp, tx_sig)
                    )

        # Generate merge proposals
        proposals: List[MergeProposal] = []

        for program_id, ix_types in interaction_map.items():
            is_rare = program_id not in _COMMON_PROGRAMS

            for ix_type, calls in ix_types.items():
                calls.sort(key=lambda c: c[1])
                proposals.extend(
                    self._propose_from_window(
                        program_id, ix_type, calls, is_rare
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _propose_from_window(
        self,
        program_id: str,
        ix_type: str,
        calls: List[Tuple[str, int, str]],
        is_rare_program: bool,
    ) -> List[MergeProposal]:
        """Slide a time window over *calls* and propose merges for
        distinct callers found within the same window."""
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        n = len(calls)

        for i in range(n):
            caller_a, ts_a, sig_a = calls[i]
            for j in range(i + 1, n):
                caller_b, ts_b, sig_b = calls[j]

                time_diff = ts_b - ts_a
                if time_diff > self.TIME_WINDOW_SECONDS:
                    break  # calls are sorted, no point continuing

                if caller_a == caller_b:
                    continue

                pair = tuple(sorted((caller_a, caller_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Confidence: closer in time => higher confidence
                proximity = 1.0 - (time_diff / self.TIME_WINDOW_SECONDS)
                base_conf = (
                    self._CONFIDENCE_MIN
                    + (self._CONFIDENCE_MAX - self._CONFIDENCE_MIN) * proximity
                )

                # Boost for rare / specialised programs
                if is_rare_program:
                    confidence = min(
                        base_conf + self._RARE_PROGRAM_BOOST,
                        self._CONFIDENCE_MAX,
                    )
                else:
                    # Common programs get the lower end of the range
                    confidence = min(base_conf, self._CONFIDENCE_MIN + 0.1)

                confidence = round(confidence, 4)

                program_label = (
                    f"{program_id[:8]}..{program_id[-4:]}"
                    if len(program_id) > 16
                    else program_id
                )

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=sig_a,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses called program {program_label} "
                            f"instruction '{ix_type}' within {time_diff}s. "
                            f"{'Rare program (boosted).' if is_rare_program else 'Common program.'}"
                        ),
                        metadata={
                            "program_id": program_id,
                            "instruction_type": ix_type,
                            "time_delta_seconds": time_diff,
                            "is_rare_program": is_rare_program,
                            "tx_a": sig_a,
                            "tx_b": sig_b,
                        },
                    )
                )

        return proposals

    @staticmethod
    def _extract_signers(tx: dict) -> List[str]:
        """Return the list of signer addresses from a normalised Solana
        transaction.

        Checks ``account_keys`` for entries with ``signer=True``, falling
        back to the first entry in ``inputs`` if account_keys are absent.
        """
        signers: List[str] = []

        # Primary: use account_keys metadata
        for ak in tx.get("account_keys", []):
            if isinstance(ak, dict) and ak.get("signer"):
                pubkey = ak.get("pubkey", "")
                if pubkey and pubkey not in signers:
                    signers.append(pubkey)

        if signers:
            return signers

        # Fallback: treat the first input as the signer/fee-payer
        for inp in tx.get("inputs", []):
            addr = inp.get("address", "")
            if addr and addr not in signers:
                signers.append(addr)
                break  # only the first input as fallback

        return signers
