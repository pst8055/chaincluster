"""Heuristic that links addresses through ENS name pattern correlation."""

import re
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Suffixes commonly appended to a base ENS identity
_COMMON_SUFFIXES = re.compile(
    r"[-_]?(vault|cold|hot|main|backup|trading|defi|nft|"
    r"safe|multi|old|new|test|dev|\d+)$"
)


class ENSCorrelationHeuristic(BaseHeuristic):
    """Links addresses through ENS (Ethereum Name Service) name patterns.

    If two addresses own ENS names that share the same base name
    (e.g. alice.eth and alice-vault.eth), there is a strong signal
    they belong to the same entity.
    """

    def __init__(self, ens_records: Optional[Dict[str, str]] = None) -> None:
        """
        Parameters
        ----------
        ens_records:
            Optional mapping of {address: ens_name} to pre-seed the
            heuristic.  Additional records can be passed to
            :meth:`analyze_addresses`.
        """
        self._ens_records: Dict[str, str] = {}
        if ens_records:
            for addr, name in ens_records.items():
                self._ens_records[addr.lower()] = name.lower()

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "ens_name_correlation"

    @property
    def chain(self) -> str:
        return "ethereum"

    @property
    def description(self) -> str:
        return (
            "Correlates addresses that own ENS names sharing a common "
            "base name pattern."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """ENS correlation is inherently batch-based; single-tx analysis
        yields no results."""
        return []

    # ------------------------------------------------------------------ #
    # Batch / ENS-specific analysis
    # ------------------------------------------------------------------ #

    def analyze_addresses(
        self,
        addresses: List[str],
        ens_records: Optional[Dict[str, str]] = None,
    ) -> List[MergeProposal]:
        """Compare ENS names for the given *addresses* and propose merges
        for those sharing a common base name.

        Parameters
        ----------
        addresses:
            Ethereum addresses to consider.
        ens_records:
            Optional mapping {address: ens_name}; merged with any
            records provided at construction time.
        """
        # Merge provided records
        records: Dict[str, str] = dict(self._ens_records)
        if ens_records:
            for addr, ens_name in ens_records.items():
                records[addr.lower()] = ens_name.lower()

        # Filter to addresses that actually have ENS names
        named: Dict[str, str] = {}
        for addr in addresses:
            a = addr.lower()
            if a in records:
                named[a] = records[a]

        if len(named) < 2:
            return []

        # Group addresses by base name
        base_groups: Dict[str, List[Tuple[str, str]]] = {}
        for addr, ens_name in named.items():
            base = self._extract_base_name(ens_name)
            base_groups.setdefault(base, []).append((addr, ens_name))

        proposals: List[MergeProposal] = []
        for base, group in base_groups.items():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    addr_a, name_a = group[i]
                    addr_b, name_b = group[j]
                    similarity = self._calculate_name_similarity(
                        name_a, name_b
                    )
                    proposals.append(
                        MergeProposal(
                            address_a=addr_a,
                            address_b=addr_b,
                            confidence=0.7,
                            heuristic=self.name,
                            tx_id="",
                            chain=self.chain,
                            reasoning=(
                                "ENS names '{}' and '{}' share "
                                "base name '{}' "
                                "(similarity {:.2f}).".format(
                                    name_a, name_b, base, similarity
                                )
                            ),
                            metadata={
                                "ens_a": name_a,
                                "ens_b": name_b,
                                "base_name": base,
                                "name_similarity": round(similarity, 4),
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_base_name(ens_name: str) -> str:
        """Strip the .eth TLD and common identity suffixes to produce
        a canonical base name.

        Examples::

            alice.eth          -> alice
            alice-vault.eth    -> alice
            alice-cold-2.eth   -> alice-cold  (iterative stripping)
            bob_hot.eth        -> bob
        """
        name = ens_name.lower().strip()
        # Remove .eth suffix
        if name.endswith(".eth"):
            name = name[: -len(".eth")]
        # Iteratively strip known suffixes
        prev = None
        while name != prev:
            prev = name
            name = _COMMON_SUFFIXES.sub("", name)
        return name

    @staticmethod
    def _calculate_name_similarity(name_a: str, name_b: str) -> float:
        """Return a similarity score in [0.0, 1.0] between two ENS names.

        Uses a simple ratio of the longest common prefix length to the
        length of the longer name, boosted when both names share the
        same base after suffix stripping.
        """
        a = name_a.lower().replace(".eth", "")
        b = name_b.lower().replace(".eth", "")

        if a == b:
            return 1.0

        # Longest common prefix
        common = 0
        for ca, cb in zip(a, b):
            if ca == cb:
                common += 1
            else:
                break

        max_len = max(len(a), len(b), 1)
        return common / max_len
