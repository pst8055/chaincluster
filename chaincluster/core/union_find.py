"""Union-Find (Disjoint Set Union) with evidence tracking.

Provides the core clustering data structure used by ChainCluster.  Each
address starts in its own singleton set.  When a heuristic proposes that
two addresses belong to the same entity, union() merges the sets
and records the supporting MergeEvidence.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set

from chaincluster.core.evidence import MergeEvidence


class UnionFind:
    """Weighted Union-Find with path compression and evidence tracking.

    Addresses are lazily initialised the first time they appear in
    find() or union().
    """

    def __init__(self) -> None:
        self._parent: Dict[str, str] = {}
        self._rank: Dict[str, int] = {}
        self._evidence: Dict[str, List[MergeEvidence]] = defaultdict(list)

    def find(self, address: str) -> str:
        """Return the representative (root) element of address's set."""
        if address not in self._parent:
            self._parent[address] = address
            self._rank[address] = 0
            return address

        root = address
        while self._parent[root] != root:
            root = self._parent[root]

        current = address
        while self._parent[current] != root:
            next_parent = self._parent[current]
            self._parent[current] = root
            current = next_parent

        return root

    def union(self, addr_a: str, addr_b: str, evidence: MergeEvidence) -> str:
        """Merge the sets containing addr_a and addr_b."""
        root_a = self.find(addr_a)
        root_b = self.find(addr_b)

        if root_a == root_b:
            self._evidence[root_a].append(evidence)
            return root_a

        if self._rank[root_a] < self._rank[root_b]:
            root_a, root_b = root_b, root_a

        self._parent[root_b] = root_a
        if self._rank[root_a] == self._rank[root_b]:
            self._rank[root_a] += 1

        self._evidence[root_a].extend(self._evidence.pop(root_b, []))
        self._evidence[root_a].append(evidence)

        return root_a

    def get_cluster(self, address: str) -> Set[str]:
        """Return all addresses in the same cluster as address."""
        root = self.find(address)
        return {a for a in self._parent if self.find(a) == root}

    def get_all_clusters(self) -> Dict[str, Set[str]]:
        """Return all clusters as {representative: set of members}."""
        clusters: Dict[str, Set[str]] = defaultdict(set)
        for addr in self._parent:
            clusters[self.find(addr)].add(addr)
        return dict(clusters)

    def get_merge_evidence(self, address: str) -> List[MergeEvidence]:
        """Return all evidence records for the cluster containing address."""
        root = self.find(address)
        return list(self._evidence.get(root, []))

    def __len__(self) -> int:
        """Return the number of disjoint clusters."""
        if not self._parent:
            return 0
        roots = {self.find(a) for a in self._parent}
        return len(roots)

    def __contains__(self, address: str) -> bool:
        return address in self._parent

    def __repr__(self) -> str:
        return f"UnionFind(addresses={len(self._parent)}, clusters={len(self)})"
