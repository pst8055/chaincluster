"""Forensic evidence chain for tracking every clustering decision."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional
from collections import defaultdict


@dataclass
class MergeEvidence:
    """Immutable record of a single clustering merge decision.

    Every time the engine merges two addresses into the same cluster,
    a MergeEvidence record captures *why* — which heuristic, what
    confidence, which transaction triggered it, and human-readable reasoning.
    """

    heuristic_name: str
    confidence: float
    address_a: str
    address_b: str
    tx_id: str
    chain: str
    reasoning: str
    metadata: dict = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be 0.0-1.0, got {self.confidence}")
        if self.metadata is None:
            self.metadata = {}
        if not self.timestamp:
            self.timestamp = datetime.now(tz=None).isoformat()

    def to_dict(self) -> dict:
        return {
            "heuristic_name": self.heuristic_name,
            "confidence": self.confidence,
            "address_a": self.address_a,
            "address_b": self.address_b,
            "tx_id": self.tx_id,
            "chain": self.chain,
            "reasoning": self.reasoning,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MergeEvidence":
        return cls(
            heuristic_name=data["heuristic_name"],
            confidence=data["confidence"],
            address_a=data["address_a"],
            address_b=data["address_b"],
            tx_id=data["tx_id"],
            chain=data["chain"],
            reasoning=data.get("reasoning", ""),
            metadata=data.get("metadata", {}),
            timestamp=data.get("timestamp", ""),
        )


class EvidenceChain:
    """Ordered collection of MergeEvidence records with query capabilities.

    Maintains the full audit trail of every clustering decision.
    Supports filtering by address pair, heuristic, and chain.
    """

    def __init__(self):
        self._evidence: List[MergeEvidence] = []
        self._by_pair: Dict[tuple, List[MergeEvidence]] = defaultdict(list)
        self._by_heuristic: Dict[str, List[MergeEvidence]] = defaultdict(list)
        self._by_chain: Dict[str, List[MergeEvidence]] = defaultdict(list)

    def add_evidence(self, evidence: MergeEvidence):
        """Append a new evidence record."""
        self._evidence.append(evidence)
        pair = tuple(sorted([evidence.address_a, evidence.address_b]))
        self._by_pair[pair].append(evidence)
        self._by_heuristic[evidence.heuristic_name].append(evidence)
        self._by_chain[evidence.chain].append(evidence)

    def get_all(self) -> List[MergeEvidence]:
        return list(self._evidence)

    def get_evidence_for_pair(self, addr_a: str, addr_b: str) -> List[MergeEvidence]:
        pair = tuple(sorted([addr_a, addr_b]))
        return list(self._by_pair.get(pair, []))

    def get_evidence_by_heuristic(self, heuristic_name: str) -> List[MergeEvidence]:
        return list(self._by_heuristic.get(heuristic_name, []))

    def get_evidence_by_chain(self, chain: str) -> List[MergeEvidence]:
        return list(self._by_chain.get(chain, []))

    def get_evidence_for_address(self, address: str) -> List[MergeEvidence]:
        """Get all evidence records involving a specific address."""
        return [
            e for e in self._evidence
            if e.address_a == address or e.address_b == address
        ]

    def get_statistics(self) -> dict:
        """Summary statistics about the evidence chain."""
        if not self._evidence:
            return {"total": 0, "heuristics": {}, "chains": {}, "avg_confidence": 0.0}
        return {
            "total": len(self._evidence),
            "heuristics": {k: len(v) for k, v in self._by_heuristic.items()},
            "chains": {k: len(v) for k, v in self._by_chain.items()},
            "avg_confidence": sum(e.confidence for e in self._evidence) / len(self._evidence),
            "unique_pairs": len(self._by_pair),
        }

    def export_report(self, max_records: int = 100) -> str:
        """Generate a formatted text report of the evidence chain."""
        lines = [
            "=" * 70,
            "CHAINCLUSTER EVIDENCE CHAIN REPORT",
            "=" * 70,
            f"Generated: {datetime.now().isoformat()}",
            f"Total evidence records: {len(self._evidence)}",
            f"Unique address pairs: {len(self._by_pair)}",
            "",
        ]

        stats = self.get_statistics()
        lines.append("Heuristic breakdown:")
        for h, count in stats.get("heuristics", {}).items():
            lines.append(f"  {h}: {count} merges")
        lines.append("")

        lines.append("Evidence records (most recent first):")
        lines.append("-" * 70)
        for e in reversed(self._evidence[-max_records:]):
            lines.append(
                f"  [{e.heuristic_name}] {e.address_a[:16]}... <-> {e.address_b[:16]}..."
            )
            lines.append(f"    Confidence: {e.confidence:.2f} | TX: {e.tx_id[:16]}...")
            lines.append(f"    Chain: {e.chain} | Reasoning: {e.reasoning}")
            lines.append(f"    Time: {e.timestamp}")
            lines.append("")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "evidence": [e.to_dict() for e in self._evidence],
            "statistics": self.get_statistics(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvidenceChain":
        chain = cls()
        for record in data.get("evidence", []):
            chain.add_evidence(MergeEvidence.from_dict(record))
        return chain

    def __len__(self) -> int:
        return len(self._evidence)

    def __repr__(self) -> str:
        return f"EvidenceChain({len(self._evidence)} records, {len(self._by_pair)} pairs)"
