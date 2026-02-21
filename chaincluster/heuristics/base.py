"""Abstract base class and data structures for clustering heuristics."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

from chaincluster.core.evidence import MergeEvidence


@dataclass
class MergeProposal:
    """A proposed merge between two addresses.

    Represents the heuristic engine's suggestion that two addresses
    belong to the same entity, along with the supporting evidence.
    """

    address_a: str
    address_b: str
    confidence: float  # 0.0 - 1.0
    heuristic: str
    tx_id: str
    chain: str
    reasoning: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def to_evidence(self) -> MergeEvidence:
        """Convert this proposal into a persisted MergeEvidence record."""
        return MergeEvidence(
            heuristic_name=self.heuristic,
            confidence=self.confidence,
            address_a=self.address_a,
            address_b=self.address_b,
            tx_id=self.tx_id,
            chain=self.chain,
            reasoning=self.reasoning,
            metadata=self.metadata,
        )


class BaseHeuristic(ABC):
    """Abstract base class for clustering heuristics.

    Every concrete heuristic must declare its *name*, *chain*, and
    *description*, and implement :meth:`analyze_transaction` which
    inspects a single decoded transaction and returns zero or more
    :class:`MergeProposal` instances.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Machine-readable identifier for this heuristic."""
        ...

    @property
    @abstractmethod
    def chain(self) -> str:
        """Blockchain this heuristic applies to (e.g. 'bitcoin')."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable one-liner explaining the heuristic."""
        ...

    @abstractmethod
    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single transaction and return merge proposals."""
        ...

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Convenience batch method -- iterates *txs* and collects proposals."""
        proposals: List[MergeProposal] = []
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))
        return proposals
