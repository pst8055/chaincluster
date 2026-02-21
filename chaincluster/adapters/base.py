"""Base adapter interface for blockchain data sources."""

from abc import ABC, abstractmethod
from typing import Any


class ChainAdapter(ABC):
    """Abstract base class for all blockchain adapters."""

    @property
    @abstractmethod
    def chain_name(self) -> str:
        ...

    @property
    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def normalize_address(self, address: str) -> str:
        ...

    @abstractmethod
    def get_transaction(self, txid: str) -> dict:
        ...

    @abstractmethod
    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        ...

    @abstractmethod
    def get_utxos(self, address: str) -> list[dict]:
        ...

    @abstractmethod
    def get_block(self, block_id) -> dict:
        ...

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        return [self.get_transaction(txid) for txid in txids]

    def get_address_info(self, address: str) -> dict:
        return {}

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
