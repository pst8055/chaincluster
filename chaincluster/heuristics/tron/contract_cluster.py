"""Heuristic that clusters addresses interacting with the same Tron smart contracts.

Tron smart contract calls use the ``TriggerSmartContract`` transaction type.
Each call includes the contract address and call data (with a 4-byte method
selector, identical to Ethereum's ABI encoding).

This heuristic adapts the Ethereum contract-interaction clustering approach
for Tron, with additional awareness of Tron-specific DeFi protocols:

* **SunSwap** -- Tron's primary DEX (similar to Uniswap)
* **JustLend** -- Lending protocol on Tron
* **SUN.io** -- Yield aggregator / governance
* **JustStable (USDJ)** -- Stablecoin minting

When multiple externally-owned accounts call the same contract using the
same method selector within a short time window, it is a weak-to-moderate
signal that they share a common owner or operator (e.g. bot accounts,
exchange hot wallets, or coordinated DeFi strategies).

Confidence range: 0.3 - 0.5
"""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known Tron DeFi contract addresses (mainnet)
KNOWN_DEFI_CONTRACTS: Dict[str, str] = {
    # SunSwap V2 Router
    "TKzxdSv2FZKQrEqkKVgp5DcwEXBEKMg2Ax": "SunSwap V2 Router",
    # SunSwap V2 Factory
    "TXk8rQSAvPvBBNtqSoY6nCfsXWCSSpTVQF": "SunSwap V2 Factory",
    # JustLend
    "TX7kybeP6UwTBRHLNPYmswFESHfyjm9bAS": "JustLend",
    # SUN.io Governance
    "TSSMHYeV2uE9qYH95DqyoCuNCzEL1NvU3S": "SUN.io",
    # JustStable (USDJ)
    "TGjYzgCyPobsNS9n613wp2UoSRzJ3CW9tq": "JustStable",
    # USDT-TRC20 contract
    "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t": "USDT",
    # USDC-TRC20
    "TEkxiTehnzSmSe2XqrBj4w32RUN966rdz8": "USDC",
}

# DeFi-related method selectors (same ABI as Ethereum)
DEFI_METHOD_SELECTORS: Dict[str, str] = {
    "0x38ed1739": "swapExactTokensForTokens",
    "0x8803dbee": "swapTokensForExactTokens",
    "0x7ff36ab5": "swapExactETHForTokens",  # TRX variant
    "0x18cbafe5": "swapExactTokensForETH",  # TRX variant
    "0xa9059cbb": "transfer",
    "0x095ea7b3": "approve",
    "0x23b872dd": "transferFrom",
    "0xe8e33700": "addLiquidity",
    "0xbaa2abde": "removeLiquidity",
    "0x1249c58b": "mint",
    "0xdb006a75": "redeem",
    "0xc5ebeaec": "borrow",
    "0x0e752702": "repayBorrow",
}


class TronContractClusterHeuristic(BaseHeuristic):
    """Groups addresses that interact with the same Tron smart contracts
    in similar patterns.

    When multiple externally-owned accounts call the same contract using
    the same method selector within a short time window, it is a weak-to-
    moderate signal that they share a common owner or operator.

    Additional confidence boosts apply when:
    - The contract is a known DeFi protocol (SunSwap, JustLend, etc.)
    - The method is a DeFi action (swap, addLiquidity, etc.)
    - The callers interact with multiple shared contracts
    """

    TIME_WINDOW_SECONDS = 3600  # 1 hour default
    DEFI_CONFIDENCE_BOOST = 0.05

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "tron_contract_interaction_clustering"

    @property
    def chain(self) -> str:
        return "tron"

    @property
    def description(self) -> str:
        return (
            "Clusters addresses that call the same Tron smart contracts "
            "with the same methods within short time windows, with "
            "emphasis on DeFi protocol interactions."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions cannot produce contract co-usage signals.

        Merge proposals require at least two callers, so analysis is
        deferred to :meth:`analyze_transactions`.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Groups transactions by (contract, method_id) then looks for
        different callers inside each time window and proposes merges.
        """
        # contract_addr -> method_id -> [(caller, timestamp, tx_hash)]
        interaction_map: Dict[
            str, Dict[str, List[Tuple[str, int, str]]]
        ] = defaultdict(lambda: defaultdict(list))

        for tx in txs:
            if not self._is_contract_interaction(tx):
                continue

            caller = self._get_caller(tx)
            contract = self._get_contract_address(tx)
            method_id = self._extract_method_id(tx)
            timestamp = self._get_timestamp(tx)
            tx_hash = tx.get("txid", "")

            if caller and contract and method_id:
                interaction_map[contract][method_id].append(
                    (caller, timestamp, tx_hash)
                )

        proposals: List[MergeProposal] = []

        for contract, methods in interaction_map.items():
            for method_id, calls in methods.items():
                calls.sort(key=lambda c: c[1])
                proposals.extend(
                    self._propose_from_window(
                        contract, method_id, calls
                    )
                )

        # Phase 2: Multi-contract co-usage analysis
        proposals.extend(
            self._detect_multi_contract_overlap(interaction_map)
        )

        return proposals

    # ------------------------------------------------------------------ #
    # Windowed merge proposals
    # ------------------------------------------------------------------ #

    def _propose_from_window(
        self,
        contract: str,
        method_id: str,
        calls: List[Tuple[str, int, str]],
    ) -> List[MergeProposal]:
        """Slide a time window over *calls* and propose merges for
        distinct callers found within the same window."""
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        n = len(calls)

        is_defi_contract = contract in KNOWN_DEFI_CONTRACTS
        is_defi_method = method_id in DEFI_METHOD_SELECTORS
        contract_label = KNOWN_DEFI_CONTRACTS.get(contract, contract[:16])
        method_label = DEFI_METHOD_SELECTORS.get(method_id, method_id)

        for i in range(n):
            caller_a, ts_a, hash_a = calls[i]
            for j in range(i + 1, n):
                caller_b, ts_b, hash_b = calls[j]

                time_diff = abs(ts_b - ts_a)
                # Handle millisecond timestamps
                if time_diff > self.TIME_WINDOW_SECONDS * 1000:
                    # Likely milliseconds -- normalise
                    time_diff_seconds = time_diff / 1000
                else:
                    time_diff_seconds = time_diff

                if time_diff_seconds > self.TIME_WINDOW_SECONDS:
                    break  # sorted, so all subsequent will also exceed

                if caller_a == caller_b:
                    continue

                pair = tuple(sorted((caller_a, caller_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Base confidence scales with proximity
                proximity = 1.0 - (
                    time_diff_seconds / self.TIME_WINDOW_SECONDS
                )
                confidence = 0.3 + 0.15 * proximity  # 0.3 - 0.45

                # Boost for known DeFi contract/method
                if is_defi_contract:
                    confidence += self.DEFI_CONFIDENCE_BOOST
                if is_defi_method:
                    confidence += self.DEFI_CONFIDENCE_BOOST / 2

                confidence = round(min(confidence, 0.5), 4)

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=hash_a,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses called contract "
                            f"{contract_label} method "
                            f"{method_label} within "
                            f"{time_diff_seconds:.0f}s of each other."
                        ),
                        metadata={
                            "contract": contract,
                            "contract_name": KNOWN_DEFI_CONTRACTS.get(
                                contract, ""
                            ),
                            "method_id": method_id,
                            "method_name": DEFI_METHOD_SELECTORS.get(
                                method_id, ""
                            ),
                            "time_delta_seconds": round(
                                time_diff_seconds, 2
                            ),
                            "is_defi_contract": is_defi_contract,
                            "tx_a": hash_a,
                            "tx_b": hash_b,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Multi-contract overlap detection
    # ------------------------------------------------------------------ #

    def _detect_multi_contract_overlap(
        self,
        interaction_map: Dict[
            str, Dict[str, List[Tuple[str, int, str]]]
        ],
    ) -> List[MergeProposal]:
        """Detect address pairs that co-interact with multiple contracts.

        If two addresses both call N different contracts (N >= 2), the
        confidence is boosted because the co-usage pattern across
        multiple contracts is less likely to be coincidental.

        Confidence: 0.35 + 0.05 * (shared_contracts - 1), capped at 0.5.
        """
        # Flatten: address -> set of contracts interacted with
        address_contracts: Dict[str, Set[str]] = defaultdict(set)

        for contract, methods in interaction_map.items():
            for method_id, calls in methods.items():
                for caller, _, _ in calls:
                    address_contracts[caller].add(contract)

        proposals: List[MergeProposal] = []
        addresses = sorted(address_contracts.keys())
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]
                pair = (addr_a, addr_b)
                if pair in seen_pairs:
                    continue

                shared = address_contracts[addr_a] & address_contracts[addr_b]
                if len(shared) < 2:
                    continue

                seen_pairs.add(pair)

                # More shared contracts = higher confidence
                confidence = round(
                    min(0.35 + 0.05 * (len(shared) - 1), 0.5), 4
                )

                # Identify known DeFi protocols in the shared set
                defi_names = [
                    KNOWN_DEFI_CONTRACTS[c]
                    for c in shared
                    if c in KNOWN_DEFI_CONTRACTS
                ]

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses interacted with "
                            f"{len(shared)} shared contracts"
                            + (
                                f" including {', '.join(defi_names)}"
                                if defi_names
                                else ""
                            )
                            + "."
                        ),
                        metadata={
                            "pattern": "multi_contract_overlap",
                            "shared_contracts": sorted(shared),
                            "shared_count": len(shared),
                            "defi_protocols": defi_names,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_contract_interaction(tx: dict) -> bool:
        """Return True if the transaction is a TriggerSmartContract call."""
        contract_type = tx.get("contract_type", "")
        if contract_type == "TriggerSmartContract":
            return True

        # Fallback: check metadata for contract call indicators
        metadata = tx.get("metadata", {})
        if metadata.get("transfer_type") == "smart_contract":
            return True
        if metadata.get("contract_address"):
            return True

        return False

    @staticmethod
    def _get_caller(tx: dict) -> str:
        """Extract the calling (owner) address from a transaction."""
        inputs = tx.get("inputs", [])
        if inputs:
            return inputs[0].get("address", "")
        return ""

    @staticmethod
    def _get_contract_address(tx: dict) -> str:
        """Extract the target contract address from a transaction."""
        metadata = tx.get("metadata", {})
        if metadata.get("contract_address"):
            return metadata["contract_address"]

        outputs = tx.get("outputs", [])
        if outputs:
            return outputs[0].get("address", "")
        return ""

    @staticmethod
    def _extract_method_id(tx: dict) -> Optional[str]:
        """Extract the 4-byte method selector from the call data."""
        metadata = tx.get("metadata", {})

        # Try metadata.method_id first (set by TronAdapter)
        method_id = metadata.get("method_id", "")
        if method_id and len(method_id) >= 10:
            return method_id[:10].lower()

        # Fall back to parsing call_data
        call_data = metadata.get("call_data", "")
        if not call_data:
            return None

        data = call_data.lower()
        if data.startswith("0x"):
            data = data[2:]
        if len(data) < 8:
            return None

        return "0x" + data[:8]

    @staticmethod
    def _get_timestamp(tx: dict) -> int:
        """Extract the timestamp from a transaction.

        Returns the value in its original unit (may be seconds or
        milliseconds depending on the source).
        """
        return int(tx.get("block_time", 0) or tx.get("block_timestamp", 0))
