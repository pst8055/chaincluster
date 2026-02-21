"""Heuristic that clusters addresses by DEX trading behaviour."""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known DEX router contract addresses (Ethereum mainnet)
KNOWN_DEX_ROUTERS: Dict[str, str] = {
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d": "Uniswap V2",
    "0xe592427a0aece92de3edee1f18e0157c05861564": "Uniswap V3",
    "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f": "SushiSwap",
    "0x1111111254fb6c44bac0bed2854e76f90643097d": "1inch",
}


class DEXPatternHeuristic(BaseHeuristic):
    """Analyses DEX trading behaviour to cluster addresses.

    If different addresses trade the same token pair on a DEX within a
    short time window and with similar amounts, they may be controlled
    by the same entity (e.g. splitting orders across wallets).
    The heuristic also detects sandwich-attack patterns.
    """

    DEFAULT_WINDOW_SECONDS = 300  # 5 minutes

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "dex_trading_patterns"

    @property
    def chain(self) -> str:
        return "ethereum"

    @property
    def description(self) -> str:
        return (
            "Clusters addresses that trade the same pairs on DEXes "
            "in correlated time windows."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Tag a single transaction as a DEX interaction if applicable.

        A single trade cannot produce a merge proposal on its own;
        returns an empty list.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis: group DEX trades by pair + time window and
        propose merges for different traders showing correlated activity."""
        dex_trades: List[dict] = []
        for tx in txs:
            info = self._identify_dex_interaction(tx)
            if info is not None:
                info["_tx"] = tx
                dex_trades.append(info)

        proposals: List[MergeProposal] = []
        proposals.extend(self._cluster_by_pair_and_window(dex_trades))
        proposals.extend(self._detect_sandwich_pattern(dex_trades))
        return proposals

    # ------------------------------------------------------------------ #
    # DEX identification
    # ------------------------------------------------------------------ #

    @staticmethod
    def _identify_dex_interaction(tx: dict) -> Optional[dict]:
        """Return a descriptor dict if *tx* interacts with a known DEX
        router, else ``None``."""
        to_addr = tx.get("to_addr", tx.get("to", "")).lower()
        if to_addr not in KNOWN_DEX_ROUTERS:
            return None

        input_data = tx.get("input_data", tx.get("input", ""))
        method_id = None
        if input_data and len(input_data) > 10:
            method_id = input_data[:10].lower()

        return {
            "dex_name": KNOWN_DEX_ROUTERS[to_addr],
            "router_address": to_addr,
            "method_id": method_id,
            "trader": tx.get("from_addr", tx.get("from", "")).lower(),
            "timestamp": int(tx.get("timestamp", tx.get("block_timestamp", 0))),
            "value": tx.get("value", 0),
            "tx_hash": tx.get("hash", tx.get("tx_hash", "")),
        }

    # ------------------------------------------------------------------ #
    # Pair + window clustering
    # ------------------------------------------------------------------ #

    def _cluster_by_pair_and_window(
        self, trades: List[dict]
    ) -> List[MergeProposal]:
        """Group trades by (dex, method_id) -- a rough proxy for trading
        pair -- then compare traders inside time windows."""
        # (dex_name, method_id) -> [trade]
        groups: Dict[Tuple[str, Optional[str]], List[dict]] = defaultdict(list)
        for t in trades:
            key = (t["dex_name"], t.get("method_id"))
            groups[key].append(t)

        proposals: List[MergeProposal] = []
        for key, group in groups.items():
            windowed = self._group_by_trading_window(
                group, self.DEFAULT_WINDOW_SECONDS
            )
            for window in windowed:
                proposals.extend(self._proposals_from_window(key, window))

        return proposals

    def _proposals_from_window(
        self,
        key: Tuple[str, Optional[str]],
        window: List[dict],
    ) -> List[MergeProposal]:
        """Generate merge proposals for distinct traders in a window."""
        proposals: List[MergeProposal] = []
        seen: Set[Tuple[str, str]] = set()
        dex_name, method_id = key

        for i in range(len(window)):
            for j in range(i + 1, len(window)):
                a = window[i]
                b = window[j]
                trader_a = a["trader"]
                trader_b = b["trader"]
                if trader_a == trader_b:
                    continue

                pair = tuple(sorted((trader_a, trader_b)))
                if pair in seen:
                    continue
                seen.add(pair)

                # Higher confidence when trade values are similar
                val_a = float(a.get("value", 0) or 0)
                val_b = float(b.get("value", 0) or 0)
                amount_sim = self._amount_similarity(val_a, val_b)
                confidence = 0.3 + 0.2 * amount_sim  # 0.3 - 0.5

                time_delta = abs(a["timestamp"] - b["timestamp"])

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=a["tx_hash"],
                        chain=self.chain,
                        reasoning=(
                            "Both traded on {} (method {}) "
                            "within {}s; value similarity "
                            "{:.2f}.".format(
                                dex_name, method_id, time_delta, amount_sim
                            )
                        ),
                        metadata={
                            "dex": dex_name,
                            "method_id": method_id,
                            "time_delta_seconds": time_delta,
                            "amount_similarity": round(amount_sim, 4),
                            "tx_a": a["tx_hash"],
                            "tx_b": b["tx_hash"],
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Sandwich pattern detection
    # ------------------------------------------------------------------ #

    def _detect_sandwich_pattern(
        self, trades: List[dict]
    ) -> List[MergeProposal]:
        """Detect front-run / back-run sandwich patterns.

        A sandwich is: attacker_tx (buy) -> victim_tx -> attacker_tx
        (sell), all to the same DEX within the same block or very short
        window.  The two attacker txs are proposed as same-entity."""
        sorted_trades = sorted(trades, key=lambda t: t["timestamp"])
        proposals: List[MergeProposal] = []
        seen: Set[Tuple[str, str]] = set()

        for i in range(len(sorted_trades) - 2):
            t1 = sorted_trades[i]
            t2 = sorted_trades[i + 1]
            t3 = sorted_trades[i + 2]

            # All three must hit the same router
            if not (
                t1["router_address"]
                == t2["router_address"]
                == t3["router_address"]
            ):
                continue

            # Sandwich: t1 and t3 from same trader, t2 is victim
            if t1["trader"] == t3["trader"] and t1["trader"] != t2["trader"]:
                # t1 and t3 are already same address -- no merge needed
                continue

            # Alternative: t1 and t3 from *different* addresses but the
            # timing + pattern suggests same controller
            time_span = t3["timestamp"] - t1["timestamp"]
            if time_span > 30:  # must be very tight
                continue

            if t1["trader"] != t2["trader"] and t3["trader"] != t2["trader"]:
                pair = tuple(sorted((t1["trader"], t3["trader"])))
                if t1["trader"] == t3["trader"] or pair in seen:
                    continue
                seen.add(pair)

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=0.45,
                        heuristic=self.name,
                        tx_id=t1["tx_hash"],
                        chain=self.chain,
                        reasoning=(
                            "Possible sandwich pattern on "
                            "{}: front-run and back-run "
                            "from different addresses within {}s.".format(
                                t1["dex_name"], time_span
                            )
                        ),
                        metadata={
                            "pattern": "sandwich",
                            "dex": t1["dex_name"],
                            "time_span_seconds": time_span,
                            "tx_front": t1["tx_hash"],
                            "tx_victim": t2["tx_hash"],
                            "tx_back": t3["tx_hash"],
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _group_by_trading_window(
        txs: List[dict], window_seconds: int = 300
    ) -> List[List[dict]]:
        """Partition *txs* into groups where consecutive trades are no
        more than *window_seconds* apart."""
        if not txs:
            return []

        sorted_txs = sorted(txs, key=lambda t: t["timestamp"])
        groups: List[List[dict]] = [[sorted_txs[0]]]

        for tx in sorted_txs[1:]:
            if tx["timestamp"] - groups[-1][-1]["timestamp"] <= window_seconds:
                groups[-1].append(tx)
            else:
                groups.append([tx])

        return groups

    @staticmethod
    def _amount_similarity(a: float, b: float) -> float:
        """Return similarity of two amounts in [0.0, 1.0]."""
        if a == 0 and b == 0:
            return 1.0
        if a == 0 or b == 0:
            return 0.0
        ratio = min(a, b) / max(a, b)
        return ratio
