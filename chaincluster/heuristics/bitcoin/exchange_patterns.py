"""Exchange wallet pattern detection heuristic for Bitcoin clustering.

Cryptocurrency exchanges operate distinctive on-chain patterns that
differ markedly from individual users:

- **Hot wallets** consolidate user deposits (high fan-in) and process
  withdrawal batches (high fan-out).
- **Cold wallets** receive periodic large sweeps from the hot wallet
  and spend very rarely.
- **Hot-to-cold sweeps** are periodic, large-value transfers between
  a consistent pair of addresses.

Identifying exchange wallets is critical for clustering because exchange
addresses should generally *not* be merged with ordinary user clusters.
"""

from collections import defaultdict
from typing import Dict, List

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known exchange addresses (public attribution).  This is a small
# illustrative subset -- production deployments should ingest a full
# address-tag database.
KNOWN_EXCHANGES: Dict[str, str] = {
    "bc1qm34lsc65zpw79lxes69zkqmk6ee3ewf0j77s3": "Binance",
    "3M219KR5vEneNb47ewrPfWyb5jQ2DjxRP6": "Binance Cold",
    "1NDyJtNTjmwk5xPNhjgAMu4HDHigtobu1s": "Binance Hot",
    "bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh": "Binance Hot 2",
    "3Kzh9qAqVWQhEsfQz7zEQL1EuSx5tyNLNS": "Coinbase Cold",
    "bc1q7cyrfmck2ffu2ud3rn5l5a8yv6f0chkp0zpemf": "Kraken Hot",
    "3FHNBLobJnbCTFTVakh5TXmEneyf5PT61B": "Bitfinex Cold",
    "1Kr6QSydW9bFQG1mXiPNNu6WpJGmUa9i1g": "Bitfinex Hot",
}

# Known exchange pattern characteristics for documentation / reference
KNOWN_EXCHANGE_PATTERNS = {
    "high_fan_in": "Many inputs consolidated - hot wallet receiving deposits",
    "high_fan_out": "Many outputs - hot wallet processing withdrawals",
    "periodic_large_transfer": "Periodic large transfers between two addresses - hot-to-cold sweep",
    "very_large_utxo_set": "Very large UTXO set with infrequent spending - cold storage",
}

# Thresholds for heuristic pattern matching
FAN_OUT_THRESHOLD = 50          # outputs per single tx
DAILY_TX_THRESHOLD = 100        # unique recipient addresses per day
COLD_MIN_BALANCE_BTC = 100.0    # minimum BTC balance for cold wallet candidate
COLD_MAX_SPEND_FREQ = 5         # max outgoing txs per month
HOT_COLD_MIN_TRANSFERS = 3      # minimum recurring large transfers to flag pair
HOT_COLD_CONFIDENCE = 0.70


class ExchangePatternHeuristic(BaseHeuristic):
    """Detect hot/cold wallet patterns typically used by exchanges.

    The heuristic inspects individual transactions for fan-in / fan-out
    signatures, and provides batch methods to correlate across a
    transaction set and surface hot-cold wallet pairs.
    """

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "exchange_pattern_detection"

    @property
    def chain(self) -> str:
        return "bitcoin"

    @property
    def description(self) -> str:
        return (
            "Detect exchange hot/cold wallet patterns based on "
            "fan-in, fan-out, consolidation, and sweep behaviour."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Check whether *tx* matches known exchange patterns.

        Returns merge proposals linking identified exchange addresses
        to their known attribution, or linking hot-cold pairs.
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")

        input_addrs = self._extract_addresses(tx.get("vin", []), direction="in")
        output_addrs = self._extract_addresses(tx.get("vout", []), direction="out")

        # Flag known exchange addresses appearing in this tx
        all_addrs = input_addrs | output_addrs
        known_hits = sorted(a for a in all_addrs if a in KNOWN_EXCHANGES)

        if len(known_hits) >= 2:
            for i in range(len(known_hits)):
                for j in range(i + 1, len(known_hits)):
                    proposals.append(
                        MergeProposal(
                            address_a=known_hits[i],
                            address_b=known_hits[j],
                            confidence=0.90,
                            heuristic=self.name,
                            tx_id=txid,
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses attributed to known exchanges "
                                f"({KNOWN_EXCHANGES[known_hits[i]]}, "
                                f"{KNOWN_EXCHANGES[known_hits[j]]}) co-appear in tx {txid}"
                            ),
                            metadata={
                                "pattern": "known_exchange",
                                "exchanges": {a: KNOWN_EXCHANGES[a] for a in known_hits},
                            },
                        )
                    )

        # Detect distribution signature (hot-wallet withdrawal batch)
        if self._is_distribution_tx(tx) and input_addrs:
            sender = sorted(input_addrs)[0]
            for addr in known_hits:
                if addr != sender:
                    proposals.append(
                        MergeProposal(
                            address_a=sender,
                            address_b=addr,
                            confidence=0.65,
                            heuristic=self.name,
                            tx_id=txid,
                            chain=self.chain,
                            reasoning=(
                                f"Distribution tx (1-2 inputs, {self._calculate_fan_out(tx)} "
                                f"outputs) from {sender} - hot wallet behaviour"
                            ),
                            metadata={
                                "pattern": "distribution",
                                "fan_out": self._calculate_fan_out(tx),
                            },
                        )
                    )

        # Detect consolidation signature (deposit aggregation)
        if self._is_consolidation_tx(tx) and output_addrs:
            recipient = sorted(output_addrs)[0]
            for addr in known_hits:
                if addr != recipient:
                    proposals.append(
                        MergeProposal(
                            address_a=recipient,
                            address_b=addr,
                            confidence=0.60,
                            heuristic=self.name,
                            tx_id=txid,
                            chain=self.chain,
                            reasoning=(
                                f"Consolidation tx ({self._calculate_fan_in(tx)} inputs, "
                                f"{self._calculate_fan_out(tx)} outputs) to {recipient}"
                            ),
                            metadata={
                                "pattern": "consolidation",
                                "fan_in": self._calculate_fan_in(tx),
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------
    # Batch detection methods
    # ------------------------------------------------------------------

    def detect_hot_wallet(self, txs: list) -> list:
        """Identify candidate hot-wallet addresses from a transaction set.

        A hot wallet is characterised by:
        - Single transactions with > ``FAN_OUT_THRESHOLD`` outputs, **or**
        - More than ``DAILY_TX_THRESHOLD`` unique recipient addresses per day.

        Returns
        -------
        list[dict]
            Each entry: ``{address, pattern, confidence, evidence}``.
        """
        addr_fan_out_max: Dict[str, int] = defaultdict(int)
        addr_daily_recipients: Dict[str, Dict[str, set]] = defaultdict(
            lambda: defaultdict(set)
        )

        for tx in txs:
            fan_out = self._calculate_fan_out(tx)
            input_addrs = self._extract_addresses(tx.get("vin", []), direction="in")
            output_addrs = self._extract_addresses(tx.get("vout", []), direction="out")
            day = tx.get("status", {}).get("block_time_iso", "unknown")[:10]

            for addr in input_addrs:
                addr_fan_out_max[addr] = max(addr_fan_out_max[addr], fan_out)
                addr_daily_recipients[addr][day].update(output_addrs - {addr})

        results = []
        seen: set = set()
        for addr, max_fo in addr_fan_out_max.items():
            if addr in seen:
                continue
            evidence_parts: list = []
            if max_fo > FAN_OUT_THRESHOLD:
                evidence_parts.append(f"max_fan_out={max_fo}")

            max_daily = max(
                (len(recips) for recips in addr_daily_recipients[addr].values()),
                default=0,
            )
            if max_daily > DAILY_TX_THRESHOLD:
                evidence_parts.append(f"max_daily_unique_recipients={max_daily}")

            if evidence_parts:
                confidence = min(0.90, 0.60 + 0.05 * (max_fo / FAN_OUT_THRESHOLD))
                results.append({
                    "address": addr,
                    "pattern": "hot_wallet",
                    "confidence": round(confidence, 3),
                    "evidence": "; ".join(evidence_parts),
                })
                seen.add(addr)

        return sorted(results, key=lambda r: -r["confidence"])

    def detect_cold_wallet(self, txs: list) -> list:
        """Identify candidate cold-wallet addresses.

        Cold wallets receive large incoming transfers but spend very
        infrequently.

        Returns
        -------
        list[dict]
            Each entry: ``{address, pattern, confidence}``.
        """
        addr_incoming: Dict[str, float] = defaultdict(float)
        addr_outgoing_count: Dict[str, int] = defaultdict(int)

        for tx in txs:
            input_addrs = self._extract_addresses(tx.get("vin", []), direction="in")
            for vout in tx.get("vout", []):
                addr = vout.get("scriptpubkey_address") or vout.get("address")
                value = vout.get("value", 0)
                if addr:
                    addr_incoming[addr] += value / 1e8  # satoshis to BTC

            for addr in input_addrs:
                addr_outgoing_count[addr] += 1

        results = []
        for addr, total_btc in addr_incoming.items():
            if total_btc < COLD_MIN_BALANCE_BTC:
                continue
            out_count = addr_outgoing_count.get(addr, 0)
            if out_count <= COLD_MAX_SPEND_FREQ:
                confidence = min(0.85, 0.55 + 0.10 * (total_btc / 1000.0))
                results.append({
                    "address": addr,
                    "pattern": "cold_wallet",
                    "confidence": round(confidence, 3),
                })

        return sorted(results, key=lambda r: -r["confidence"])

    def detect_hot_cold_pair(self, txs: list) -> List[MergeProposal]:
        """Find address pairs that exhibit hot-to-cold sweep patterns.

        If address A regularly sends large amounts to address B, and B
        rarely spends, propose an A-B link as a hot-cold wallet pair
        with confidence ``HOT_COLD_CONFIDENCE``.
        """
        pair_stats: Dict[tuple, Dict] = defaultdict(
            lambda: {"count": 0, "total_value": 0.0}
        )

        for tx in txs:
            input_addrs = self._extract_addresses(tx.get("vin", []), direction="in")
            if len(input_addrs) != 1:
                continue
            sender = next(iter(input_addrs))
            for vout in tx.get("vout", []):
                recipient = vout.get("scriptpubkey_address") or vout.get("address")
                value = vout.get("value", 0) / 1e8
                if recipient and recipient != sender and value > 1.0:
                    pair_stats[(sender, recipient)]["count"] += 1
                    pair_stats[(sender, recipient)]["total_value"] += value

        cold_candidates = {e["address"] for e in self.detect_cold_wallet(txs)}

        proposals: List[MergeProposal] = []
        for (sender, recipient), stats in pair_stats.items():
            if stats["count"] < HOT_COLD_MIN_TRANSFERS:
                continue
            if recipient in cold_candidates:
                proposals.append(
                    MergeProposal(
                        address_a=sender,
                        address_b=recipient,
                        confidence=HOT_COLD_CONFIDENCE,
                        heuristic=self.name,
                        tx_id="batch_analysis",
                        chain=self.chain,
                        reasoning=(
                            f"Address {sender} sent {stats['count']} large transfers "
                            f"(total {stats['total_value']:.2f} BTC) to {recipient}, "
                            f"which exhibits cold-storage behaviour."
                        ),
                        metadata={
                            "pattern": "hot_cold_pair",
                            "transfer_count": stats["count"],
                            "total_value_btc": round(stats["total_value"], 4),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate_fan_out(tx: dict) -> int:
        """Return the number of unique output addresses in *tx*."""
        addrs: set = set()
        for vout in tx.get("vout", []):
            addr = vout.get("scriptpubkey_address") or vout.get("address")
            if addr:
                addrs.add(addr)
        return len(addrs)

    @staticmethod
    def _calculate_fan_in(tx: dict) -> int:
        """Return the number of unique input addresses in *tx*."""
        addrs: set = set()
        for vin_entry in tx.get("vin", []):
            prevout = vin_entry.get("prevout", {})
            addr = prevout.get("scriptpubkey_address") or vin_entry.get("address")
            if addr:
                addrs.add(addr)
        return len(addrs)

    def _is_consolidation_tx(self, tx: dict) -> bool:
        """Many inputs, 1-2 outputs -- typical deposit consolidation."""
        return self._calculate_fan_in(tx) >= 5 and self._calculate_fan_out(tx) <= 2

    def _is_distribution_tx(self, tx: dict) -> bool:
        """1-2 inputs, many outputs -- typical withdrawal batch."""
        return self._calculate_fan_in(tx) <= 2 and self._calculate_fan_out(tx) >= 10

    @staticmethod
    def _extract_addresses(entries: list, *, direction: str) -> set:
        """Extract unique addresses from vin or vout entries."""
        addrs: set = set()
        for entry in entries:
            if direction == "in":
                prevout = entry.get("prevout", {})
                addr = prevout.get("scriptpubkey_address") or entry.get("address")
            else:
                addr = entry.get("scriptpubkey_address") or entry.get("address")
            if addr:
                addrs.add(addr)
        return addrs
