#!/usr/bin/env python3
"""Cross-chain fund tracing through bridge protocols.

Demonstrates: Bridge correlation, amount matching across chains,
timing analysis, and unified multi-chain clustering.

Models a scenario where an attacker moves funds from Bitcoin to Ethereum
via a bridge protocol (e.g., renBTC/WBTC wrapping), then launders on both
chains simultaneously. The investigation correlates activity across chains
using timing windows, amount matching, and bridge event logs.
"""

import sys
import os
import json
import hashlib
import time
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chaincluster.config import load_config, ChainClusterConfig
from chaincluster.core.evidence import MergeEvidence
from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Known addresses for this cross-chain investigation
# ---------------------------------------------------------------------------

# Bitcoin side -- attacker addresses
BTC_ATTACKER_PRIMARY = "1DrK44np3gMKuvcGeFVv9Jk67brFPvjHkM"
BTC_ATTACKER_CHANGE = "1CFBdvaiCFMf8RbB2VCG5546wNBZEM87Ht"
BTC_BRIDGE_CUSTODY = "3LYJfcfHPXYJreMsASk2jkn69LWEYKzexb"  # bridge custody addr

# Ethereum side -- attacker addresses
ETH_ATTACKER_PRIMARY = "0x71C7656EC7ab88b098defB751B7401B5f6d8976F"
ETH_ATTACKER_SECONDARY = "0x2B5AD5c4795c026514f8317c7a215E218DcCD6cF"
ETH_BRIDGE_CONTRACT = "0xe78A0F7E598Cc8b0Bb87894B0F60dD2a88d6a8Ab"  # bridge contract

# Bridge protocol metadata
BRIDGE_FEE_BPS = 15  # 0.15% bridge fee
BRIDGE_TIME_WINDOW_SECS = 7200  # 2 hour correlation window


# ---------------------------------------------------------------------------
# Union-Find (shared pattern)
# ---------------------------------------------------------------------------
class UnionFind:
    """Weighted Union-Find with path compression for address clustering."""

    def __init__(self):
        self._parent = {}
        self._rank = {}

    def find(self, x: str) -> str:
        key = x.lower() if x.startswith("0x") else x
        if key not in self._parent:
            self._parent[key] = key
            self._rank[key] = 0
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        curr = key
        while self._parent[curr] != root:
            self._parent[curr], curr = root, self._parent[curr]
        return root

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return True

    def clusters(self) -> dict:
        groups = defaultdict(set)
        for addr in self._parent:
            groups[self.find(addr)].add(addr)
        return dict(groups)


# ---------------------------------------------------------------------------
# Cross-chain heuristics
# ---------------------------------------------------------------------------
class BridgeCorrelationHeuristic(BaseHeuristic):
    """Correlate bridge deposits on chain A with mints on chain B using
    amount matching and timing windows."""

    @property
    def name(self) -> str:
        return "bridge_correlation"

    @property
    def chain(self) -> str:
        return "cross-chain"

    @property
    def description(self) -> str:
        return "Correlate bridge deposit/mint pairs across chains by amount and timing"

    def __init__(self, fee_bps: int = 15, time_window: int = 7200):
        self._fee_bps = fee_bps
        self._time_window = time_window

    def correlate_events(
        self,
        deposits: List[dict],
        mints: List[dict],
    ) -> List[Tuple[dict, dict, float]]:
        """Match deposit events on the source chain with mint events on the
        destination chain.

        Returns list of (deposit, mint, confidence) tuples.
        """
        matches = []
        used_mints = set()

        for dep in sorted(deposits, key=lambda d: d.get("timestamp", 0)):
            dep_amount = dep.get("amount_satoshi", 0)
            dep_time = dep.get("timestamp", 0)

            # Expected amount on ETH side (minus bridge fee)
            expected_amount = dep_amount * (10000 - self._fee_bps) / 10000

            best_match = None
            best_confidence = 0.0

            for j, mint in enumerate(mints):
                if j in used_mints:
                    continue

                mint_amount = mint.get("amount_satoshi", 0)
                mint_time = mint.get("timestamp", 0)

                # Time window check
                time_diff = abs(mint_time - dep_time)
                if time_diff > self._time_window:
                    continue

                # Amount matching (allow 0.5% tolerance for fee variations)
                if expected_amount == 0:
                    continue
                amount_ratio = mint_amount / expected_amount
                if not (0.995 <= amount_ratio <= 1.005):
                    continue

                # Confidence scoring
                time_score = max(0, 1.0 - (time_diff / self._time_window))
                amount_score = 1.0 - abs(1.0 - amount_ratio) * 200
                confidence = 0.5 * time_score + 0.5 * amount_score

                if confidence > best_confidence:
                    best_confidence = confidence
                    best_match = (j, mint)

            if best_match and best_confidence > 0.5:
                j, mint = best_match
                used_mints.add(j)
                matches.append((dep, mint, best_confidence))

        return matches

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single-tx analysis is not applicable for cross-chain correlation."""
        return []


class AtomicSwapHeuristic(BaseHeuristic):
    """Detect potential atomic swap patterns between BTC and ETH."""

    @property
    def name(self) -> str:
        return "atomic_swap_detection"

    @property
    def chain(self) -> str:
        return "cross-chain"

    @property
    def description(self) -> str:
        return "Detect hash-time-locked contract patterns suggesting atomic swaps"

    def detect_htlc_pattern(self, btc_tx: dict, eth_tx: dict) -> Optional[MergeProposal]:
        """Check if a BTC tx and ETH tx share HTLC characteristics.

        HTLC indicators: similar hash preimage references, complementary
        timing (one locks, other unlocks), matching value ratios near
        market exchange rate.
        """
        btc_txid = btc_tx.get("txid", "")
        eth_txid = eth_tx.get("txid", eth_tx.get("hash", ""))

        # Check for hash preimage in metadata
        btc_preimage = btc_tx.get("metadata", {}).get("htlc_hash", "")
        eth_preimage = eth_tx.get("metadata", {}).get("htlc_hash", "")

        if btc_preimage and eth_preimage and btc_preimage == eth_preimage:
            btc_addr = btc_tx.get("inputs", [{}])[0].get("address", "")
            eth_addr = (eth_tx.get("from") or "").lower()

            if btc_addr and eth_addr:
                return MergeProposal(
                    address_a=btc_addr,
                    address_b=eth_addr,
                    confidence=0.85,
                    heuristic=self.name,
                    tx_id=f"{btc_txid[:16]}:{eth_txid[:16]}",
                    chain=self.chain,
                    reasoning=(
                        f"HTLC preimage match between BTC tx {btc_txid[:12]}... "
                        f"and ETH tx {eth_txid[:12]}..."
                    ),
                    metadata={
                        "btc_txid": btc_txid,
                        "eth_txid": eth_txid,
                        "htlc_hash": btc_preimage,
                    },
                )
        return None

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        return []


# ---------------------------------------------------------------------------
# Sample cross-chain transaction builder
# ---------------------------------------------------------------------------
def _generate_sample_bridge_data():
    """Build synthetic cross-chain bridge transaction data.

    Scenario:
    1. Attacker has BTC from ransomware (connects to BTC investigation)
    2. Sends BTC to bridge custody address
    3. Bridge mints WBTC on Ethereum to attacker's ETH address
    4. Attacker splits WBTC across wallets on Ethereum
    5. A separate atomic swap also links a BTC address to an ETH address
    """

    btc_txs = []
    eth_txs = []
    bridge_deposits = []
    bridge_mints = []

    base_time = 1648000000  # March 2022

    # --- BTC TX 1: Attacker consolidates BTC ---
    btc_txs.append({
        "txid": hashlib.sha256(b"btc_consolidation").hexdigest(),
        "chain": "bitcoin",
        "inputs": [
            {"address": BTC_ATTACKER_PRIMARY, "value": 500000000},   # 5 BTC
            {"address": BTC_ATTACKER_CHANGE, "value": 200000000},    # 2 BTC
        ],
        "outputs": [
            {"address": BTC_ATTACKER_PRIMARY, "value": 699900000,    # 6.999 BTC
             "script_type": "p2pkh"},
            {"address": "1MixerOutputXXXXXXXXXXXXXXXXXXXXX"[:34], "value": 50000,
             "script_type": "p2sh"},
        ],
        "fee": 50000,
        "block_height": 727000,
        "block_time": base_time,
        "is_coinbase": False,
    })

    # --- BTC TX 2: Send 3 BTC to bridge custody ---
    bridge_deposit_amount = 300000000  # 3 BTC in satoshi
    btc_txs.append({
        "txid": hashlib.sha256(b"btc_bridge_deposit_1").hexdigest(),
        "chain": "bitcoin",
        "inputs": [
            {"address": BTC_ATTACKER_PRIMARY, "value": 699900000},
        ],
        "outputs": [
            {"address": BTC_BRIDGE_CUSTODY, "value": bridge_deposit_amount,
             "script_type": "p2sh"},
            {"address": BTC_ATTACKER_CHANGE, "value": 399800000,
             "script_type": "p2pkh"},
        ],
        "fee": 100000,
        "block_height": 727010,
        "block_time": base_time + 600,
        "is_coinbase": False,
    })
    bridge_deposits.append({
        "chain": "bitcoin",
        "address": BTC_ATTACKER_PRIMARY,
        "bridge_address": BTC_BRIDGE_CUSTODY,
        "amount_satoshi": bridge_deposit_amount,
        "timestamp": base_time + 600,
        "txid": hashlib.sha256(b"btc_bridge_deposit_1").hexdigest(),
    })

    # --- BTC TX 3: Second bridge deposit (2 BTC) ---
    bridge_deposit_2 = 200000000  # 2 BTC
    btc_txs.append({
        "txid": hashlib.sha256(b"btc_bridge_deposit_2").hexdigest(),
        "chain": "bitcoin",
        "inputs": [
            {"address": BTC_ATTACKER_CHANGE, "value": 399800000},
        ],
        "outputs": [
            {"address": BTC_BRIDGE_CUSTODY, "value": bridge_deposit_2,
             "script_type": "p2sh"},
            {"address": BTC_ATTACKER_PRIMARY, "value": 199700000,
             "script_type": "p2pkh"},
        ],
        "fee": 100000,
        "block_height": 727050,
        "block_time": base_time + 3600,
        "is_coinbase": False,
    })
    bridge_deposits.append({
        "chain": "bitcoin",
        "address": BTC_ATTACKER_CHANGE,
        "bridge_address": BTC_BRIDGE_CUSTODY,
        "amount_satoshi": bridge_deposit_2,
        "timestamp": base_time + 3600,
        "txid": hashlib.sha256(b"btc_bridge_deposit_2").hexdigest(),
    })

    # --- ETH TX 1: Bridge mints WBTC for deposit 1 (minus 0.15% fee) ---
    mint_amount_1 = int(bridge_deposit_amount * (10000 - BRIDGE_FEE_BPS) / 10000)
    eth_txs.append({
        "txid": hashlib.sha256(b"eth_bridge_mint_1").hexdigest(),
        "hash": hashlib.sha256(b"eth_bridge_mint_1").hexdigest(),
        "chain": "ethereum",
        "from": ETH_BRIDGE_CONTRACT.lower(),
        "to": ETH_ATTACKER_PRIMARY.lower(),
        "value": 0,
        "timestamp": base_time + 1800,  # 30 min after deposit
        "block_number": 14400000,
        "token_transfers": [
            {"from": "0x0000000000000000000000000000000000000000",
             "to": ETH_ATTACKER_PRIMARY.lower(),
             "token": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
             "token_name": "WBTC",
             "value": mint_amount_1},
        ],
    })
    bridge_mints.append({
        "chain": "ethereum",
        "address": ETH_ATTACKER_PRIMARY.lower(),
        "bridge_contract": ETH_BRIDGE_CONTRACT.lower(),
        "amount_satoshi": mint_amount_1,
        "timestamp": base_time + 1800,
        "txid": hashlib.sha256(b"eth_bridge_mint_1").hexdigest(),
    })

    # --- ETH TX 2: Bridge mints WBTC for deposit 2 ---
    mint_amount_2 = int(bridge_deposit_2 * (10000 - BRIDGE_FEE_BPS) / 10000)
    eth_txs.append({
        "txid": hashlib.sha256(b"eth_bridge_mint_2").hexdigest(),
        "hash": hashlib.sha256(b"eth_bridge_mint_2").hexdigest(),
        "chain": "ethereum",
        "from": ETH_BRIDGE_CONTRACT.lower(),
        "to": ETH_ATTACKER_SECONDARY.lower(),
        "value": 0,
        "timestamp": base_time + 4800,  # 80 min after deposit 2
        "block_number": 14400250,
        "token_transfers": [
            {"from": "0x0000000000000000000000000000000000000000",
             "to": ETH_ATTACKER_SECONDARY.lower(),
             "token": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
             "token_name": "WBTC",
             "value": mint_amount_2},
        ],
    })
    bridge_mints.append({
        "chain": "ethereum",
        "address": ETH_ATTACKER_SECONDARY.lower(),
        "bridge_contract": ETH_BRIDGE_CONTRACT.lower(),
        "amount_satoshi": mint_amount_2,
        "timestamp": base_time + 4800,
        "txid": hashlib.sha256(b"eth_bridge_mint_2").hexdigest(),
    })

    # --- ETH TX 3: Attacker transfers WBTC between own wallets ---
    eth_txs.append({
        "txid": hashlib.sha256(b"eth_wbtc_transfer").hexdigest(),
        "hash": hashlib.sha256(b"eth_wbtc_transfer").hexdigest(),
        "chain": "ethereum",
        "from": ETH_ATTACKER_PRIMARY.lower(),
        "to": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599".lower(),  # WBTC contract
        "value": 0,
        "timestamp": base_time + 7200,
        "block_number": 14400500,
        "token_transfers": [
            {"from": ETH_ATTACKER_PRIMARY.lower(),
             "to": ETH_ATTACKER_SECONDARY.lower(),
             "token": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
             "token_name": "WBTC",
             "value": mint_amount_1 // 2},
        ],
    })

    # --- Atomic swap: BTC address <-> ETH address with HTLC ---
    htlc_hash = hashlib.sha256(b"shared_preimage_secret").hexdigest()
    btc_txs.append({
        "txid": hashlib.sha256(b"btc_htlc_lock").hexdigest(),
        "chain": "bitcoin",
        "inputs": [
            {"address": BTC_ATTACKER_PRIMARY, "value": 50000000},  # 0.5 BTC
        ],
        "outputs": [
            {"address": "3HTLCscriptaddrXXXXXXXXXXXXXXXXXX"[:34], "value": 49950000,
             "script_type": "p2sh"},
        ],
        "fee": 50000,
        "block_height": 727100,
        "block_time": base_time + 86400,
        "is_coinbase": False,
        "metadata": {"htlc_hash": htlc_hash},
    })

    eth_txs.append({
        "txid": hashlib.sha256(b"eth_htlc_claim").hexdigest(),
        "hash": hashlib.sha256(b"eth_htlc_claim").hexdigest(),
        "chain": "ethereum",
        "from": ETH_ATTACKER_PRIMARY.lower(),
        "to": "0xHTLCcontractXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"[:42].lower(),
        "value": 0,
        "timestamp": base_time + 86400 + 1200,
        "block_number": 14410000,
        "token_transfers": [],
        "metadata": {"htlc_hash": htlc_hash},
    })

    return btc_txs, eth_txs, bridge_deposits, bridge_mints


# ---------------------------------------------------------------------------
# Main investigation
# ---------------------------------------------------------------------------
def main():
    """Run cross-chain bridge fund tracing investigation."""
    print("=" * 72)
    print("  ChainCluster Investigation: Cross-Chain Bridge Fund Tracing")
    print("=" * 72)
    print()
    print(f"  BTC attacker primary:  {BTC_ATTACKER_PRIMARY}")
    print(f"  ETH attacker primary:  {ETH_ATTACKER_PRIMARY}")
    print(f"  Bridge custody (BTC):  {BTC_BRIDGE_CUSTODY}")
    print(f"  Bridge contract (ETH): {ETH_BRIDGE_CONTRACT}")
    print()

    # ---- Configuration ----
    config = load_config()
    config.use_sample_data = True
    config.cluster.confidence_threshold = 0.4

    # ---- Heuristics ----
    bridge_h = BridgeCorrelationHeuristic(
        fee_bps=BRIDGE_FEE_BPS,
        time_window=BRIDGE_TIME_WINDOW_SECS,
    )
    swap_h = AtomicSwapHeuristic()

    # ---- Load sample data ----
    btc_txs, eth_txs, bridge_deposits, bridge_mints = _generate_sample_bridge_data()
    print(f"  BTC transactions: {len(btc_txs)}")
    print(f"  ETH transactions: {len(eth_txs)}")
    print(f"  Bridge deposits:  {len(bridge_deposits)}")
    print(f"  Bridge mints:     {len(bridge_mints)}")
    print()

    # ---- Phase 1: Trace BTC side ----
    print("[Phase 1] Bitcoin-side analysis...")

    # Apply Bitcoin CIO heuristic (import from existing module)
    from chaincluster.heuristics.bitcoin.common_input import CommonInputHeuristic
    from chaincluster.heuristics.bitcoin.change_detection import ChangeDetectionHeuristic
    from chaincluster.heuristics.bitcoin.peel_chain import PeelChainHeuristic

    cio = CommonInputHeuristic()
    change_h = ChangeDetectionHeuristic()
    peel_h = PeelChainHeuristic()

    btc_proposals = []
    for tx in btc_txs:
        for h in [cio, change_h, peel_h]:
            btc_proposals.extend(h.analyze_transaction(tx))

    btc_addrs = set()
    for tx in btc_txs:
        for inp in tx.get("inputs", []):
            if inp.get("address"):
                btc_addrs.add(inp["address"])
        for out in tx.get("outputs", []):
            if out.get("address"):
                btc_addrs.add(out["address"])

    print(f"    BTC addresses found:    {len(btc_addrs)}")
    print(f"    BTC merge proposals:    {len(btc_proposals)}")
    for p in btc_proposals[:3]:
        print(f"      [{p.heuristic}] {p.address_a[:20]}... <-> {p.address_b[:20]}...")
    if len(btc_proposals) > 3:
        print(f"      ... and {len(btc_proposals) - 3} more")
    print()

    # ---- Phase 2: Trace ETH side ----
    print("[Phase 2] Ethereum-side analysis...")

    eth_addrs = set()
    for tx in eth_txs:
        from_addr = (tx.get("from") or "").lower()
        to_addr = (tx.get("to") or "").lower()
        if from_addr:
            eth_addrs.add(from_addr)
        if to_addr:
            eth_addrs.add(to_addr)
        for tt in tx.get("token_transfers", []):
            if tt.get("from"):
                eth_addrs.add(tt["from"].lower())
            if tt.get("to"):
                eth_addrs.add(tt["to"].lower())

    print(f"    ETH addresses found:  {len(eth_addrs)}")

    # Token flow summary
    total_wbtc_minted = sum(m["amount_satoshi"] for m in bridge_mints)
    print(f"    Total WBTC minted:    {total_wbtc_minted / 10**8:.4f} WBTC")
    for mint in bridge_mints:
        print(f"      -> {mint['address'][:20]}... "
              f"({mint['amount_satoshi'] / 10**8:.4f} WBTC)")
    print()

    # ---- Phase 3: Correlate bridge transfers ----
    print("[Phase 3] Bridge correlation (BTC deposits <-> ETH mints)...")
    matches = bridge_h.correlate_events(bridge_deposits, bridge_mints)

    cross_chain_proposals = []
    print(f"    Correlated pairs found: {len(matches)}")
    for dep, mint, confidence in matches:
        btc_addr = dep["address"]
        eth_addr = mint["address"]
        dep_btc = dep["amount_satoshi"] / 10**8
        mint_btc = mint["amount_satoshi"] / 10**8
        time_diff = abs(mint["timestamp"] - dep["timestamp"])

        print(f"\n    BRIDGE CORRELATION (confidence: {confidence:.2f}):")
        print(f"      BTC deposit: {btc_addr} -> {dep['bridge_address'][:20]}...")
        print(f"        Amount: {dep_btc:.4f} BTC at {time.strftime('%H:%M:%S', time.gmtime(dep['timestamp']))}")
        print(f"      ETH mint:   {eth_addr[:20]}... <- bridge contract")
        print(f"        Amount: {mint_btc:.4f} WBTC at {time.strftime('%H:%M:%S', time.gmtime(mint['timestamp']))}")
        print(f"        Time delta: {time_diff} seconds ({time_diff / 60:.0f} minutes)")
        print(f"        Fee deducted: {dep_btc - mint_btc:.6f} BTC ({BRIDGE_FEE_BPS / 100:.2f}%)")

        # Create cross-chain merge proposal
        cross_chain_proposals.append(MergeProposal(
            address_a=btc_addr,
            address_b=eth_addr,
            confidence=confidence,
            heuristic="bridge_correlation",
            tx_id=f"{dep['txid'][:16]}:{mint['txid'][:16]}",
            chain="cross-chain",
            reasoning=(
                f"Bridge deposit {dep_btc:.4f} BTC matches mint "
                f"{mint_btc:.4f} WBTC within {time_diff}s window"
            ),
            metadata={
                "btc_txid": dep["txid"],
                "eth_txid": mint["txid"],
                "btc_amount": dep["amount_satoshi"],
                "eth_amount": mint["amount_satoshi"],
                "time_delta": time_diff,
            },
        ))
    print()

    # ---- Phase 3b: Atomic swap detection ----
    print("    Atomic swap detection...")
    swap_proposals = []
    for btc_tx in btc_txs:
        for eth_tx in eth_txs:
            proposal = swap_h.detect_htlc_pattern(btc_tx, eth_tx)
            if proposal:
                swap_proposals.append(proposal)
                print(f"      HTLC match found!")
                print(f"        BTC: {proposal.address_a[:20]}...")
                print(f"        ETH: {proposal.address_b[:20]}...")
                print(f"        Confidence: {proposal.confidence:.2f}")

    if not swap_proposals:
        print("      No atomic swap HTLC patterns matched")
    print()

    # ---- Phase 4: Unified multi-chain clustering ----
    print("[Phase 4] Building unified multi-chain cluster...")
    uf = UnionFind()
    evidence_log = []
    merge_count = 0

    all_proposals = btc_proposals + cross_chain_proposals + swap_proposals

    for proposal in all_proposals:
        if proposal.confidence < config.cluster.confidence_threshold:
            continue
        merged = uf.union(proposal.address_a, proposal.address_b)
        if merged:
            merge_count += 1
        evidence_log.append(proposal.to_evidence())

    # Ensure all known addresses are present
    for addr in [BTC_ATTACKER_PRIMARY, BTC_ATTACKER_CHANGE,
                 ETH_ATTACKER_PRIMARY, ETH_ATTACKER_SECONDARY]:
        uf.find(addr)

    clusters = uf.clusters()
    print(f"    Total merge proposals:     {len(all_proposals)}")
    print(f"    Merges accepted:           {merge_count}")
    print(f"    Distinct clusters:         {len(clusters)}")

    # Find the attacker's unified cluster
    attacker_rep = uf.find(BTC_ATTACKER_PRIMARY)
    attacker_cluster = clusters.get(attacker_rep, set())
    print(f"    Attacker unified cluster:  {len(attacker_cluster)} addresses")

    btc_in_cluster = [a for a in attacker_cluster if not a.startswith("0x")]
    eth_in_cluster = [a for a in attacker_cluster if a.startswith("0x")]

    print(f"      BTC addresses: {len(btc_in_cluster)}")
    for addr in sorted(btc_in_cluster):
        label = ""
        if addr == BTC_ATTACKER_PRIMARY:
            label = " (BTC primary)"
        elif addr == BTC_ATTACKER_CHANGE:
            label = " (BTC change)"
        print(f"        {addr}{label}")

    print(f"      ETH addresses: {len(eth_in_cluster)}")
    for addr in sorted(eth_in_cluster):
        label = ""
        if addr == ETH_ATTACKER_PRIMARY.lower():
            label = " (ETH primary)"
        elif addr == ETH_ATTACKER_SECONDARY.lower():
            label = " (ETH secondary)"
        print(f"        {addr[:24]}...{label}")
    print()

    # ---- Summary ----
    total_btc_bridged = sum(d["amount_satoshi"] for d in bridge_deposits) / 10**8

    print("=" * 72)
    print("  INVESTIGATION SUMMARY")
    print("=" * 72)
    print(f"    Chains analyzed:            Bitcoin, Ethereum")
    print(f"    BTC transactions:           {len(btc_txs)}")
    print(f"    ETH transactions:           {len(eth_txs)}")
    print(f"    Bridge deposits:            {len(bridge_deposits)}")
    print(f"    Bridge mints:               {len(bridge_mints)}")
    print(f"    Bridge correlations:        {len(matches)}")
    print(f"    Atomic swaps detected:      {len(swap_proposals)}")
    print(f"    Total BTC bridged:          {total_btc_bridged:.4f} BTC")
    print(f"    Cross-chain merge proposals: {len(cross_chain_proposals)}")
    print(f"    Total merges accepted:      {merge_count}")
    print(f"    Unified clusters:           {len(clusters)}")
    print(f"    Attacker cluster size:      {len(attacker_cluster)} addresses across chains")
    print(f"    Heuristics applied:         CIO, Change Detection, Peel Chain,")
    print(f"                                Bridge Correlation, Atomic Swap Detection")
    print(f"    All evidence is traceable and auditable via the evidence chain.")
    print()

    return clusters, evidence_log


if __name__ == "__main__":
    main()
