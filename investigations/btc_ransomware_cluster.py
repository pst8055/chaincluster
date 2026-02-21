#!/usr/bin/env python3
"""Trace and cluster known ransomware Bitcoin payments.

Demonstrates: Common Input Ownership, Change Detection, Peel Chain following,
and CoinJoin detection on real ransomware payment patterns.

Uses sample data from the WannaCry ransomware Bitcoin addresses (publicly known).
"""

import sys
import os
import json
import hashlib
from pathlib import Path
from collections import defaultdict

# ---------------------------------------------------------------------------
# Path setup -- allow running from the investigations/ directory directly
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chaincluster.config import load_config, ChainClusterConfig
from chaincluster.core.evidence import MergeEvidence
from chaincluster.heuristics.base import MergeProposal
from chaincluster.heuristics.bitcoin.common_input import CommonInputHeuristic
from chaincluster.heuristics.bitcoin.change_detection import ChangeDetectionHeuristic
from chaincluster.heuristics.bitcoin.coinjoin_detect import CoinJoinDetector
from chaincluster.heuristics.bitcoin.peel_chain import PeelChainHeuristic

# ---------------------------------------------------------------------------
# Known WannaCry ransomware addresses (publicly documented)
# ---------------------------------------------------------------------------
WANNACRY_ADDRESSES = [
    "12t9YDPgwueZ9NyMgw519p7AA8isjr6SMw",
    "115p7UMMngoj1pMvkpHijcRdfJNXj6LrLn",
    "13AM4VW2dhxYgXeQepoHkHSQuy6NgaEb94",
]


# ---------------------------------------------------------------------------
# Lightweight Union-Find cluster engine (self-contained for this demo)
# ---------------------------------------------------------------------------
class UnionFind:
    """Weighted Union-Find with path compression for address clustering."""

    def __init__(self):
        self._parent = {}
        self._rank = {}

    def find(self, x: str) -> str:
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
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
# Sample transaction builder -- realistic ransomware payment patterns
# ---------------------------------------------------------------------------
def _generate_sample_transactions():
    """Build synthetic transactions that mimic WannaCry-era payment flows.

    The patterns replicate real behaviours observed in ransomware wallets:
    - Victim payments arrive from unique addresses (one input, one output)
    - Consolidation transactions sweep multiple UTXOs together (CIO trigger)
    - Peel chains strip small amounts to exchange deposit addresses
    - One transaction mimics a CoinJoin (should be filtered out)
    """
    txs = []

    # --- Victim payments to wallet 1 (12t9...) ---
    victim_addrs = [
        "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa",
        "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2",
        "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy",
    ]
    for i, victim in enumerate(victim_addrs):
        txs.append({
            "txid": hashlib.sha256(f"victim_pay_{i}".encode()).hexdigest(),
            "inputs": [{"address": victim, "value": 30000000 + i * 500000}],
            "outputs": [
                {"address": WANNACRY_ADDRESSES[0], "value": 29900000 + i * 500000,
                 "script_type": "p2pkh"},
            ],
            "fee": 100000,
            "size": 226,
            "weight": 904,
            "is_coinbase": False,
            "block_height": 465000 + i,
            "block_time": 1494500000 + i * 600,
        })

    # --- Victim payments to wallet 2 (115p...) ---
    victim_addrs_2 = [
        "1CounterpartyXXXXXXXXXXXXXXXUWLpVr",
        "1dice8EMZmqKvrGE4Qc9bUFf9PX3xaYDp",
    ]
    for i, victim in enumerate(victim_addrs_2):
        txs.append({
            "txid": hashlib.sha256(f"victim_pay2_{i}".encode()).hexdigest(),
            "inputs": [{"address": victim, "value": 45000000 + i * 1000000}],
            "outputs": [
                {"address": WANNACRY_ADDRESSES[1], "value": 44800000 + i * 1000000,
                 "script_type": "p2pkh"},
            ],
            "fee": 200000,
            "size": 226,
            "weight": 904,
            "is_coinbase": False,
            "block_height": 465010 + i,
            "block_time": 1494506000 + i * 600,
        })

    # --- Consolidation tx: wallet 1 + wallet 2 inputs co-spent (CIO!) ---
    consol_txid = hashlib.sha256(b"consolidation_wannacry").hexdigest()
    change_addr = "1FfmbHfnpaZjKFvyi1okTjJJusN455paPH"
    external_addr = "1Gk2M9CsHDMX39cczP3bxPtiC8XnKiZLdj"

    txs.append({
        "txid": consol_txid,
        "inputs": [
            {"address": WANNACRY_ADDRESSES[0], "value": 89700000},
            {"address": WANNACRY_ADDRESSES[1], "value": 90600000},
        ],
        "outputs": [
            {"address": change_addr, "value": 175000000,
             "script_type": "p2pkh"},
            {"address": external_addr, "value": 5000000,
             "script_type": "p2sh"},
        ],
        "fee": 300000,
        "size": 374,
        "weight": 1496,
        "is_coinbase": False,
        "block_height": 465100,
        "block_time": 1494560000,
    })

    # --- Peel chain from change address (3 hops) ---
    peel_source = change_addr
    peel_amount = 175000000
    peel_targets = [
        "1NxaBCFQwejSZbQfWcYNwgqML5wWoE3rK4",
        "1HQ3Go3ggs8pFnXuHVHRytPCq5fGG8Hbhx",
        "1CK6KHY6MHgYvmRQ4PAafKYDrg1ejbH1cE",
    ]
    peel_addrs = []
    for hop, target in enumerate(peel_targets):
        peel_payment = 2000000 + hop * 500000
        peel_change = peel_amount - peel_payment - 50000
        next_addr_raw = f"1PeelChainHop{hop + 2}AddrXXXXXXXXXXXXXX"
        next_addr = next_addr_raw[:34]
        if hop == len(peel_targets) - 1:
            next_addr = "1FinalPeelDestXXXXXXXXXXXXXXXXXXX"[:34]
        peel_addrs.append(next_addr)
        txs.append({
            "txid": hashlib.sha256(f"peel_{hop}".encode()).hexdigest(),
            "inputs": [{"address": peel_source, "value": peel_amount}],
            "outputs": [
                {"address": next_addr, "value": peel_change,
                 "script_type": "p2pkh"},
                {"address": target, "value": peel_payment,
                 "script_type": "p2sh"},
            ],
            "fee": 50000,
            "size": 226,
            "weight": 904,
            "is_coinbase": False,
            "block_height": 465200 + hop,
            "block_time": 1494600000 + hop * 3600,
        })
        peel_source = next_addr
        peel_amount = peel_change

    # --- Wallet 3 receives payment (13AM...) ---
    txs.append({
        "txid": hashlib.sha256(b"wallet3_recv").hexdigest(),
        "inputs": [{"address": "1SoMeViCtImAddr3XXXXXXXXXXXXXXXXX"[:34], "value": 20000000}],
        "outputs": [
            {"address": WANNACRY_ADDRESSES[2], "value": 19800000,
             "script_type": "p2pkh"},
        ],
        "fee": 200000,
        "size": 226,
        "weight": 904,
        "is_coinbase": False,
        "block_height": 465050,
        "block_time": 1494530000,
    })

    # --- Late consolidation: wallet 3 co-spent with peel chain remnant ---
    late_consol_txid = hashlib.sha256(b"late_consolidation").hexdigest()
    txs.append({
        "txid": late_consol_txid,
        "inputs": [
            {"address": WANNACRY_ADDRESSES[2], "value": 19800000},
            {"address": peel_addrs[-1] if peel_addrs else change_addr, "value": 168450000},
        ],
        "outputs": [
            {"address": "1ExchangeDepositXXXXXXXXXXXXXXXXX"[:34], "value": 185000000,
             "script_type": "p2sh"},
            {"address": "1LeftoverChangeXXXXXXXXXXXXXXXXXX"[:34], "value": 3050000,
             "script_type": "p2pkh"},
        ],
        "fee": 200000,
        "size": 374,
        "weight": 1496,
        "is_coinbase": False,
        "block_height": 465400,
        "block_time": 1494800000,
    })

    # --- CoinJoin-like transaction (should be filtered) ---
    cj_addrs = [f"1CjAddr{i}XXXXXXXXXXXXXXXXXXXXXXX"[:34] for i in range(5)]
    txs.append({
        "txid": hashlib.sha256(b"fake_coinjoin").hexdigest(),
        "inputs": [{"address": a, "value": 5000000} for a in cj_addrs],
        "outputs": [{"address": f"1CjOut{i}XXXXXXXXXXXXXXXXXXXXXXXX"[:34],
                     "value": 5000000, "script_type": "p2pkh"}
                    for i in range(5)],
        "fee": 0,
        "size": 1200,
        "weight": 4800,
        "is_coinbase": False,
        "block_height": 465300,
        "block_time": 1494700000,
    })

    return txs


# ---------------------------------------------------------------------------
# Adapter: Convert normalized tx format to raw Esplora format for heuristics
# ---------------------------------------------------------------------------
def _to_esplora_format(tx):
    """Convert ChainCluster normalized tx dict to raw Esplora format.

    The Bitcoin heuristics (CIO, Change Detection) expect the raw Esplora
    transaction schema with vin[].prevout.scriptpubkey_address and
    vout[].scriptpubkey_address fields.  Our sample data uses the
    normalized format with inputs[].address and outputs[].address.
    This function creates the expected aliases.
    """
    result = dict(tx)

    # Build vin from inputs
    vin = []
    for inp in tx.get('inputs', []):
        vin_entry = {
            'is_coinbase': tx.get('is_coinbase', False) and not inp.get('address'),
            'prevout': {
                'scriptpubkey_address': inp.get('address'),
                'value': inp.get('value', 0),
                'scriptpubkey_type': inp.get('script_type', 'p2pkh'),
            },
        }
        if inp.get('address'):
            vin_entry['address'] = inp['address']
        vin.append(vin_entry)
    result['vin'] = vin

    # Build vout from outputs
    vout = []
    for out in tx.get('outputs', []):
        vout.append({
            'scriptpubkey_address': out.get('address'),
            'scriptpubkey_type': out.get('script_type', 'p2pkh'),
            'value': out.get('value', 0),
        })
    result['vout'] = vout

    return result


# ---------------------------------------------------------------------------
# Main investigation
# ---------------------------------------------------------------------------
def main():
    """Run ransomware payment clustering investigation."""
    print("=" * 72)
    print("  ChainCluster Investigation: Bitcoin Ransomware Payment Clustering")
    print("=" * 72)
    print()

    # ---- Configuration ----
    config = load_config()
    config.use_sample_data = True
    config.cluster.confidence_threshold = 0.5

    # ---- Heuristics ----
    coinjoin = CoinJoinDetector()
    cio = CommonInputHeuristic(coinjoin_detector=lambda tx: coinjoin.is_coinjoin(tx)[0])
    change = ChangeDetectionHeuristic()
    peel = PeelChainHeuristic(adapter=None, max_chain_length=10)

    # ---- Sample data ----
    txs = [_to_esplora_format(tx) for tx in _generate_sample_transactions()]
    print(f"  Loaded {len(txs)} sample transactions (synthetic WannaCry patterns)")
    print()

    # ---- Phase 1: Run all heuristics on every transaction ----
    print("[Phase 1] Applying heuristics to all transactions...")
    all_proposals = []
    heuristic_counts = defaultdict(int)
    coinjoin_flags = []

    for tx in txs:
        # CoinJoin detector annotates the tx dict in-place
        coinjoin.analyze_transaction(tx)
        cj_info = tx.get("_coinjoin", {})
        if cj_info.get("detected"):
            coinjoin_flags.append(tx["txid"][:16])

        # Run remaining heuristics
        for h in [cio, change, peel]:
            proposals = h.analyze_transaction(tx)
            for p in proposals:
                all_proposals.append(p)
                heuristic_counts[p.heuristic] += 1

    print(f"    Total merge proposals: {len(all_proposals)}")
    for h_name, count in sorted(heuristic_counts.items()):
        print(f"      {h_name}: {count}")
    if coinjoin_flags:
        print(f"    CoinJoin transactions filtered: {len(coinjoin_flags)}")
        for txid_short in coinjoin_flags:
            print(f"      tx {txid_short}... (CIO suppressed)")
    print()

    # ---- Phase 2: Build clusters via Union-Find ----
    print("[Phase 2] Building address clusters via Union-Find...")
    uf = UnionFind()
    evidence_log = []
    merge_count = 0

    for proposal in all_proposals:
        if proposal.confidence < config.cluster.confidence_threshold:
            continue
        merged = uf.union(proposal.address_a, proposal.address_b)
        if merged:
            merge_count += 1
        evidence_log.append(proposal.to_evidence())

    # Ensure seed addresses are in the graph even without direct proposals
    for addr in WANNACRY_ADDRESSES:
        uf.find(addr)

    clusters = uf.clusters()
    print(f"    Merges performed: {merge_count}")
    print(f"    Evidence records stored: {len(evidence_log)}")
    print(f"    Distinct clusters: {len(clusters)}")
    print()

    # ---- Phase 3: Analyze which seed addresses co-cluster ----
    print("[Phase 3] Cross-address relationship analysis...")
    seed_clusters = {}
    for addr in WANNACRY_ADDRESSES:
        rep = uf.find(addr)
        seed_clusters.setdefault(rep, []).append(addr)

    for rep, addrs in seed_clusters.items():
        cluster_all = clusters.get(rep, set())
        print(f"    Cluster [{rep[:20]}...] ({len(cluster_all)} addresses):")
        for a in addrs:
            print(f"      * {a}  (seed)")
        non_seed = sorted(cluster_all - set(addrs))
        for a in non_seed[:10]:
            print(f"        {a}")
        remaining = len(non_seed) - min(10, len(non_seed))
        if remaining > 0:
            print(f"        ... and {remaining} more")

    linked_seeds = [v for v in seed_clusters.values() if len(v) > 1]
    if linked_seeds:
        for group in linked_seeds:
            print(f"\n    FINDING: {len(group)} seed addresses cluster together!")
            for a in group:
                print(f"      -> {a}")
            print("    This strongly suggests common ownership/control.")
    else:
        print("\n    No direct CIO link between seed addresses (separate wallets)")
    print()

    # ---- Phase 4: Peel chain analysis ----
    print("[Phase 4] Peel chain detection...")
    peel_chain_addrs = set()
    peel_proposal_count = 0
    for tx in txs:
        proposals = peel.analyze_transaction(tx)
        for p in proposals:
            peel_chain_addrs.add(p.address_a)
            peel_chain_addrs.add(p.address_b)
            peel_proposal_count += 1

    if peel_chain_addrs:
        print(f"    Peel chain merge proposals: {peel_proposal_count}")
        print(f"    Peel chain addresses identified: {len(peel_chain_addrs)}")
        for addr in sorted(peel_chain_addrs):
            print(f"      {addr}")
    else:
        print("    No peel chains detected")
    print()

    # ---- Phase 5: Evidence chain audit trail ----
    print("[Phase 5] Evidence chain audit trail (sample)...")
    shown = 0
    for ev in evidence_log[:8]:
        print(f"    [{ev.heuristic_name}] confidence={ev.confidence:.2f}")
        print(f"      {ev.address_a[:28]}... <-> {ev.address_b[:28]}...")
        print(f"      tx: {ev.tx_id[:20]}...")
        print(f"      reason: {ev.reasoning[:76]}")
        shown += 1
    if len(evidence_log) > shown:
        print(f"    ... and {len(evidence_log) - shown} more evidence records")
    print()

    # ---- Summary ----
    total_addrs = set()
    for c in clusters.values():
        total_addrs.update(c)

    print("=" * 72)
    print("  INVESTIGATION SUMMARY")
    print("=" * 72)
    print(f"    Seed addresses:             {len(WANNACRY_ADDRESSES)}")
    print(f"    Total addresses discovered: {len(total_addrs)}")
    print(f"    Clusters formed:            {len(clusters)}")
    print(f"    Merge proposals:            {len(all_proposals)}")
    print(f"    Merges accepted:            {merge_count}")
    print(f"    CoinJoin txs filtered:      {len(coinjoin_flags)}")
    print(f"    Heuristics applied:         CIO, Change Detection, Peel Chain, CoinJoin Filter")
    print(f"    All evidence is traceable and auditable via the evidence chain.")
    print()

    return clusters, evidence_log


if __name__ == "__main__":
    main()
