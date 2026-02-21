# ChainCluster

**Multi-chain cryptocurrency wallet clustering toolkit for blockchain forensics**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> Implements the same clustering heuristics used by Chainalysis, Elliptic, and TRM Labs — from first principles, with working code against real mainnet data.

---

## Table of Contents

- [What is Wallet Clustering?](#what-is-wallet-clustering)
- [Features](#features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Heuristics Deep Dive](#heuristics-deep-dive)
- [Investigation Examples](#investigation-examples)
- [Project Structure](#project-structure)
- [How It Compares](#how-it-compares-to-commercial-tools)
- [Technical Decisions](#technical-decisions)
- [References](#references)

---

## What is Wallet Clustering?

Blockchains are **pseudonymous**, not anonymous. Every transaction is permanently recorded on a public ledger, but addresses are not directly tied to real-world identities. **Wallet clustering** is the discipline of grouping addresses that are controlled by the same entity — an individual, an exchange, a ransomware operator, or a DeFi protocol.

This is the foundation of cryptocurrency compliance (AML/KYC), law enforcement investigations, and blockchain intelligence. Companies like Chainalysis, Elliptic, and TRM Labs have built billion-dollar businesses on these techniques. ChainCluster implements the same fundamental heuristics from first principles.

---

## Features

### Multi-Chain Clustering Engine
- **Bitcoin**: Common Input Ownership, Change Detection (5 sub-heuristics), Peel Chain tracking
- **Ethereum**: Contract interaction clustering, ERC-20/721 transfer analysis, ENS name correlation, DEX pattern detection, behavioral fingerprinting (gas/nonce/timing)
- **Cross-Chain**: Bridge transfer correlation (Wormhole, Polygon, Optimism, Base), atomic swap (HTLC) detection

### Privacy-Aware Analysis
- **CoinJoin Detection**: Wasabi Wallet (equal-denomination outputs), Samourai Whirlpool (5-in/5-out fixed pools), JoinMarket (maker/taker patterns)
- CoinJoin detection **suppresses Common Input Ownership** to prevent catastrophic false positives
- Tornado Cash interaction detection with known pool contract addresses
- Monero ring signature analysis framework (timing heuristics, ring member age distribution)
- Per-address privacy score (0-100) with deanonymization risk assessment

### Forensic Evidence Chains
- Every clustering decision records: heuristic used, confidence score, transaction reference, human-readable reasoning
- Evidence chains are auditable, queryable, and exportable for legal proceedings
- Confidence-scored merge proposals (0.0-1.0) with configurable acceptance thresholds

### Interactive Visualizations
- Cluster network graphs (interactive Plotly with hover details)
- Sankey fund flow diagrams showing value movement between addresses
- Temporal activity timelines (transaction frequency, volume over time)
- Export: HTML (interactive), PNG, SVG, GraphML (Gephi/yEd compatible), CSV

### CLI Interface
- `cluster` — Cluster addresses from a seed
- `trace` — Follow fund flows from an address
- `detect` — Identify privacy techniques in a transaction
- `visualize` — Generate interactive graphs and diagrams
- `export` — Convert results to JSON/CSV/GraphML

---

## Architecture

```
Seed Addresses --> Chain Adapters (API) --> Heuristics --> MergeProposals --> Union-Find --> Graph --> Visualization
                        |                      |                                |
                   Blockstream            CoinJoin filter               Evidence Chain
                   Etherscan              CIO, Change, Peel             (every merge
                   Mempool.space          Contract, Token               is traceable)
                   Sample Data            Bridge, Behavioral
```

- **Union-Find** with path compression provides O(alpha(n)) cluster lookups — effectively constant time
- **Plugin heuristics** return scored `MergeProposal` objects; the engine applies those above threshold
- **Dual data mode**: live API for real investigations, pre-fetched sample data for offline demos

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical design.

---

## Quick Start

### Installation

```bash
git clone https://github.com/pst8055/chaincluster.git
cd chaincluster
pip install -e .
```

### Demo with Sample Data (no API keys needed)

```bash
# Cluster known ransomware addresses
chaincluster cluster btc 12t9YDPgwueZ9NyMgw519p7AA8isjr6SMw --sample-data

# Trace DeFi exploit fund flows
chaincluster trace eth 0x098B716B8Aaf21512996dC57EB0615e2383E2f96 --sample-data

# Detect CoinJoin in a transaction
chaincluster detect btc <txid> --sample-data

# Generate interactive visualization
chaincluster visualize btc 12t9YDPgwueZ9NyMgw519p7AA8isjr6SMw --sample-data -f html
```

### Live Analysis

```bash
# Bitcoin (no API key required)
chaincluster cluster btc 12t9YDPgwueZ9NyMgw519p7AA8isjr6SMw --depth 2

# Ethereum (free Etherscan API key)
export ETHERSCAN_API_KEY=your_free_key
chaincluster cluster eth 0x28c6c06298d514db089934071355e5743bf21d60 --depth 2
```

### Python API

```python
from chaincluster.core.cluster_engine import ClusterEngine
from chaincluster.adapters.bitcoin import BitcoinAdapter
from chaincluster.heuristics.bitcoin.common_input import CommonInputHeuristic
from chaincluster.heuristics.bitcoin.change_detection import ChangeDetectionHeuristic
from chaincluster.heuristics.bitcoin.coinjoin_detect import CoinJoinDetector

# Initialize engine
engine = ClusterEngine()
engine.register_adapter(BitcoinAdapter())

# Register heuristics — CoinJoin detector suppresses CIO for mixing transactions
coinjoin = CoinJoinDetector()
engine.register_heuristic(coinjoin)
engine.register_heuristic(CommonInputHeuristic(coinjoin_detector=coinjoin))
engine.register_heuristic(ChangeDetectionHeuristic())

# Cluster from a seed address
result = engine.cluster_address("12t9YDPgwueZ9NyMgw519p7AA8isjr6SMw", "bitcoin", depth=2)

print(f"Cluster size: {len(result['addresses'])}")
print(f"Evidence records: {result['evidence_count']}")

# Examine evidence chain
cluster = engine.get_cluster("12t9YDPgwueZ9NyMgw519p7AA8isjr6SMw")
for evidence in cluster['evidence']:
    print(f"  [{evidence.heuristic_name}] {evidence.address_a[:12]}... <-> {evidence.address_b[:12]}...")
    print(f"    Confidence: {evidence.confidence:.2f} | Reasoning: {evidence.reasoning}")
```

---

## Heuristics Deep Dive

### Bitcoin: Common Input Ownership (CIO)

If Address A and Address B are both **inputs** to the same transaction, they must have been signed by the same private key holder. Under normal circumstances, this means the same entity controls both addresses.

> *"When multiple inputs are consumed in a single transaction, all corresponding private keys must have been available to the transaction signer."* — Meiklejohn et al., 2013

**Confidence: 0.95** — Suppressed for CoinJoin transactions to prevent false positives.

### Bitcoin: Change Detection

Bitcoin transactions often have two outputs: the payment and the **change** returned to the sender. Identifying which output is change links the change address to the sender. Five sub-signals are combined:

| Signal | Description | Weight |
|--------|-------------|--------|
| Round number | Payment amounts tend to be round; change is the remainder | 0.3 |
| Address reuse | Output to an input address is definitely change | 0.9 |
| Script type match | Change typically matches input script type | 0.4 |
| Smallest output | Smaller output in a 2-output tx is often change | 0.2 |
| First-time address | New addresses are more likely wallet-generated change | 0.3 |

### Bitcoin: CoinJoin Detection

CoinJoin transactions deliberately break the Common Input Ownership assumption. Detecting them is **critical** — applying CIO to a CoinJoin would merge unrelated users into one cluster.

| Type | Pattern | Detection Confidence |
|------|---------|---------------------|
| Wasabi | 50-150 inputs, many equal-denomination outputs (~0.1 BTC) | 0.5-0.9 |
| Whirlpool | Exactly 5 in / 5 out, all outputs identical, fixed pool sizes | 0.95 |
| JoinMarket | 3-9 participants, some equal outputs (makers) + different (taker) | 0.4-0.7 |

### Ethereum: Behavioral Fingerprinting

Ethereum addresses leak behavioral metadata: gas price preferences, transaction timing patterns, commonly called contract methods, and nonce gaps. Two addresses with highly similar behavioral profiles may belong to the same entity.

### Cross-Chain: Bridge Correlation

When funds move through bridge protocols (Wormhole, Polygon Bridge, Optimism Bridge), ChainCluster matches deposits on the source chain with withdrawals on the destination chain using:
- **Amount proximity**: Within 1% tolerance (accounting for bridge fees)
- **Timing proximity**: Deposit must precede withdrawal within a configurable window
- **Known bridge contracts**: Interactions with identified bridge addresses

---

## Investigation Examples

### Ransomware Payment Tracing

```bash
python investigations/btc_ransomware_cluster.py
```

Traces known WannaCry ransomware Bitcoin addresses, demonstrates CIO clustering of payment wallets, follows peel chains through cash-out attempts, and generates cluster visualizations.

### DeFi Exploit Fund Flow

```bash
python investigations/eth_defi_exploit_trace.py
```

Traces fund movement from known exploit addresses through token swaps, DEX interactions, and bridge transfers. Demonstrates Ethereum heuristics working together.

### Cross-Chain Bridge Tracing

```bash
python investigations/cross_chain_bridge_trace.py
```

Follows funds across Bitcoin and Ethereum through bridge protocols, demonstrating unified multi-chain clustering.

---

## Project Structure

```
chaincluster/
├── chaincluster/                      # Core pip-installable library
│   ├── core/
│   │   ├── union_find.py             # Union-Find with path compression + evidence tracking
│   │   ├── cluster_engine.py         # Orchestrator: adapters + heuristics + union-find
│   │   ├── graph.py                  # NetworkX graph builder + centrality analysis
│   │   ├── evidence.py               # Forensic evidence chain per merge
│   │   └── storage.py               # SQLite + JSON persistence
│   ├── adapters/
│   │   ├── base.py                   # Abstract adapter interface
│   │   ├── bitcoin.py                # Blockstream Esplora + Mempool.space
│   │   ├── ethereum.py               # Etherscan + ENS
│   │   └── rate_limiter.py          # Token bucket + exponential backoff
│   ├── heuristics/
│   │   ├── bitcoin/                  # CIO, change detection, CoinJoin, peel chain, exchange
│   │   ├── ethereum/                 # Contract, token, ENS, DEX, behavioral
│   │   └── crosschain/              # Bridge correlation, atomic swap
│   ├── privacy/                      # Monero analysis, privacy detection
│   ├── visualization/                # Plotly graphs, Sankey flows, timelines, export
│   └── cli.py                        # Click CLI entry point
├── investigations/                    # Real-world forensic demo scripts
├── sample_data/                       # Pre-fetched data for offline demos
├── tests/                             # pytest test suite
└── docs/                              # Architecture, heuristics reference, privacy coins
```

---

## How It Compares to Commercial Tools

| Feature | ChainCluster | Chainalysis | Elliptic | TRM Labs |
|---------|-------------|-------------|----------|----------|
| Open Source | Yes | No | No | No |
| Multi-Chain | BTC + ETH | 30+ chains | 30+ chains | 30+ chains |
| CoinJoin Detection | Yes | Yes | Yes | Yes |
| Evidence Chains | Yes (auditable) | Proprietary | Proprietary | Proprietary |
| Visualization | Plotly interactive | Reactor | Navigator | Forensics |
| Entity Attribution DB | Sample only | Millions of entities | Millions | Millions |
| Real-time Monitoring | No | Yes | Yes | Yes |
| Price | Free | $100K+/year | $100K+/year | $100K+/year |

**Important**: Commercial tools have vastly larger entity attribution databases, proprietary heuristics refined over years, and real-time monitoring capabilities. ChainCluster demonstrates the same **fundamental techniques** from first principles — it is an educational and research tool, not a commercial replacement.

---

## Technical Decisions

**Union-Find over graph-only clustering**: Graph traversal for "are A and B in the same cluster?" is O(n). Union-Find with path compression is O(alpha(n)) — effectively constant time. For millions of addresses, this matters.

**CoinJoin suppresses CIO**: The CoinJoin detector runs first and flags transactions. CIO skips flagged transactions entirely. This prevents the single worst failure mode in blockchain clustering: merging unrelated CoinJoin participants.

**Confidence scoring with thresholds**: No heuristic is 100% accurate. Each returns a confidence score (0.0-1.0), and the engine only applies merges above a configurable threshold (default 0.6). Analysts can tune the precision-recall tradeoff.

**Dual data mode**: Sample data JSON files enable demos, tests, and CI/CD without API keys or network access. Live mode hits real blockchain APIs for actual investigations. Both use the same adapter interface.

**Evidence-first design**: Every merge records the heuristic, confidence, transaction, and reasoning. This isn't just good engineering — it's a requirement for forensic admissibility. An investigator must explain *why* two addresses are linked.

---

## Data Sources

| API | Chain | Auth | Rate Limit |
|-----|-------|------|------------|
| Blockstream Esplora | Bitcoin | None | ~10 req/sec |
| Mempool.space | Bitcoin | None | 10 req/min |
| Etherscan | Ethereum | Free API key | 5 req/sec |

All public, all free. No proprietary data sources required.

---

## References

Academic papers cited throughout the codebase and documentation:

1. Meiklejohn, S., Pomarole, M., Jordan, G., Levchenko, K., McCoy, D., Voelker, G. M., & Savage, S. (2013). *A Fistful of Bitcoins: Characterizing Payments Among Men with No Names.* IMC '13.
2. Ron, D. & Shamir, A. (2013). *Quantitative Analysis of the Full Bitcoin Transaction Graph.* Financial Cryptography.
3. Harrigan, M. & Fretter, C. (2016). *The Unreasonable Effectiveness of Address Clustering.* IEEE.
4. Ermilov, D., Panov, M., & Yanovich, Y. (2017). *Automatic Bitcoin Address Clustering.* IEEE.
5. Nick, J. (2015). *Data-Driven De-Anonymization in Bitcoin.* Master's thesis, ETH Zurich.
6. Maxwell, G. (2013). *CoinJoin: Bitcoin privacy for the real world.* bitcointalk.org.
7. Victor, F. & Lueders, B. (2019). *Measuring Ethereum-based ERC20 Token Networks.* Financial Cryptography.
8. Moser, M., Soska, K., Heilman, E., Lee, K., Heffan, H., Srivastava, S., Hogan, K., Hennessey, J., Miller, A., Narayanan, A., & Christin, N. (2018). *An Empirical Analysis of Traceability in the Monero Blockchain.* PETS.
9. Kumar, A., Fischer, C., Tople, S., & Saxena, P. (2017). *A Traceability Analysis of Monero's Blockchain.* ESORICS.
10. Chen, T., Zhu, Y., Li, Z., Chen, J., Li, X., Luo, X., Lin, X., & Zhang, X. (2018). *Understanding Ethereum via Graph Analysis.* IEEE INFOCOM.

---

## Disclaimer

This tool is for **educational and authorized research purposes only**. See [DISCLAIMER.md](DISCLAIMER.md) for full terms.

Clustering results are probabilistic heuristics, not definitive proof of address ownership. Always independently verify results before use in any legal or regulatory context.

---

## License

MIT License — see [LICENSE](LICENSE).
