# Architecture

## Overview

ChainCluster is a modular, multi-chain cryptocurrency wallet clustering toolkit. The architecture follows a pipeline pattern where seed addresses flow through chain adapters, heuristic analyzers, and merge proposals into a Union-Find data structure, ultimately producing clustered graphs and visualizations.

```
Seed Addresses --> Chain Adapters (API) --> Heuristics --> MergeProposals --> Union-Find --> Graph --> Visualization
```

## Core Components

### Union-Find Engine (`core/union_find.py`)

The foundation data structure for clustering. Implements weighted Union-Find with:
- **Path compression**: `find()` flattens the tree on every lookup for O(alpha(n)) amortized time
- **Union by rank**: Smaller trees are always attached under larger trees
- **Evidence tracking**: Every `union()` call requires a `MergeEvidence` object — no merge happens without a recorded reason

This makes cluster membership lookups near-constant time, critical when processing millions of addresses.

### Cluster Engine (`core/cluster_engine.py`)

The orchestrator that connects everything:
1. Receives seed addresses from the user
2. Fetches transactions via the appropriate chain adapter
3. Passes each transaction through all registered heuristics
4. Collects `MergeProposal` objects from heuristics
5. Filters proposals below the confidence threshold
6. Applies passing proposals via `union_find.union()`
7. Recursively expands to newly discovered addresses (up to configured depth)

Key configuration:
- `confidence_threshold` (default 0.6): Minimum confidence for a merge to be applied
- `max_depth` (default 3): How many hops to follow from seed addresses
- `max_cluster_size` (default 10,000): Safety limit to prevent runaway expansion

### Evidence Chain (`core/evidence.py`)

Every clustering decision is recorded as a `MergeEvidence` dataclass:
- Which heuristic proposed the merge
- Confidence score (0.0 - 1.0)
- The two addresses being merged
- The transaction ID that triggered the heuristic
- Human-readable reasoning
- Arbitrary metadata

The `EvidenceChain` class maintains an ordered list with indexes by address pair, heuristic name, and chain. This enables audit queries: "Why were these two addresses clustered together?" with a full chain of evidence.

### Graph Builder (`core/graph.py`)

Builds NetworkX graphs for analysis:
- **Transaction graph** (directed): Nodes are addresses, edges are value transfers
- **Cluster graph** (undirected): Nodes are cluster representatives, edges represent evidence-backed merges

Supports centrality analysis (degree, betweenness, PageRank), shortest-path finding between addresses, and neighborhood extraction.

### Storage (`core/storage.py`)

SQLite persistence layer with tables for:
- Clusters and their members
- Evidence records
- Cached raw transactions (with TTL-based expiry)
- Address labels (known entity attribution)

Supports full JSON export/import for interoperability.

## Chain Adapters

Abstract interface (`adapters/base.py`) with chain-specific implementations:

| Adapter | API | Auth | Rate Limit |
|---------|-----|------|------------|
| `BitcoinAdapter` | Blockstream Esplora + Mempool.space | None | ~10 req/sec |
| `EthereumAdapter` | Etherscan | Free API key | 5 req/sec |
| `*SampleAdapter` | Local JSON files | None | Unlimited |

All adapters use the `RateLimitedSession` wrapper which implements token bucket rate limiting with exponential backoff on 429 responses.

## Heuristic System

Plugin architecture where each heuristic:
1. Inherits from `BaseHeuristic`
2. Implements `analyze_transaction(tx) -> List[MergeProposal]`
3. Returns proposals with confidence scores and reasoning
4. Is registered with the engine via `engine.register_heuristic()`

### Bitcoin Heuristics
- **Common Input Ownership (CIO)**: Co-spent inputs = same owner (0.95 confidence)
- **Change Detection**: 5 sub-signals identify likely change outputs
- **CoinJoin Detection**: Wasabi/Whirlpool/JoinMarket pattern matching (suppresses CIO)
- **Peel Chain**: Sequential self-payment pattern following
- **Exchange Patterns**: Hot/cold wallet detection via fan-in/fan-out analysis

### Ethereum Heuristics
- **Contract Clustering**: Groups addresses by smart contract interaction patterns
- **Token Graph**: ERC-20/721 transfer chain analysis
- **ENS Correlation**: Name pattern linking (alice.eth + alice-vault.eth)
- **DEX Patterns**: Trading behavior analysis via known router addresses
- **Behavioral**: Gas price and timing fingerprinting

### Cross-Chain
- **Bridge Correlation**: Matches deposits/withdrawals across chains by amount + timing
- **Atomic Swap**: HTLC (Hash Time-Locked Contract) detection

## Data Flow Detail

When a user runs `chaincluster cluster btc 12t9Y...`:

1. CLI parses arguments, loads config, creates `ClusterEngine`
2. `BitcoinAdapter` is registered along with all Bitcoin heuristics
3. `cluster_address("12t9Y...", "bitcoin", depth=2)` is called
4. Adapter fetches transactions for the seed address from Blockstream API
5. Each transaction passes through CoinJoin detector first
6. If not CoinJoin: CIO proposes merging all input addresses (confidence 0.95)
7. Change detection scores each output and proposes linking change to inputs
8. Peel chain checks for large-output-small-output patterns
9. All proposals above threshold (0.6) are applied to Union-Find
10. Newly discovered addresses are queued for depth-2 expansion
11. Process repeats until depth exhausted or cluster size limit reached
12. Results returned with cluster members, evidence chain, and statistics

## Design Decisions

**Union-Find over graph-only clustering**: Graph traversal for "are A and B in the same cluster?" is O(n). Union-Find with path compression is O(alpha(n)) amortized — effectively constant time. For datasets with millions of addresses, this difference is critical.

**CoinJoin suppresses CIO**: Applying Common Input Ownership to CoinJoin transactions would merge dozens of unrelated users into one cluster — a catastrophic false positive. The CoinJoin detector runs first and flags transactions so CIO can skip them. This demonstrates adversarial awareness.

**Confidence scoring**: No heuristic is 100% accurate. By scoring each proposal and applying a configurable threshold, analysts can tune the false-positive/false-negative tradeoff. Lower thresholds catch more connections but risk incorrect merges.

**Dual data mode**: Sample data JSON files enable demos and testing without API keys or network access. Live API mode provides real investigation capability. Both use the exact same adapter interface.

**Evidence-first design**: Every merge is traceable. This isn't just good engineering — it's a requirement for forensic admissibility. An investigator must be able to explain *why* two addresses are linked.
