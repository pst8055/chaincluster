# Clustering Heuristics Reference

This document provides detailed technical documentation for every heuristic implemented in ChainCluster. Each entry includes the academic basis, algorithmic description, confidence scoring rationale, known limitations, and a concrete example.

---

## Bitcoin Heuristics

### Common Input Ownership (CIO)

**Module**: `heuristics/bitcoin/common_input.py`

**Purpose**: Link all input addresses of a single transaction to the same controlling entity.

**Academic Basis**:
- Meiklejohn, S. et al. (2013). *A Fistful of Bitcoins: Characterizing Payments Among Men with No Names.* IMC '13.
- Ron, D. & Shamir, A. (2013). *Quantitative Analysis of the Full Bitcoin Transaction Graph.* Financial Cryptography.

**Algorithm**:
1. Extract all unique input addresses from a transaction
2. If the transaction is flagged as CoinJoin, skip entirely (critical for accuracy)
3. If there are 2+ unique input addresses, propose merging each pair
4. Skip coinbase transactions (mining rewards have no meaningful inputs)

**Confidence**: Fixed at **0.95**. The 5% discount accounts for rare multi-party transactions (e.g., PayJoin, multi-sig ceremonies) where distinct entities co-sign.

**Limitations**:
- CoinJoin transactions create false positives if not filtered
- PayJoin (P2EP) transactions have two parties contributing inputs
- Multi-signature wallets where signers are distinct entities

**Example**: Transaction with inputs from `1ABC...` and `1DEF...` spending to `1GHI...` implies the same entity controls both `1ABC...` and `1DEF...`.

---

### Change Detection

**Module**: `heuristics/bitcoin/change_detection.py`

**Purpose**: Identify which output of a transaction is the "change" returned to the sender.

**Academic Basis**:
- Nick, J. (2015). *Data-Driven De-Anonymization in Bitcoin.* Master's thesis, ETH Zurich.
- Ermilov, D. et al. (2017). *Automatic Bitcoin Address Clustering.* IEEE.

**Algorithm**: Five sub-heuristics score each output:

| Sub-heuristic | Signal | Score |
|---------------|--------|-------|
| Round number | Payment amounts tend to be round numbers; change is the remainder | 0.3 |
| Address reuse | Output to an address that appeared in inputs is definitely change | 0.9 |
| Script type match | Change output typically matches the input script type (e.g., P2WPKH) | 0.4 |
| Smallest output | In 2-output transactions, the smaller output is often change | 0.2 |
| First-time address | New addresses are more likely to be change (wallet-generated) | 0.3 |

Scores are summed per output. The highest-scoring output above 0.5 is proposed as change and linked to the input addresses.

**Confidence**: `min(combined_score / max_possible, 0.9)` — capped at 0.9 because change detection is inherently uncertain.

**Limitations**:
- Fails when payment amount is not round
- Wallets that randomize output ordering defeat the smallest-output heuristic
- Privacy-focused wallets avoid script type reuse

---

### CoinJoin Detection

**Module**: `heuristics/bitcoin/coinjoin_detect.py`

**Purpose**: Identify CoinJoin transactions to prevent false merges from CIO.

**Academic Basis**:
- Maxwell, G. (2013). *CoinJoin: Bitcoin privacy for the real world.* bitcointalk.org
- Wasabi Wallet documentation (WabiSabi protocol)
- Samourai Whirlpool protocol specification

**Patterns Detected**:

| Type | Inputs | Outputs | Key Signal |
|------|--------|---------|------------|
| Wasabi | 50-150 | 50-150 | Many equal-denomination outputs (~0.1 BTC) |
| Whirlpool | Exactly 5 | Exactly 5 | All outputs identical value; fixed pool sizes (0.001/0.01/0.05/0.5 BTC) |
| JoinMarket | 3-9 | 3-9+ | Some equal outputs (makers) + 1-2 different (taker) |

**Confidence**: Wasabi 0.5-0.9 (based on equal-output ratio), Whirlpool 0.95 (very distinctive pattern), JoinMarket 0.4-0.7.

**Critical Role**: CoinJoin detection is not just a heuristic — it's a **safety mechanism**. Without it, CIO would merge all CoinJoin participants into one cluster, destroying analysis accuracy.

---

### Peel Chain Detection

**Module**: `heuristics/bitcoin/peel_chain.py`

**Purpose**: Follow sequential self-payment patterns where an entity repeatedly peels off small payments while returning the bulk to themselves.

**Academic Basis**:
- Meiklejohn, S. et al. (2013). *A Fistful of Bitcoins.* IMC '13 — first described the "peel chain" pattern.
- Harrigan, M. & Fretter, C. (2016). *The Unreasonable Effectiveness of Address Clustering.* IEEE.

**Algorithm**:
1. For 2-output transactions, check if one output is >80% of total output value
2. The large output is the "peel" (self-payment), the small output is the actual payment
3. Link the peel output address to the input addresses

**Confidence**: Based on size ratio. >95% = 0.8, >90% = 0.7, >80% = 0.5.

**Limitations**:
- Intentional 50/50 splits defeat this heuristic
- Some payments are genuinely large relative to change
- Peel chains can be artificially constructed as decoys

---

### Exchange Pattern Detection

**Module**: `heuristics/bitcoin/exchange_patterns.py`

**Purpose**: Identify exchange hot and cold wallets through transaction pattern analysis.

**Academic Basis**:
- Klusman, R. & Dijkhuizen, T. (2018). *Deanonymisation in Ethereum Using Existing Methods for Bitcoin.* University of Twente.
- Meiklejohn, S. et al. (2013). Hot wallet characteristics described in *A Fistful of Bitcoins.*

**Patterns**:
- **Hot wallet**: High fan-out (>50 outputs per tx), high frequency, many unique counterparties
- **Cold wallet**: Large holdings, rare activity, periodic large transfers from hot wallet
- **Consolidation**: Many inputs consolidated to 1-2 outputs (deposit aggregation)
- **Distribution**: 1-2 inputs distributed to many outputs (withdrawal processing)

---

## Ethereum Heuristics

### Contract Interaction Clustering

**Module**: `heuristics/ethereum/contract_cluster.py`

**Academic Basis**:
- Chen, T. et al. (2018). *Understanding Ethereum via Graph Analysis.* IEEE INFOCOM.

Groups addresses that interact with the same smart contracts using the same methods within short time windows. Confidence 0.3-0.5 (weak signal alone, strong in combination).

### Token Transfer Analysis

**Module**: `heuristics/ethereum/token_graph.py`

**Academic Basis**:
- Victor, F. & Lueders, B. (2019). *Measuring Ethereum-based ERC20 Token Networks.* Financial Cryptography.

Detects pass-through patterns (A->B->C where B is intermediary), token consolidation (many addresses -> one), and distribution patterns. Confidence 0.2-0.6.

### ENS Name Correlation

**Module**: `heuristics/ethereum/ens_correlation.py`

Links addresses that own similar ENS names. For example, `alice.eth` and `alice-vault.eth` likely belong to the same entity. Uses base name extraction and pattern matching. Confidence 0.7 for strong matches.

### DEX Trading Patterns

**Module**: `heuristics/ethereum/dex_patterns.py`

Detects interactions with known DEX routers (Uniswap V2/V3, SushiSwap, 1inch). Groups addresses that trade the same pairs within short time windows. Confidence 0.3-0.5.

### Behavioral Fingerprinting

**Module**: `heuristics/ethereum/behavioral.py`

**Academic Basis**:
- Beres, F. et al. (2021). *Blockchain is Watching You: Profiling and Deanonymizing Ethereum Users.* IEEE.

Creates behavioral profiles from gas price patterns, transaction timing, method ID preferences, and nonce patterns. Compares profiles using weighted similarity. Confidence capped at 0.6 * similarity (behavioral alone is insufficient for high-confidence merges).

---

## Cross-Chain Heuristics

### Bridge Transfer Correlation

**Module**: `heuristics/crosschain/bridge_correlation.py`

**Academic Basis**:
- Kumar, A. et al. (2017). *Tracing Transactions Across Cryptocurrency Ledgers.* USENIX Security.

Matches bridge deposits on one chain with withdrawals on another by:
1. Amount proximity (within 1% tolerance for bridge fees)
2. Timing proximity (deposit must precede withdrawal, within configurable window)
3. Known bridge contract interaction

Confidence 0.6-0.8 based on amount match precision and time proximity.

### Atomic Swap Detection

**Module**: `heuristics/crosschain/atomic_swap.py`

Detects Hash Time-Locked Contract (HTLC) patterns across chains. If the same hash preimage appears in HTLCs on both Bitcoin and Ethereum, the initiator addresses likely belong to the same entity. Confidence 0.85.

---

## Privacy Analysis

### Monero Analysis Limitations

**Module**: `privacy/monero_analysis.py`

Implements theoretical analysis techniques from:
- Moser, M. et al. (2018). *An Empirical Analysis of Traceability in the Monero Blockchain.* PETS.
- Kumar, A. et al. (2017). *Tracing Transactions Across Cryptocurrency Ledgers.*

Key limitation: Monero's ring signatures, stealth addresses, and RingCT make clustering dramatically less reliable than Bitcoin/Ethereum. Academic research shows the newest ring member is the real spend ~80% of the time, but this is far from certain.

### Privacy Technology Detection

**Module**: `privacy/privacy_detection.py`

Detects CoinJoin usage, Tornado Cash interactions, mixer patterns, and computes per-address privacy scores. This information helps analysts understand which addresses have deliberately obfuscated their activity and adjust confidence accordingly.
