# Privacy Coin Analysis

## Overview

Privacy-focused cryptocurrencies and privacy-enhancing technologies on transparent blockchains present fundamental challenges to clustering heuristics. This document examines what is and isn't possible, grounded in published academic research.

**Key principle**: Privacy analysis results are probabilistic estimates, not deterministic facts. The confidence levels achievable for privacy coins are fundamentally lower than for Bitcoin or Ethereum.

---

## Monero (XMR)

### Privacy Mechanisms

**Ring Signatures**: Every Monero transaction includes decoy inputs (ring members) alongside the real spend. The current mandatory ring size is 16, meaning each input could be any of 16 possible sources. An observer cannot determine which ring member is the actual spend.

**Stealth Addresses**: Every transaction generates a one-time destination address. Even if the same recipient is paid twice, the on-chain addresses are different and unlinkable without the recipient's private view key.

**RingCT (Ring Confidential Transactions)**: Transaction amounts are cryptographically hidden. Observers can verify that inputs >= outputs (no inflation) without learning the actual values.

### Known Weaknesses

Academic research has identified several statistical weaknesses:

**Ring Member Age Distribution** (Moser et al., 2018):
- Monero's decoy selection algorithm uses a gamma distribution for ring member ages
- The real spend tends to be the *newest* ring member approximately 80% of the time
- This is because users typically spend recently received outputs
- Analysis: Assign higher probability to newer ring members in each ring

**Zero-Decoy Transactions** (Historical):
- Before mandatory minimum ring size, some transactions used 0 decoys
- These are trivially traceable and can eliminate decoys from other rings (chain reaction)
- Only affects historical transactions (pre-2016)

**Output Merging**:
- When a user merges multiple outputs in a single transaction, the real spends in each ring must all belong to the same wallet
- This constraint can eliminate some decoy possibilities

**Timing Analysis**:
- If the exact time a transaction was broadcast is known, matching with the block timestamp narrows candidates
- Pool mining rewards have known timing that can be correlated

### Practical Analysis Capabilities

| Technique | Reliability | Notes |
|-----------|------------|-------|
| Newest ring member heuristic | ~80% per input | Far from certain; not forensically admissible alone |
| Chain reaction analysis | Variable | Only effective on old transactions with low ring sizes |
| Timing correlation | Low-Medium | Requires external timing data |
| Churning detection | Low | Statistical patterns in self-sends |

**Bottom line**: Monero analysis produces probabilistic leads, not definitive clusters. Results should never be presented as certain.

---

## Zcash (ZEC)

### Privacy Mechanisms

**Shielded Transactions**: Zcash supports two transaction types:
- **Transparent**: Identical to Bitcoin, fully visible on-chain
- **Shielded**: Uses zk-SNARKs to hide sender, receiver, and amount

### Analysis Opportunities

**Transparent Pool**: A significant portion of Zcash transactions are transparent and can be analyzed with Bitcoin-style heuristics.

**Pool Transitions**: When funds move between transparent and shielded pools, the transition points are visible:
- `t -> z` (shielding): The transparent source is known
- `z -> t` (deshielding): The transparent destination is known
- Matching shielding amounts with deshielding amounts can link them

**Historical Turnstile Analysis**: Early Zcash had a vulnerability where the order of operations in pool transitions was predictable.

**Sapling/Orchard Improvements**: Newer Zcash protocols have larger anonymity sets and more efficient shielded transactions, making analysis harder.

---

## Tornado Cash (Ethereum)

### How It Works

Tornado Cash is a smart contract mixer on Ethereum with fixed-denomination pools:
- 0.1 ETH, 1 ETH, 10 ETH, 100 ETH
- Users deposit a fixed amount and receive a cryptographic note
- Later, they withdraw the same amount to a different address
- The contract breaks the on-chain link between deposit and withdrawal

### Analysis Approaches

**Timing Correlation**: If a deposit and withdrawal happen in close temporal proximity with few other deposits/withdrawals in between, the anonymity set is small.

**Amount Matching**: Since pools are fixed-denomination, this isn't useful for single deposits. But patterns emerge when users make multiple deposits to construct specific amounts.

**Unique Denomination Sequences**: If a user deposits 3x 1 ETH + 1x 0.1 ETH, and someone withdraws the same sequence shortly after, the combined pattern has a smaller anonymity set than individual deposits.

**Gas Price Fingerprinting**: If the same wallet configuration (gas price, gas limit patterns) is used for both deposit and withdrawal transactions, behavioral linking may be possible.

**Known Pool Contracts**:
| Contract | Pool Size |
|----------|-----------|
| `0x12D6...` | 0.1 ETH |
| `0x47CE...` | 1 ETH |
| `0x910C...` | 10 ETH |
| `0xA160...` | 100 ETH |

### Post-Sanctions Context

Following OFAC sanctions on Tornado Cash (August 2022), interactions with these contracts are flagged by compliance systems. ChainCluster detects Tornado Cash interactions as part of the privacy scoring system.

---

## Analysis Ethics

### Fundamental Principles

1. **Privacy is a right**: Financial privacy is recognized as a fundamental right in many jurisdictions. Analysis tools should be used to investigate specific criminal activity, not for mass surveillance.

2. **Authorization required**: Blockchain analysis for law enforcement requires proper legal authority (subpoenas, warrants, or equivalent). For compliance purposes, it should follow established regulatory frameworks.

3. **Probabilistic results**: Clustering results are heuristic estimates, not proof. They should be clearly presented as probabilistic and independently verified before any legal action.

4. **False positive awareness**: Every heuristic has known failure modes. Analysts must understand these limitations and communicate uncertainty to stakeholders.

5. **Proportionality**: The level of analysis should be proportionate to the investigation's purpose and legal basis.
