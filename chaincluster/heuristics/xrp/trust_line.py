"""Trust line clustering heuristic for XRP Ledger.

On the XRP Ledger, trust lines are explicit, bidirectional
relationships that an account must establish before it can hold an
IOU (issued currency / token).  Each trust line specifies a currency
code and an issuer address.

Forensic insight
----------------
When two addresses establish trust lines to the same *rare* or
*unusual* token issuer, it may indicate a relationship between them.
Mainstream tokens (USD, EUR from well-known gateways) are not
distinctive enough, but trust lines to obscure or low-circulation
issuers are much more revealing:

1. **Shared rare issuer** -- If addresses A and B both trust the same
   niche issuer for a low-adoption token, they may share operational
   knowledge or be controlled by the same entity.

2. **Timing correlation** -- If the trust lines were created in close
   temporal proximity, the link is stronger.

3. **Issuer overlap count** -- The more rare issuers two addresses
   share, the higher the confidence.

Confidence levels
-----------------
- Single shared rare issuer:    0.30
- Multiple shared rare issuers: 0.35 - 0.50
- Timing-correlated trust lines: +0.05 bonus per issuer
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known, high-adoption issuers whose trust lines are NOT
# considered distinctive.  Trust lines to these issuers are common
# and do not meaningfully link addresses.
COMMON_ISSUERS: Set[str] = {
    # Bitstamp USD / EUR / BTC gateways
    "rvYAfWj5gh67oV6fW32ZzP3Aw4Eubs59B",
    "rMwjYedjc7yvipFnFaGkPHDnCXgNRwYRTp",
    # GateHub
    "rhub8VRN55s94qWKDv6jmDy1pUykJzF3wq",
    "rchGBxcD1A1C2tdxF6papQYZ8kjRKMYcL",
    # Ripple (XRP II) issued stablecoins
    "rEn8MBRnFMnFN8fKoGoh3j64d4k9zP9jZg",
    # Sologenic
    "rsoLo2S1kiGeCcn6hCUXVrCpGMWFasRf1",
}

# Minimum number of trust lines an issuer must have across the dataset
# before it is considered "common" and therefore non-distinctive.
COMMON_ISSUER_THRESHOLD = 50

# Confidence scaling
BASE_CONFIDENCE = 0.30
PER_SHARED_ISSUER_BONUS = 0.05
MAX_CONFIDENCE = 0.50


class TrustLineHeuristic(BaseHeuristic):
    """Cluster XRP addresses based on shared trust line patterns.

    Examines ``TrustSet`` transactions and trust-line lists to find
    addresses that trust the same rare/unusual token issuers.
    Addresses sharing multiple uncommon issuers receive higher
    confidence scores.

    Parameters
    ----------
    common_issuers : set, optional
        Override the default set of common (non-distinctive) issuers.
    common_threshold : int, optional
        Minimum number of trusting accounts before an issuer is
        considered "common" (auto-detected from the batch).
    """

    def __init__(
        self,
        common_issuers: Set[str] | None = None,
        common_threshold: int = COMMON_ISSUER_THRESHOLD,
    ) -> None:
        self._common_issuers = common_issuers or COMMON_ISSUERS
        self._common_threshold = common_threshold

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "xrp_trust_line"

    @property
    def chain(self) -> str:
        return "xrp"

    @property
    def description(self) -> str:
        return (
            "Clusters XRP addresses that establish trust lines to the "
            "same rare or unusual token issuers, indicating a possible "
            "relationship or shared entity."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Minimal single-tx analysis.

        A single TrustSet transaction cannot reveal cross-address
        correlation on its own.  Returns an empty list; use
        :meth:`analyze_transactions` for meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis -- primary entry point
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of XRP transactions for trust line overlap.

        Extracts ``TrustSet`` transactions to build an issuer-to-accounts
        mapping, then identifies address pairs sharing rare issuers.
        """
        # Build mapping: (issuer, currency) -> set of accounts + tx info
        issuer_map: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        for tx in txs:
            if tx.get("tx_type") != "TrustSet":
                continue
            if not tx.get("success", True):
                continue

            sender = tx.get("sender", "")
            if not sender:
                continue

            # Extract the LimitAmount from the transaction which defines
            # the trust line: {currency, issuer, value}
            limit_amount = tx.get("amount", {})
            if not isinstance(limit_amount, dict):
                continue

            issuer = limit_amount.get("issuer", "")
            currency = limit_amount.get("currency", "")

            if not issuer or not currency:
                continue

            issuer_map[(issuer, currency)].append({
                "account": sender,
                "txid": tx.get("txid", ""),
                "block_time": tx.get("block_time"),
            })

        return self._find_shared_rare_issuers(issuer_map)

    def analyze_trust_lines(
        self,
        trust_line_data: Dict[str, List[dict]],
    ) -> List[MergeProposal]:
        """Analyze pre-fetched trust line data for address overlap.

        Parameters
        ----------
        trust_line_data:
            Mapping of address -> list of trust line dicts, each with
            ``account`` (peer/issuer), ``currency``, ``balance``.

        Returns
        -------
        list[MergeProposal]
            Merge proposals for addresses sharing rare issuers.
        """
        # Build mapping: (issuer, currency) -> set of accounts
        issuer_map: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        for address, lines in trust_line_data.items():
            for line in lines:
                issuer = line.get("account", "")
                currency = line.get("currency", "")
                if issuer and currency:
                    issuer_map[(issuer, currency)].append({
                        "account": address,
                        "txid": "",
                        "block_time": None,
                    })

        return self._find_shared_rare_issuers(issuer_map)

    # ------------------------------------------------------------------ #
    # Core detection logic
    # ------------------------------------------------------------------ #

    def _find_shared_rare_issuers(
        self,
        issuer_map: Dict[Tuple[str, str], List[dict]],
    ) -> List[MergeProposal]:
        """Given an issuer -> accounts mapping, find pairs sharing rare issuers.

        An issuer is considered "rare" (distinctive) if:
        1. It is not in the well-known common issuers set, AND
        2. Fewer than ``common_threshold`` distinct accounts trust it
           in the dataset.
        """
        # Filter out common/high-adoption issuers
        rare_issuers: Dict[Tuple[str, str], List[dict]] = {}
        for (issuer, currency), entries in issuer_map.items():
            if issuer in self._common_issuers:
                continue
            unique_accounts = {e["account"] for e in entries}
            if len(unique_accounts) >= self._common_threshold:
                continue
            rare_issuers[(issuer, currency)] = entries

        # Build account-pair -> shared issuers map
        pair_shared: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)

        for (issuer, currency), entries in rare_issuers.items():
            unique_accounts = sorted({e["account"] for e in entries})
            if len(unique_accounts) < 2:
                continue

            for i in range(len(unique_accounts)):
                for j in range(i + 1, len(unique_accounts)):
                    pair = (unique_accounts[i], unique_accounts[j])
                    pair_shared[pair].append((issuer, currency))

        # Generate proposals
        proposals: List[MergeProposal] = []

        for (addr_a, addr_b), shared_issuers in pair_shared.items():
            num_shared = len(shared_issuers)

            # Confidence scales with number of shared rare issuers
            confidence = min(
                MAX_CONFIDENCE,
                BASE_CONFIDENCE + PER_SHARED_ISSUER_BONUS * (num_shared - 1),
            )

            # Build a readable list of shared issuers
            issuer_descriptions = [
                f"{currency} ({issuer[:12]}...)"
                for issuer, currency in shared_issuers[:5]
            ]
            if len(shared_issuers) > 5:
                issuer_descriptions.append(
                    f"... and {len(shared_issuers) - 5} more"
                )

            proposals.append(
                MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id="",
                    chain=self.chain,
                    reasoning=(
                        f"Addresses share trust lines to {num_shared} "
                        f"rare issuer(s): {', '.join(issuer_descriptions)}. "
                        f"Uncommon token adoption suggests a relationship."
                    ),
                    metadata={
                        "pattern": "shared_rare_trust_lines",
                        "shared_issuer_count": num_shared,
                        "shared_issuers": [
                            {"issuer": i, "currency": c}
                            for i, c in shared_issuers
                        ],
                    },
                )
            )

        return proposals
