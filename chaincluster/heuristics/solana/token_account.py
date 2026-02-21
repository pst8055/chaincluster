"""Heuristic that clusters Solana addresses through SPL token account ownership.

On Solana, SPL token balances are held in dedicated *token accounts* that
are owned by a parent wallet.  The Associated Token Account (ATA) program
deterministically derives a token account address from ``(wallet, mint)``.

Key observations:

1. **Direct ownership**: Multiple token accounts funded or created by the
   same wallet are trivially controlled by that wallet.
2. **Shared token accounts**: If wallet A creates / funds token accounts
   X, Y, Z and wallet B also interacts with the same set of token
   accounts, there is a strong signal that A and B are related.
3. **ATA determinism**: Because ATAs derive from ``(wallet, mint)``, if
   two wallets share ATAs for the same set of mints the signal is weaker
   (many users hold popular tokens).  The heuristic discounts popular
   mints and weights rare-mint overlap higher.

Confidence: 0.6 - 0.8 depending on overlap strength and mint rarity.
"""

from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known token mints that are so widely held they provide little
# clustering signal (SOL wrappers, USDC, USDT, etc.).
_POPULAR_MINTS: FrozenSet[str] = frozenset({
    "So11111111111111111111111111111111111111112",    # Wrapped SOL
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
    "mSoLzYCxHdYgdzU16g5QSh3i5K3z3KZK7ytfqcJm7So",  # mSOL
    "7dHbWXmci3dT8UFYWYZweBLXgycu7Y3iL6trKn1Y7ARj",  # stSOL
    "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",  # BONK
})

# Minimum number of shared token accounts to consider a link
_MIN_SHARED_ACCOUNTS = 2

# Minimum number of shared rare mints to consider a link
_MIN_SHARED_RARE_MINTS = 1


class TokenAccountHeuristic(BaseHeuristic):
    """Clusters Solana wallets based on SPL token account relationships.

    Analyses token balance changes in transactions to build a map of which
    wallets own or interact with which token accounts.  Wallets that share
    unusual token-account overlaps are proposed for merging.

    Confidence
    ----------
    - 0.6: Moderate overlap in token accounts or shared rare-mint ATAs.
    - 0.7: Strong overlap in token accounts with funding relationship.
    - 0.8: Direct evidence that one wallet created token accounts later
      used by the other wallet.
    """

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "solana_token_account_ownership"

    @property
    def chain(self) -> str:
        return "solana"

    @property
    def description(self) -> str:
        return (
            "Clusters wallets that share ownership of or interaction "
            "with the same SPL token accounts and Associated Token "
            "Accounts, weighted by mint rarity."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Extract token account creation/funding events from a single tx.

        For a single transaction, we can detect when a signer creates or
        funds a token account, linking the signer to that token account.
        If multiple signers are involved, we can link them.
        """
        proposals: List[MergeProposal] = []
        signers = self._extract_signers(tx)
        tx_sig = tx.get("txid", tx.get("signature", ""))

        # Look for createAccount / createAssociatedTokenAccount instructions
        funders: List[str] = []
        token_account_owners: List[str] = []

        for ix in tx.get("instructions", []):
            ix_type = ix.get("type", "")
            info = ix.get("info", {})

            if ix_type in (
                "createAccount",
                "createAssociatedTokenAccount",
                "create",
                "initializeAccount",
                "initializeAccount3",
            ):
                funder = info.get("source", info.get("payer", ""))
                owner = info.get("wallet", info.get("owner", ""))

                if funder and funder not in funders:
                    funders.append(funder)
                if owner and owner not in token_account_owners:
                    token_account_owners.append(owner)

        # If a funder creates a token account owned by a different address,
        # link the funder to the owner.
        seen: Set[Tuple[str, str]] = set()
        for funder in funders:
            for owner in token_account_owners:
                if funder == owner:
                    continue
                pair = tuple(sorted((funder, owner)))
                if pair in seen:
                    continue
                seen.add(pair)

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=0.75,
                        heuristic=self.name,
                        tx_id=tx_sig,
                        chain=self.chain,
                        reasoning=(
                            f"Address {funder[:8]}.. funded a token account "
                            f"owned by {owner[:8]}.. in the same transaction."
                        ),
                        metadata={
                            "pattern": "token_account_funding",
                            "funder": funder,
                            "owner": owner,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyse a batch of transactions to find token-account-based
        clusters.

        Builds three relationship maps then generates proposals:

        1. **Owner map**: wallet -> set of token accounts it owns.
        2. **Interactor map**: wallet -> set of token accounts it has
           interacted with (transfers to/from).
        3. **Mint map**: wallet -> set of mints it holds.

        Wallets with significant overlap across these maps are proposed
        for merging.
        """
        # Collect single-tx proposals first
        proposals: List[MergeProposal] = []
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Build relationship maps from token transfer data
        # wallet -> set of token accounts interacted with
        wallet_token_accounts: Dict[str, Set[str]] = defaultdict(set)
        # wallet -> set of mints held
        wallet_mints: Dict[str, Set[str]] = defaultdict(set)
        # token_account -> owner wallet
        token_account_owner: Dict[str, str] = {}
        # Track which tx linked a wallet to token accounts
        wallet_tx_evidence: Dict[str, str] = {}

        for tx in txs:
            tx_sig = tx.get("txid", tx.get("signature", ""))
            signers = set(self._extract_signers(tx))

            # Process token transfers
            for transfer in tx.get("token_transfers", []):
                owner = transfer.get("owner", "")
                token_account = transfer.get("token_account", "")
                mint = transfer.get("mint", "")

                if owner and token_account:
                    wallet_token_accounts[owner].add(token_account)
                    token_account_owner[token_account] = owner
                    wallet_tx_evidence[owner] = tx_sig

                if owner and mint:
                    wallet_mints[owner].add(mint)

            # Process instructions for ATA creation
            for ix in tx.get("instructions", []):
                ix_type = ix.get("type", "")
                info = ix.get("info", {})

                if ix_type in (
                    "createAssociatedTokenAccount",
                    "create",
                ):
                    funder = info.get("source", info.get("payer", ""))
                    wallet = info.get("wallet", info.get("owner", ""))
                    account = info.get("account", "")
                    mint = info.get("mint", "")

                    if funder and account:
                        wallet_token_accounts[funder].add(account)
                        wallet_tx_evidence[funder] = tx_sig
                    if wallet and account:
                        wallet_token_accounts[wallet].add(account)
                        token_account_owner[account] = wallet
                        wallet_tx_evidence[wallet] = tx_sig
                    if wallet and mint:
                        wallet_mints[wallet].add(mint)
                    if funder and mint:
                        wallet_mints[funder].add(mint)

            # Fee payer often owns associated accounts
            for signer in signers:
                for inp in tx.get("inputs", []):
                    addr = inp.get("address", "")
                    if addr and addr != signer and inp.get("signer"):
                        wallet_token_accounts[signer].add(addr)

        # Generate proposals from shared token accounts
        proposals.extend(
            self._propose_from_shared_accounts(
                wallet_token_accounts, wallet_tx_evidence
            )
        )

        # Generate proposals from shared rare mints
        proposals.extend(
            self._propose_from_shared_mints(
                wallet_mints, wallet_tx_evidence
            )
        )

        return proposals

    # ------------------------------------------------------------------ #
    # Proposal generators
    # ------------------------------------------------------------------ #

    def _propose_from_shared_accounts(
        self,
        wallet_accounts: Dict[str, Set[str]],
        tx_evidence: Dict[str, str],
    ) -> List[MergeProposal]:
        """Propose merges for wallets that share token accounts."""
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        wallets = sorted(wallet_accounts.keys())

        for i in range(len(wallets)):
            for j in range(i + 1, len(wallets)):
                wallet_a = wallets[i]
                wallet_b = wallets[j]

                shared = wallet_accounts[wallet_a] & wallet_accounts[wallet_b]
                if len(shared) < _MIN_SHARED_ACCOUNTS:
                    continue

                pair = tuple(sorted((wallet_a, wallet_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Confidence scales with number of shared accounts
                overlap_ratio = len(shared) / min(
                    len(wallet_accounts[wallet_a]),
                    len(wallet_accounts[wallet_b]),
                )
                confidence = min(0.6 + 0.2 * overlap_ratio, 0.8)
                confidence = round(confidence, 4)

                tx_id = tx_evidence.get(wallet_a, tx_evidence.get(wallet_b, ""))

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=tx_id,
                        chain=self.chain,
                        reasoning=(
                            f"Wallets share {len(shared)} token account(s) "
                            f"(overlap ratio {overlap_ratio:.2f})."
                        ),
                        metadata={
                            "pattern": "shared_token_accounts",
                            "shared_count": len(shared),
                            "overlap_ratio": round(overlap_ratio, 4),
                            "shared_accounts": sorted(shared)[:10],
                        },
                    )
                )

        return proposals

    def _propose_from_shared_mints(
        self,
        wallet_mints: Dict[str, Set[str]],
        tx_evidence: Dict[str, str],
    ) -> List[MergeProposal]:
        """Propose merges for wallets that hold the same rare token mints."""
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        wallets = sorted(wallet_mints.keys())

        # Count global mint frequency to identify rare mints
        mint_frequency: Dict[str, int] = defaultdict(int)
        for mints in wallet_mints.values():
            for mint in mints:
                mint_frequency[mint] += 1

        for i in range(len(wallets)):
            for j in range(i + 1, len(wallets)):
                wallet_a = wallets[i]
                wallet_b = wallets[j]

                shared_mints = wallet_mints[wallet_a] & wallet_mints[wallet_b]

                # Filter to rare mints only (exclude popular and globally common)
                rare_shared = {
                    m for m in shared_mints
                    if m not in _POPULAR_MINTS
                    and mint_frequency.get(m, 0) <= max(3, len(wallets) // 10)
                }

                if len(rare_shared) < _MIN_SHARED_RARE_MINTS:
                    continue

                pair = tuple(sorted((wallet_a, wallet_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Confidence: more rare shared mints => stronger signal
                confidence = min(0.6 + 0.05 * len(rare_shared), 0.75)
                confidence = round(confidence, 4)

                tx_id = tx_evidence.get(wallet_a, tx_evidence.get(wallet_b, ""))

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=tx_id,
                        chain=self.chain,
                        reasoning=(
                            f"Wallets share {len(rare_shared)} rare token "
                            f"mint(s) out of {len(shared_mints)} total "
                            f"shared mints."
                        ),
                        metadata={
                            "pattern": "shared_rare_mints",
                            "rare_shared_count": len(rare_shared),
                            "total_shared_count": len(shared_mints),
                            "rare_mints": sorted(rare_shared)[:10],
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_signers(tx: dict) -> List[str]:
        """Return the list of signer addresses from a normalised Solana
        transaction."""
        signers: List[str] = []

        for ak in tx.get("account_keys", []):
            if isinstance(ak, dict) and ak.get("signer"):
                pubkey = ak.get("pubkey", "")
                if pubkey and pubkey not in signers:
                    signers.append(pubkey)

        if signers:
            return signers

        # Fallback: treat the first input as the signer
        for inp in tx.get("inputs", []):
            addr = inp.get("address", "")
            if addr and addr not in signers:
                signers.append(addr)
                break

        return signers
