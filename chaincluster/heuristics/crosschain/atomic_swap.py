"""Atomic swap detection heuristic for cross-chain clustering.

Atomic swaps use Hash Time-Locked Contracts (HTLCs) to enable trustless
exchange of assets across different blockchains.  Both sides of the swap
commit to the same hash preimage: if the same hash appears in an HTLC on
Bitcoin *and* an HTLC on Ethereum, the initiator addresses on each chain
are very likely the same entity (or cooperating parties in the same swap).

This heuristic detects HTLC patterns on both Bitcoin and Ethereum and
correlates them by shared hash preimage to produce cross-chain merge
proposals.
"""

from typing import Dict, List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Bitcoin script opcodes relevant to HTLC detection
OP_IF = "OP_IF"
OP_HASH160 = "OP_HASH160"
OP_EQUALVERIFY = "OP_EQUALVERIFY"
OP_CHECKLOCKTIMEVERIFY = "OP_CHECKLOCKTIMEVERIFY"
OP_CHECKSIG = "OP_CHECKSIG"

# Minimum set of opcodes that indicate an HTLC script
HTLC_REQUIRED_OPCODES = {OP_IF, OP_HASH160, OP_EQUALVERIFY}

# Confidence for cross-chain hash-preimage match
ATOMIC_SWAP_CONFIDENCE = 0.85


class AtomicSwapHeuristic(BaseHeuristic):
    """Detect Hash Time-Locked Contract patterns across chains.

    When the same hash preimage appears in HTLCs on two different
    blockchains, the initiating addresses are proposed as belonging
    to the same entity with high confidence.
    """

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "atomic_swap_detection"

    @property
    def chain(self) -> str:
        return "crosschain"

    @property
    def description(self) -> str:
        return (
            "Detect HTLC-based atomic swaps and link initiator "
            "addresses across chains via shared hash preimages."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Check if *tx* contains an HTLC pattern.

        Single-transaction analysis can only flag the presence of an
        HTLC; cross-chain linking requires :meth:`correlate_atomic_swaps`.
        """
        proposals: List[MergeProposal] = []
        htlc = self.detect_htlc_pattern(tx)
        if htlc is None:
            return proposals

        txid = tx.get("txid", tx.get("hash", ""))
        proposals.append(
            MergeProposal(
                address_a=htlc.get("initiator", "unknown"),
                address_b=htlc.get("redeemer", "unknown"),
                confidence=0.50,
                heuristic=self.name,
                tx_id=txid,
                chain=htlc.get("chain", "unknown"),
                reasoning=(
                    f"HTLC pattern detected in tx {txid} on {htlc['chain']} "
                    f"(hash={htlc['hash_value'][:16]}..., "
                    f"timelock={htlc['timelock']})"
                ),
                metadata=htlc,
            )
        )
        return proposals

    def detect_htlc_pattern(self, tx: dict) -> Optional[dict]:
        """Inspect *tx* for HTLC characteristics.

        Bitcoin
            Look for P2SH scripts containing OP_IF / OP_HASH160 /
            OP_EQUALVERIFY with a timelock (OP_CHECKLOCKTIMEVERIFY).

        Ethereum
            Look for contract creation or interaction with a hashlock
            and timelock pattern in the input data.

        Returns
        -------
        dict or None
            ``{type, hash_value, timelock, chain, initiator, redeemer}``
            if an HTLC is detected, otherwise ``None``.
        """
        # --- Bitcoin HTLC detection ---
        if "vin" in tx:
            return self._detect_bitcoin_htlc(tx)

        # --- Ethereum HTLC detection ---
        if "input" in tx or "data" in tx:
            return self._detect_ethereum_htlc(tx)

        return None

    def correlate_atomic_swaps(
        self,
        btc_txs: list,
        eth_txs: list,
    ) -> List[MergeProposal]:
        """Match HTLCs across Bitcoin and Ethereum by hash preimage.

        If the same hash value appears in an HTLC on both chains, the
        initiator addresses are proposed as belonging to the same entity.

        Parameters
        ----------
        btc_txs : list
            Bitcoin transactions to scan for HTLC patterns.
        eth_txs : list
            Ethereum transactions to scan for HTLC patterns.

        Returns
        -------
        list[MergeProposal]
            Cross-chain merge proposals with confidence
            ``ATOMIC_SWAP_CONFIDENCE``.
        """
        btc_htlcs: Dict[str, dict] = {}
        for tx in btc_txs:
            htlc = self.detect_htlc_pattern(tx)
            if htlc and htlc.get("hash_value"):
                btc_htlcs[htlc["hash_value"]] = {
                    "htlc": htlc,
                    "tx": tx,
                }

        eth_htlcs: Dict[str, dict] = {}
        for tx in eth_txs:
            htlc = self.detect_htlc_pattern(tx)
            if htlc and htlc.get("hash_value"):
                eth_htlcs[htlc["hash_value"]] = {
                    "htlc": htlc,
                    "tx": tx,
                }

        proposals: List[MergeProposal] = []
        common_hashes = set(btc_htlcs.keys()) & set(eth_htlcs.keys())

        for hash_value in common_hashes:
            btc_entry = btc_htlcs[hash_value]
            eth_entry = eth_htlcs[hash_value]

            btc_initiator = btc_entry["htlc"].get("initiator", "unknown_btc")
            eth_initiator = eth_entry["htlc"].get("initiator", "unknown_eth")
            btc_txid = btc_entry["tx"].get("txid", "")
            eth_txid = eth_entry["tx"].get("hash", "")

            proposals.append(
                MergeProposal(
                    address_a=btc_initiator,
                    address_b=eth_initiator,
                    confidence=ATOMIC_SWAP_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=f"{btc_txid}<->{eth_txid}",
                    chain=self.chain,
                    reasoning=(
                        f"Same HTLC hash preimage {hash_value[:16]}... found on "
                        f"Bitcoin (tx {btc_txid[:12]}...) and Ethereum "
                        f"(tx {eth_txid[:12]}...); initiator addresses are "
                        f"very likely the same entity."
                    ),
                    metadata={
                        "hash_preimage": hash_value,
                        "btc_txid": btc_txid,
                        "eth_txid": eth_txid,
                        "btc_timelock": btc_entry["htlc"].get("timelock"),
                        "eth_timelock": eth_entry["htlc"].get("timelock"),
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_bitcoin_htlc(tx: dict) -> Optional[dict]:
        """Parse Bitcoin tx scripts for HTLC opcodes."""
        for vin in tx.get("vin", []):
            scriptsig_asm = vin.get("scriptsig_asm", "")
            witness = vin.get("witness", [])

            # Combine script data for analysis
            script_data = scriptsig_asm
            if witness:
                script_data += " " + " ".join(
                    w if isinstance(w, str) else "" for w in witness
                )

            if not script_data:
                continue

            # Check for HTLC opcode pattern
            has_required = all(op in script_data for op in HTLC_REQUIRED_OPCODES)
            has_timelock = OP_CHECKLOCKTIMEVERIFY in script_data

            if has_required and has_timelock:
                # Extract hash value (follows OP_HASH160, 20-byte hex)
                hash_value = ""
                parts = script_data.split()
                for i, part in enumerate(parts):
                    if part == OP_HASH160 and i + 1 < len(parts):
                        candidate = parts[i + 1]
                        if len(candidate) == 40:  # 20 bytes hex
                            hash_value = candidate
                            break

                # Extract timelock value
                timelock = 0
                for i, part in enumerate(parts):
                    if part == OP_CHECKLOCKTIMEVERIFY and i > 0:
                        try:
                            timelock = int(parts[i - 1], 16)
                        except (ValueError, IndexError):
                            timelock = 0

                # Initiator is the first input address
                prevout = vin.get("prevout", {})
                initiator = prevout.get("scriptpubkey_address", vin.get("address", ""))

                return {
                    "type": "htlc",
                    "hash_value": hash_value,
                    "timelock": timelock,
                    "chain": "bitcoin",
                    "initiator": initiator,
                    "redeemer": "",
                }

        return None

    @staticmethod
    def _detect_ethereum_htlc(tx: dict) -> Optional[dict]:
        """Parse Ethereum tx input data for HTLC patterns.

        Common HTLC contract patterns include a 32-byte hashlock and
        a uint256 timelock in the constructor or method parameters.
        """
        input_data = tx.get("input", tx.get("data", ""))
        if not isinstance(input_data, str) or len(input_data) < 74:
            return None

        # Known HTLC method selectors
        htlc_selectors = {
            "0x7249fbb6": "newContract(address,bytes32,uint256)",
            "0xeb84e7f2": "open(bytes32,address,uint256)",
            "0x47e7ef24": "deposit(bytes32,uint256)",
        }

        selector = input_data[:10].lower()
        if selector not in htlc_selectors:
            return None

        # Extract hashlock (first 32-byte parameter after selector)
        params = input_data[10:]
        hash_value = ""
        timelock = 0

        if len(params) >= 64:
            hash_value = params[:64]

        if len(params) >= 128:
            try:
                timelock = int(params[64:128], 16)
            except ValueError:
                timelock = 0

        initiator = tx.get("from", "")

        return {
            "type": "htlc",
            "hash_value": hash_value,
            "timelock": timelock,
            "chain": "ethereum",
            "initiator": initiator,
            "redeemer": tx.get("to", ""),
            "method": htlc_selectors.get(selector, "unknown"),
        }
