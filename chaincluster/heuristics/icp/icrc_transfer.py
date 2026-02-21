"""Heuristic that clusters principals by ICRC-1/ICRC-2 token transfer patterns.

ICRC-1 is the fungible token standard on the Internet Computer, analogous
to ERC-20 on Ethereum.  ICRC-2 extends it with an approval/allowance
mechanism (like ERC-20's ``approve`` + ``transferFrom``).

Key ICRC tokens:

* **ICP** -- the native token (managed by the ICP Ledger canister).
* **ckBTC** -- chain-key Bitcoin, a 1:1 BTC-backed token on ICP.
* **ckETH** -- chain-key Ethereum, a 1:1 ETH-backed token on ICP.
* **SNS tokens** -- governance tokens for Service Nervous System DAOs
  (e.g. OpenChat, BOOM DAO, Kinic, etc.).
* **Various DeFi tokens** -- created by projects on ICP.

Transfer patterns that signal common ownership:

1. **Pass-through** (A -> B -> C): Address B receives tokens from A and
   quickly forwards them to C.  This suggests A and C may share ownership
   with B acting as a relay or mixer.

2. **Consolidation** (many -> one): Multiple principals send tokens to
   the same address -- typical of exchange deposit flows or wallet
   consolidation by the same entity.

3. **Distribution** (one -> many): A single principal distributes tokens
   to many recipients -- exchange withdrawals, payroll, or airdrop
   operations.

4. **Approval patterns** (icrc2_approve): When principal A approves
   principal B to spend tokens on its behalf, it is a moderate signal
   of trust/common control.

Confidence range: 0.40 - 0.70
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Well-known ICRC token ledger canisters
# ---------------------------------------------------------------------------

KNOWN_TOKEN_LEDGERS: Dict[str, str] = {
    "ryjl3-tyaaa-aaaaa-aaaba-cai": "ICP",
    "nbsys-saaaa-aaaar-qaaga-cai": "ckBTC",
    "sv3dd-oaaaa-aaaar-qacoa-cai": "ckETH",
    "2ouva-viaaa-aaaaq-aaamq-cai": "OpenChat (CHAT)",
    "xsi2v-cyaaa-aaaaq-aabfq-cai": "BOOM DAO (BOOM)",
    "73mez-iiaaa-aaaaq-aaasq-cai": "Kinic (KINIC)",
    "uf2wh-taaaa-aaaaq-aabna-cai": "SONIC",
    "zfcdd-tqaaa-aaaaq-aaaga-cai": "SNS-1",
    "4c4fd-caaaa-aaaaq-aaa3a-cai": "ICX",
    "cngnf-vqaaa-aaaar-qag4q-cai": "ckUSDC",
}

# High-value tokens for which pass-through is more significant
HIGH_VALUE_TOKENS: Set[str] = {
    "ryjl3-tyaaa-aaaaa-aaaba-cai",   # ICP
    "nbsys-saaaa-aaaar-qaaga-cai",   # ckBTC
    "sv3dd-oaaaa-aaaar-qacoa-cai",   # ckETH
    "cngnf-vqaaa-aaaar-qag4q-cai",   # ckUSDC
}


class ICRCTransferHeuristic(BaseHeuristic):
    """Clusters principals based on ICRC-1/ICRC-2 token transfer patterns.

    Detects pass-through chains (A -> B -> C in rapid succession),
    consolidation patterns (many -> one), distribution patterns
    (one -> many), and approval relationships -- with particular
    attention to high-value tokens like ICP, ckBTC, and ckETH.
    """

    # Time window for pass-through detection (seconds).
    # ICP blocks are produced every ~1 second, so a 10-minute window
    # is generous.
    PASSTHROUGH_WINDOW_SECONDS = 600

    # Minimum senders/receivers for consolidation/distribution
    CONSOLIDATION_MIN_SENDERS = 3
    DISTRIBUTION_MIN_RECEIVERS = 3

    # High-value token confidence boost
    HIGH_VALUE_BOOST = 0.05

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "icp_icrc_transfer"

    @property
    def chain(self) -> str:
        return "icp"

    @property
    def description(self) -> str:
        return (
            "Clusters ICP principals via ICRC-1/ICRC-2 token transfer "
            "patterns including pass-through, consolidation, "
            "distribution, and approval relationships."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyse a single transaction for approval signals.

        APPROVE operations directly link the owner and spender
        principals.  Other transfer patterns require batch context.
        """
        op_type = tx.get("operation_type", "")

        if op_type == "APPROVE":
            return self._analyze_approval(tx)

        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Combines per-transaction approval detection with graph-based
        analysis of transfer patterns.
        """
        proposals: List[MergeProposal] = []

        # Phase 1: Per-transaction approval signals
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Phase 2: Extract transfer records and run graph analysis
        transfers = self._extract_transfers(txs)

        if transfers:
            proposals.extend(self._detect_passthrough_chains(transfers))
            proposals.extend(self._detect_consolidation(transfers))
            proposals.extend(self._detect_distribution(transfers))

        return proposals

    # ------------------------------------------------------------------ #
    # Approval analysis
    # ------------------------------------------------------------------ #

    def _analyze_approval(self, tx: dict) -> List[MergeProposal]:
        """Produce a merge proposal from an APPROVE operation.

        When principal A approves principal B to spend tokens on its
        behalf (icrc2_approve), it is a moderate signal of shared
        control.  Legitimate third-party approvals exist (DEX
        interactions), but direct approval to another principal is
        noteworthy.

        Confidence: 0.55 base, 0.60 for high-value tokens.
        """
        owner = self._get_owner(tx)
        spender = self._get_spender(tx)
        token = self._get_token_canister(tx)

        if not owner or not spender or owner == spender:
            return []

        # Skip if spender is a known canister (DEX approval, not person)
        if spender.endswith("-cai"):
            return []

        pair = tuple(sorted((owner, spender)))

        is_high_value = token in HIGH_VALUE_TOKENS
        confidence = 0.55
        if is_high_value:
            confidence += self.HIGH_VALUE_BOOST

        token_name = KNOWN_TOKEN_LEDGERS.get(token, token[:20])

        return [
            MergeProposal(
                address_a=pair[0],
                address_b=pair[1],
                confidence=round(confidence, 4),
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"ICRC-2 approval: {owner[:16]}.. approved "
                    f"{spender[:16]}.. to spend {token_name} tokens "
                    f"-- likely same entity or close trust relationship."
                ),
                metadata={
                    "pattern": "icrc2_approval",
                    "owner": owner,
                    "spender": spender,
                    "token_canister": token,
                    "token_name": token_name,
                    "is_high_value": is_high_value,
                },
            )
        ]

    # ------------------------------------------------------------------ #
    # Transfer extraction
    # ------------------------------------------------------------------ #

    def _extract_transfers(self, txs: list) -> List[dict]:
        """Extract ICRC-1 transfer records from normalised transactions.

        A transfer record has the shape::

            {
                "from_addr": "...",
                "to_addr": "...",
                "token_canister": "...",
                "value": 100000000,
                "timestamp": 1700000000,
                "txid": "abc..."
            }
        """
        transfers: List[dict] = []

        for tx in txs:
            op_type = tx.get("operation_type", "")
            if op_type != "TRANSACTION":
                continue

            inputs = tx.get("inputs", [])
            outputs = tx.get("outputs", [])

            if not inputs or not outputs:
                continue

            # Find the sender (non-fee input)
            sender = ""
            for inp in inputs:
                if inp.get("type", "") != "fee":
                    sender = inp.get("address", "")
                    break
            if not sender:
                sender = inputs[0].get("address", "")

            # Find the receiver (output with positive value)
            receiver = ""
            value = 0
            for out in outputs:
                addr = out.get("address", "")
                val = out.get("value", 0)
                if addr and addr != sender and val > 0:
                    receiver = addr
                    value = val
                    break

            if not sender or not receiver:
                continue

            # Determine token canister from metadata
            token = self._get_token_canister(tx)
            timestamp = self._get_timestamp(tx)

            transfers.append({
                "from_addr": sender,
                "to_addr": receiver,
                "token_canister": token,
                "value": value,
                "timestamp": timestamp,
                "txid": tx.get("txid", ""),
            })

        return transfers

    # ------------------------------------------------------------------ #
    # Pass-through detection (A -> B -> C)
    # ------------------------------------------------------------------ #

    def _detect_passthrough_chains(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect A -> B -> C chains where B receives then sends the same
        token within a short window, proposing an A-C link.

        Confidence: 0.45 base, boosted for high-value tokens and value
        matching.
        """
        # Group transfers by token canister
        token_groups: Dict[str, List[dict]] = defaultdict(list)
        for t in transfers:
            token = t.get("token_canister", "")
            if token:
                token_groups[token].append(t)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, group in token_groups.items():
            inbound: Dict[str, List[dict]] = defaultdict(list)
            outbound: Dict[str, List[dict]] = defaultdict(list)

            for t in group:
                sender = t.get("from_addr", "")
                receiver = t.get("to_addr", "")
                if sender:
                    outbound[sender].append(t)
                if receiver:
                    inbound[receiver].append(t)

            # Find intermediaries that appear as both receiver and sender
            intermediaries = set(inbound.keys()) & set(outbound.keys())

            for mid in intermediaries:
                for in_tx in inbound[mid]:
                    in_ts = in_tx.get("timestamp", 0)
                    addr_a = in_tx.get("from_addr", "")
                    in_value = int(in_tx.get("value", 0))

                    for out_tx in outbound[mid]:
                        out_ts = out_tx.get("timestamp", 0)
                        addr_c = out_tx.get("to_addr", "")
                        out_value = int(out_tx.get("value", 0))

                        # Must flow in order: A -> B -> C
                        if out_ts < in_ts:
                            continue

                        delta = abs(out_ts - in_ts)
                        delta_sec = self._normalize_timestamp_diff(delta)

                        if delta_sec > self.PASSTHROUGH_WINDOW_SECONDS:
                            continue

                        if addr_a == addr_c or not addr_a or not addr_c:
                            continue
                        if addr_a == mid or addr_c == mid:
                            continue

                        pair = tuple(sorted((addr_a, addr_c)))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        # Value similarity check
                        value_match = self._values_similar(
                            in_value, out_value
                        )

                        base_confidence = 0.45
                        if token in HIGH_VALUE_TOKENS:
                            base_confidence += self.HIGH_VALUE_BOOST
                        if value_match:
                            base_confidence += 0.05

                        token_name = KNOWN_TOKEN_LEDGERS.get(
                            token, token[:16]
                        )
                        tx_id = in_tx.get("txid", "")

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=round(
                                    min(base_confidence, 0.65), 4
                                ),
                                heuristic=self.name,
                                tx_id=tx_id,
                                chain=self.chain,
                                reasoning=(
                                    f"ICRC pass-through: "
                                    f"{addr_a[:12]}.. -> {mid[:12]}.. "
                                    f"-> {addr_c[:12]}.. for "
                                    f"{token_name} within "
                                    f"{delta_sec:.0f}s."
                                ),
                                metadata={
                                    "pattern": "passthrough",
                                    "token_canister": token,
                                    "token_name": token_name,
                                    "intermediary": mid,
                                    "time_delta_seconds": round(
                                        delta_sec, 2
                                    ),
                                    "is_high_value": token
                                    in HIGH_VALUE_TOKENS,
                                    "value_match": value_match,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Consolidation detection (many -> one)
    # ------------------------------------------------------------------ #

    def _detect_consolidation(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect multiple principals sending the same ICRC token to a
        single address (consolidation = likely same entity depositing to
        an exchange or consolidating wallets).

        Confidence: 0.55 base for high-value tokens, 0.45 for others.
        """
        # token -> receiver -> set of senders
        receiver_map: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        for t in transfers:
            token = t.get("token_canister", "")
            sender = t.get("from_addr", "")
            receiver = t.get("to_addr", "")
            if token and sender and receiver:
                receiver_map[token][receiver].add(sender)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, receivers in receiver_map.items():
            for receiver, senders in receivers.items():
                if len(senders) < self.CONSOLIDATION_MIN_SENDERS:
                    continue

                sorted_senders = sorted(senders)
                base_confidence = (
                    0.55 if token in HIGH_VALUE_TOKENS else 0.45
                )
                # Scale slightly with sender count
                sender_bonus = min(
                    (len(senders) - self.CONSOLIDATION_MIN_SENDERS)
                    * 0.02,
                    0.10,
                )
                confidence = round(
                    min(base_confidence + sender_bonus, 0.70), 4
                )

                token_name = KNOWN_TOKEN_LEDGERS.get(token, token[:16])

                for i in range(len(sorted_senders)):
                    for j in range(i + 1, len(sorted_senders)):
                        pair = (sorted_senders[i], sorted_senders[j])
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=confidence,
                                heuristic=self.name,
                                tx_id="",
                                chain=self.chain,
                                reasoning=(
                                    f"ICRC consolidation: "
                                    f"{len(senders)} principals sent "
                                    f"{token_name} to "
                                    f"{receiver[:12]}.. "
                                    f"(likely wallet consolidation or "
                                    f"exchange deposit)."
                                ),
                                metadata={
                                    "pattern": "consolidation",
                                    "token_canister": token,
                                    "token_name": token_name,
                                    "consolidation_address": receiver,
                                    "sender_count": len(senders),
                                    "is_high_value": token
                                    in HIGH_VALUE_TOKENS,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Distribution detection (one -> many)
    # ------------------------------------------------------------------ #

    def _detect_distribution(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect a single principal distributing an ICRC token to many
        recipients (exchange withdrawal / payroll pattern).

        Confidence: 0.40 (lower -- distributor may be a service, not
        indicative of shared ownership among recipients).
        """
        # token -> sender -> set of receivers
        sender_map: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        for t in transfers:
            token = t.get("token_canister", "")
            sender = t.get("from_addr", "")
            receiver = t.get("to_addr", "")
            if token and sender and receiver:
                sender_map[token][sender].add(receiver)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, senders in sender_map.items():
            for sender, receivers in senders.items():
                if len(receivers) < self.DISTRIBUTION_MIN_RECEIVERS:
                    continue

                sorted_receivers = sorted(receivers)
                token_name = KNOWN_TOKEN_LEDGERS.get(token, token[:16])

                for i in range(len(sorted_receivers)):
                    for j in range(i + 1, len(sorted_receivers)):
                        pair = (sorted_receivers[i], sorted_receivers[j])
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=0.40,
                                heuristic=self.name,
                                tx_id="",
                                chain=self.chain,
                                reasoning=(
                                    f"ICRC distribution: "
                                    f"{sender[:12]}.. sent "
                                    f"{token_name} to "
                                    f"{len(receivers)} principals "
                                    f"(possible exchange withdrawal "
                                    f"or airdrop)."
                                ),
                                metadata={
                                    "pattern": "distribution",
                                    "token_canister": token,
                                    "token_name": token_name,
                                    "distributor": sender,
                                    "recipient_count": len(receivers),
                                    "is_high_value": token
                                    in HIGH_VALUE_TOKENS,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _get_owner(tx: dict) -> str:
        """Extract the token owner from an APPROVE transaction."""
        inputs = tx.get("inputs", [])
        if inputs:
            return inputs[0].get("address", "")
        return ""

    @staticmethod
    def _get_spender(tx: dict) -> str:
        """Extract the approved spender from an APPROVE transaction.

        The spender is typically the output address or found in the
        operation metadata.
        """
        # Check operation-level metadata
        for op in tx.get("operations", []):
            if op.get("type") == "APPROVE":
                spender = op.get("metadata", {}).get("spender")
                if spender:
                    return spender
                # Spender may be in the account field of the APPROVE op
                account = op.get("account", "")
                if account:
                    return account

        # Fallback: first output address that differs from inputs
        inputs = tx.get("inputs", [])
        owner = inputs[0].get("address", "") if inputs else ""

        outputs = tx.get("outputs", [])
        for out in outputs:
            addr = out.get("address", "")
            if addr and addr != owner:
                return addr

        return ""

    @staticmethod
    def _get_token_canister(tx: dict) -> str:
        """Determine which token canister a transaction interacts with.

        Checks metadata for explicit canister_id, then falls back to
        the ICP Ledger canister as default for plain TRANSACTION ops.
        """
        metadata = tx.get("metadata", {})

        canister = metadata.get("canister_id", "")
        if canister:
            return canister

        canister = metadata.get("token_canister", "")
        if canister:
            return canister

        # Default to ICP Ledger for plain transfers
        return "ryjl3-tyaaa-aaaaa-aaaba-cai"

    @staticmethod
    def _get_timestamp(tx: dict) -> int:
        """Extract the timestamp from a transaction."""
        ts = tx.get("block_time", 0)
        if not ts:
            ts = tx.get("block_timestamp", 0)
        if not ts:
            ts = tx.get("timestamp", 0)
        if not ts:
            ts = tx.get("metadata", {}).get("timestamp", 0)
        return int(ts)

    @staticmethod
    def _normalize_timestamp_diff(diff: int) -> float:
        """Normalise a timestamp difference to seconds.

        ICP timestamps may be in nanoseconds, milliseconds, or seconds.
        """
        if diff > 1_000_000_000_000:
            return diff / 1_000_000_000
        elif diff > 1_000_000_000:
            return diff / 1_000
        return float(diff)

    @staticmethod
    def _values_similar(
        value_a: int, value_b: int, tolerance: float = 0.05
    ) -> bool:
        """Return True if two values are within *tolerance* (5%) of each
        other, accounting for possible fee deductions."""
        if value_a == 0 and value_b == 0:
            return True
        if value_a == 0 or value_b == 0:
            return False
        ratio = min(value_a, value_b) / max(value_a, value_b)
        return ratio >= (1.0 - tolerance)
