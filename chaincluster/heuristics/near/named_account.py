"""Named Account Hierarchy heuristic for NEAR Protocol.

Exploits NEAR's unique named account system where sub-accounts
(e.g. ``bot.alice.near``) can only be created by their parent
(``alice.near``).  This parent-child relationship is a strong
clustering signal since it proves an operational relationship.

Also detects shared registrar patterns (.near vs .tg suffix)
as a weaker signal that accounts may belong to the same person.

Confidence ranges:
    - Direct parent-child (CreateAccount): 0.85-0.95
    - Same custom sub-domain (e.g. *.mydapp.near): 0.70-0.80
    - Same registrar suffix: 0.40-0.60
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)


def _get_parent(account_id: str) -> Optional[str]:
    """Extract parent account from a named sub-account."""
    parts = account_id.split(".")
    if len(parts) <= 1:
        return None
    return ".".join(parts[1:])


def _get_registrar(account_id: str) -> Optional[str]:
    """Return top-level registrar suffix (e.g. 'near', 'tg')."""
    if re.match(r"^[0-9a-f]{64}$", account_id):
        return None
    parts = account_id.split(".")
    if len(parts) < 2:
        return None
    return parts[-1]


def _get_root_named_account(account_id: str) -> Optional[str]:
    """Return the root named account (e.g. alice.near from sub.alice.near)."""
    if re.match(r"^[0-9a-f]{64}$", account_id):
        return None
    parts = account_id.split(".")
    if len(parts) < 2:
        return None
    # root is the second-to-last + last (e.g. alice.near)
    return ".".join(parts[-2:])


def _is_implicit(account_id: str) -> bool:
    return bool(re.match(r"^[0-9a-f]{64}$", account_id))


# Well-known registrars that millions of users share
_COMMON_REGISTRARS = frozenset({"near", "tg", "testnet", "aurora"})

# Minimum depth for meaningful sub-account relationship
# depth 1 = alice.near (registered via near registrar)
# depth 2 = sub.alice.near (created by alice.near -- strong signal)
_MIN_SUBACCOUNT_DEPTH = 2


class NamedAccountHeuristic(BaseHeuristic):
    """Cluster NEAR addresses using the named account hierarchy.

    This heuristic leverages NEAR's unique account naming system:

    1. **Parent-child creation** (strongest signal): When a transaction
       contains a ``CreateAccount`` action, the signer (parent) created
       the receiver (child sub-account).  This almost always means the
       same entity controls both accounts.

    2. **Shared sub-domain** (strong signal): Accounts under the same
       custom namespace (e.g. ``hot.mydapp.near`` and ``cold.mydapp.near``)
       likely belong to the same operator.

    3. **Same registrar** (weak signal): Accounts sharing the same
       registrar (e.g. both ending in ``.near``) have a weak correlation
       since the registrar is public.

    4. **DeleteAccount beneficiary**: When an account is deleted and
       remaining funds go to a beneficiary, there is a strong
       ownership link.
    """

    # Confidence levels for different relationship types
    CONF_CREATE_ACCOUNT = 0.92
    CONF_DELETE_BENEFICIARY = 0.90
    CONF_ADD_KEY_FULL_ACCESS = 0.88
    CONF_SHARED_SUBDOMAIN = 0.75
    CONF_SAME_REGISTRAR = 0.45

    @property
    def name(self) -> str:
        return "near_named_account_hierarchy"

    @property
    def chain(self) -> str:
        return "near"

    @property
    def description(self) -> str:
        return (
            "Clusters NEAR addresses by exploiting the named account "
            "hierarchy: sub-account creation, shared namespaces, and "
            "registrar patterns."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single NEAR transaction for account hierarchy signals.

        Inspects actions for:
        - CreateAccount: parent created child sub-account
        - DeleteAccount: beneficiary relationship
        - AddKey with FullAccess: key sharing across accounts
        - Transfer between parent/child accounts
        """
        proposals: List[MergeProposal] = []

        if tx.get("status") != "success":
            return proposals

        signer = tx.get("signer_id", "")
        receiver = tx.get("receiver_id", "")
        txid = tx.get("txid", "")
        actions = tx.get("actions", [])

        if not signer or not receiver or signer == receiver:
            return proposals

        for action in actions:
            action_type = action.get("type", "")

            # --- CreateAccount: parent created child ---
            if action_type == "CreateAccount":
                parent = _get_parent(receiver)
                if parent and parent == signer:
                    proposals.append(MergeProposal(
                        address_a=signer,
                        address_b=receiver,
                        confidence=self.CONF_CREATE_ACCOUNT,
                        heuristic=self.name,
                        tx_id=txid,
                        chain=self.chain,
                        reasoning=(
                            f"Account {signer} created sub-account "
                            f"{receiver} via CreateAccount action. "
                            f"Parent-child relationship is a strong "
                            f"ownership signal on NEAR."
                        ),
                        metadata={
                            "relationship": "parent_child_creation",
                            "parent": signer,
                            "child": receiver,
                        },
                    ))

            # --- DeleteAccount: beneficiary ---
            elif action_type == "DeleteAccount":
                beneficiary = action.get("beneficiary_id", "")
                if beneficiary and beneficiary != signer:
                    proposals.append(MergeProposal(
                        address_a=signer,
                        address_b=beneficiary,
                        confidence=self.CONF_DELETE_BENEFICIARY,
                        heuristic=self.name,
                        tx_id=txid,
                        chain=self.chain,
                        reasoning=(
                            f"Account {receiver} deleted with "
                            f"beneficiary {beneficiary}, indicating "
                            f"same-entity ownership."
                        ),
                        metadata={
                            "relationship": "delete_beneficiary",
                            "deleted_account": receiver,
                            "beneficiary": beneficiary,
                        },
                    ))

            # --- AddKey with FullAccess: shared control ---
            elif action_type == "AddKey":
                access_key = action.get("access_key", {})
                permission = access_key.get("permission", "")
                if permission == "FullAccess" and signer != receiver:
                    proposals.append(MergeProposal(
                        address_a=signer,
                        address_b=receiver,
                        confidence=self.CONF_ADD_KEY_FULL_ACCESS,
                        heuristic=self.name,
                        tx_id=txid,
                        chain=self.chain,
                        reasoning=(
                            f"Account {signer} added a FullAccess key "
                            f"to {receiver}, indicating shared control."
                        ),
                        metadata={
                            "relationship": "full_access_key_added",
                            "public_key": action.get("public_key", ""),
                        },
                    ))

        # --- Check implicit parent-child in Transfer ---
        if not proposals and not _is_implicit(signer) and not _is_implicit(receiver):
            parent_of_receiver = _get_parent(receiver)
            parent_of_signer = _get_parent(signer)

            if parent_of_receiver == signer:
                proposals.append(MergeProposal(
                    address_a=signer,
                    address_b=receiver,
                    confidence=self.CONF_SHARED_SUBDOMAIN,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Transfer from parent {signer} to child "
                        f"sub-account {receiver}."
                    ),
                    metadata={"relationship": "parent_child_transfer"},
                ))
            elif parent_of_signer == receiver:
                proposals.append(MergeProposal(
                    address_a=signer,
                    address_b=receiver,
                    confidence=self.CONF_SHARED_SUBDOMAIN,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Transfer from child {signer} to parent {receiver}."
                    ),
                    metadata={"relationship": "child_parent_transfer"},
                ))
            elif (parent_of_signer and parent_of_receiver
                  and parent_of_signer == parent_of_receiver):
                # Siblings under the same parent
                proposals.append(MergeProposal(
                    address_a=signer,
                    address_b=receiver,
                    confidence=self.CONF_SHARED_SUBDOMAIN,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Sibling accounts {signer} and {receiver} "
                        f"share parent {parent_of_signer}."
                    ),
                    metadata={
                        "relationship": "sibling_accounts",
                        "shared_parent": parent_of_signer,
                    },
                ))

        return proposals

    def analyze_account_set(
        self, accounts: List[str]
    ) -> List[MergeProposal]:
        """Analyze a set of accounts for structural naming relationships.

        This is a batch analysis that does not require transaction data --
        it works purely from the account names themselves.
        """
        proposals: List[MergeProposal] = []
        seen: Set[Tuple[str, str]] = set()

        # Group by root named account
        root_groups: Dict[str, List[str]] = defaultdict(list)
        registrar_groups: Dict[str, List[str]] = defaultdict(list)

        for account in accounts:
            if _is_implicit(account):
                continue
            root = _get_root_named_account(account)
            if root:
                root_groups[root].append(account)
            registrar = _get_registrar(account)
            if registrar:
                registrar_groups[registrar].append(account)

        # Shared root domain (e.g. both under alice.near)
        for root, group in root_groups.items():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    pair = tuple(sorted([a, b]))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    proposals.append(MergeProposal(
                        address_a=a, address_b=b,
                        confidence=self.CONF_SHARED_SUBDOMAIN,
                        heuristic=self.name, tx_id="", chain=self.chain,
                        reasoning=(
                            f"Accounts {a} and {b} share root "
                            f"domain {root}."
                        ),
                        metadata={"relationship": "shared_root", "root": root},
                    ))

        # Same non-common registrar (weaker signal)
        for registrar, group in registrar_groups.items():
            if registrar in _COMMON_REGISTRARS:
                continue
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    pair = tuple(sorted([a, b]))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    proposals.append(MergeProposal(
                        address_a=a, address_b=b,
                        confidence=self.CONF_SAME_REGISTRAR,
                        heuristic=self.name, tx_id="", chain=self.chain,
                        reasoning=(
                            f"Accounts {a} and {b} use uncommon "
                            f"registrar .{registrar}."
                        ),
                        metadata={
                            "relationship": "shared_registrar",
                            "registrar": registrar,
                        },
                    ))

        return proposals
