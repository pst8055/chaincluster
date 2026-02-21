"""Identity linking clustering heuristic for Polkadot.

Polkadot has a built-in *Identity* pallet that allows accounts to
register on-chain identity information and create hierarchical
sub-identity relationships.  This is one of the strongest native
clustering signals available on any blockchain because:

1. **Sub-identities (set_subs)** -- When an account calls
   ``Identity.set_subs``, it explicitly declares that the listed
   sub-accounts belong to the same entity.  This is a cryptographic
   attestation of common ownership and provides near-certainty
   (confidence 0.95).

2. **Identity field matching** -- Accounts that register identities
   with matching or related fields (display name, email, twitter,
   website) are likely controlled by the same entity or organisation.
   Cross-referencing these fields provides moderate-to-high confidence.

3. **Registrar judgements** -- Polkadot has on-chain registrars that
   verify identities.  Verified identities with matching details
   provide stronger linking signals.

4. **Parent-child relationships** -- Sub-accounts have a ``parent``
   reference in their identity, creating an explicit ownership tree.

Confidence levels
-----------------
- Sub-identity declaration (set_subs):                0.95
- Parent-child relationship:                          0.90
- Same verified email or twitter across accounts:     0.75 - 0.80
- Same display name + web field:                      0.65 - 0.70
- Same display name only:                             0.60
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Identity pallet call functions
IDENTITY_SET_SUBS = "set_subs"
IDENTITY_SET_IDENTITY = "set_identity"
IDENTITY_CLEAR_IDENTITY = "clear_identity"
IDENTITY_PROVIDE_JUDGEMENT = "provide_judgement"

# Confidence parameters
SUB_IDENTITY_CONFIDENCE = 0.95
PARENT_CHILD_CONFIDENCE = 0.90
VERIFIED_FIELD_MATCH_CONFIDENCE = 0.80
EMAIL_MATCH_CONFIDENCE = 0.75
TWITTER_MATCH_CONFIDENCE = 0.75
DISPLAY_WEB_MATCH_CONFIDENCE = 0.65
DISPLAY_ONLY_CONFIDENCE = 0.60
VERIFICATION_BONUS = 0.05
MAX_CONFIDENCE = 0.95

# Fields to compare for identity matching
MATCHABLE_FIELDS = ["display", "email", "twitter", "web", "legal", "riot"]

# Minimum display name length to be considered distinctive
MIN_DISPLAY_NAME_LENGTH = 4

# Generic display names that are too common to be distinctive
GENERIC_DISPLAY_NAMES: Set[str] = {
    "anonymous", "unknown", "test", "user", "account",
    "wallet", "staker", "nominator", "validator",
}


class IdentityLinkingHeuristic(BaseHeuristic):
    """Cluster Polkadot addresses using on-chain identity registrations.

    Examines Identity pallet data (set_identity, set_subs, registrar
    judgements) to identify accounts that:
    - Are explicitly linked via sub-identity declarations
    - Share verified identity fields (email, twitter, website)
    - Have matching display names and other identity attributes

    Parameters
    ----------
    generic_names : set, optional
        Override the default set of generic display names to ignore.
    """

    def __init__(
        self,
        generic_names: Set[str] | None = None,
    ) -> None:
        self._generic_names = generic_names or GENERIC_DISPLAY_NAMES

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "polkadot_identity_linking"

    @property
    def chain(self) -> str:
        return "polkadot"

    @property
    def description(self) -> str:
        return (
            "Clusters Polkadot addresses using on-chain identity "
            "registrations, including sub-identity declarations and "
            "matching identity fields (email, twitter, display name)."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Polkadot extrinsic for identity signals.

        Detects sub-identity declarations from Identity.set_subs calls.
        """
        proposals: List[MergeProposal] = []

        if not tx.get("success", True):
            return proposals

        call_module = tx.get("call_module", "")
        call_function = tx.get("call_function", "")
        sender = tx.get("sender", "")

        if not sender:
            return proposals

        # Detect sub-identity declarations
        if call_module == "Identity" and call_function == IDENTITY_SET_SUBS:
            params = tx.get("params", [])
            sub_accounts = []

            for param in params:
                if isinstance(param, dict):
                    param_name = param.get("name", "")
                    if param_name == "subs":
                        raw_subs = param.get("value", [])
                        if isinstance(raw_subs, list):
                            for sub_entry in raw_subs:
                                sub_addr = ""
                                sub_name = ""
                                if isinstance(sub_entry, list) and len(sub_entry) >= 1:
                                    sub_addr = sub_entry[0]
                                    if len(sub_entry) >= 2:
                                        sub_name = str(sub_entry[1])
                                elif isinstance(sub_entry, dict):
                                    sub_addr = sub_entry.get("Id", sub_entry.get("id", ""))
                                    sub_name = sub_entry.get("name", sub_entry.get("display", ""))
                                elif isinstance(sub_entry, str):
                                    sub_addr = sub_entry

                                if isinstance(sub_addr, dict):
                                    sub_addr = sub_addr.get("Id", sub_addr.get("id", ""))

                                if sub_addr and sub_addr != sender:
                                    sub_accounts.append({
                                        "address": sub_addr,
                                        "name": sub_name,
                                    })

            # Generate proposals for each sub-account
            for sub in sub_accounts:
                proposals.append(MergeProposal(
                    address_a=sender,
                    address_b=sub["address"],
                    confidence=SUB_IDENTITY_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=tx.get("txid", ""),
                    chain=self.chain,
                    reasoning=(
                        f"Account {sender[:16]}... declared "
                        f"{sub['address'][:16]}... as a sub-identity "
                        f"{'(' + sub['name'] + ') ' if sub['name'] else ''}"
                        f"via Identity.set_subs. Sub-identity declarations "
                        f"are explicit on-chain attestations of common "
                        f"ownership."
                    ),
                    metadata={
                        "pattern": "sub_identity_declaration",
                        "parent": sender,
                        "sub_account": sub["address"],
                        "sub_name": sub["name"],
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Polkadot extrinsics for identity patterns.

        Collects identity registrations and compares fields across
        accounts to find matching identity attributes.
        """
        proposals: List[MergeProposal] = []

        # Collect single-tx proposals (sub-identity declarations)
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # identity_map: address -> identity fields dict
        identity_map: Dict[str, dict] = {}

        for tx in txs:
            if not tx.get("success", True):
                continue

            call_module = tx.get("call_module", "")
            call_function = tx.get("call_function", "")
            sender = tx.get("sender", "")

            if not sender:
                continue

            if call_module == "Identity" and call_function == IDENTITY_SET_IDENTITY:
                identity = self._extract_identity_fields(tx.get("params", []))
                if identity:
                    identity_map[sender] = identity

        # Cross-reference identity fields
        proposals.extend(self._find_identity_matches(identity_map))

        return proposals

    # ------------------------------------------------------------------ #
    # Pre-fetched identity data analysis
    # ------------------------------------------------------------------ #

    def analyze_identity_data(
        self,
        identity_data: Dict[str, dict],
    ) -> List[MergeProposal]:
        """Analyze pre-fetched identity data for cross-references.

        Parameters
        ----------
        identity_data:
            Mapping of address -> identity dict with fields like
            display, email, twitter, web, legal, judgements, sub_accounts.
        """
        proposals: List[MergeProposal] = []

        # Process sub-accounts from pre-fetched data
        for addr, identity in identity_data.items():
            sub_accounts = identity.get("sub_accounts", [])
            for sub in sub_accounts:
                sub_addr = sub if isinstance(sub, str) else sub.get("address", "")
                sub_name = "" if isinstance(sub, str) else sub.get("display", "")
                if sub_addr and sub_addr != addr:
                    proposals.append(MergeProposal(
                        address_a=addr,
                        address_b=sub_addr,
                        confidence=SUB_IDENTITY_CONFIDENCE,
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            f"Account {addr[:16]}... has declared "
                            f"{sub_addr[:16]}... as a sub-identity"
                            f"{' (' + sub_name + ')' if sub_name else ''}. "
                            f"On-chain sub-identity attestation."
                        ),
                        metadata={
                            "pattern": "sub_identity_from_data",
                            "parent": addr,
                            "sub_account": sub_addr,
                            "sub_name": sub_name,
                        },
                    ))

            # Parent links
            parent_addr = identity.get("parent_address", "")
            if parent_addr and parent_addr != addr:
                proposals.append(MergeProposal(
                    address_a=addr,
                    address_b=parent_addr,
                    confidence=PARENT_CHILD_CONFIDENCE,
                    heuristic=self.name,
                    tx_id="",
                    chain=self.chain,
                    reasoning=(
                        f"Account {addr[:16]}... is a sub-account of "
                        f"parent {parent_addr[:16]}... "
                        f"Parent-child identity relationship."
                    ),
                    metadata={
                        "pattern": "parent_child_identity",
                        "parent": parent_addr,
                        "child": addr,
                    },
                ))

        # Cross-reference identity fields
        proposals.extend(self._find_identity_matches(identity_data))

        return proposals

    # ------------------------------------------------------------------ #
    # Core detection logic
    # ------------------------------------------------------------------ #

    def _extract_identity_fields(self, params: list) -> dict:
        """Extract identity fields from Identity.set_identity params."""
        identity = {}

        for param in params:
            if not isinstance(param, dict):
                continue
            param_name = param.get("name", "")
            if param_name == "info":
                info = param.get("value", {})
                if isinstance(info, dict):
                    for field in MATCHABLE_FIELDS:
                        raw = info.get(field, {})
                        if isinstance(raw, dict):
                            # Identity fields use Raw/None/etc. encoding
                            value = raw.get("Raw", raw.get("raw", ""))
                        elif isinstance(raw, str):
                            value = raw
                        else:
                            value = ""
                        if value:
                            identity[field] = value.strip()

        return identity

    def _find_identity_matches(
        self,
        identity_map: Dict[str, dict],
    ) -> List[MergeProposal]:
        """Compare identity fields across accounts to find matches."""
        proposals: List[MergeProposal] = []

        # Build field -> addresses index
        field_index: Dict[Tuple[str, str], List[str]] = defaultdict(list)

        for addr, identity in identity_map.items():
            for field in MATCHABLE_FIELDS:
                value = identity.get(field, "")
                if not value:
                    continue
                # Normalise for comparison
                normalised = value.strip().lower()

                # Skip generic display names
                if field == "display":
                    if (len(normalised) < MIN_DISPLAY_NAME_LENGTH
                            or normalised in self._generic_names):
                        continue

                field_index[(field, normalised)].append(addr)

        # Generate proposals from shared field values
        seen_pairs: Set[Tuple[str, str]] = set()

        for (field, value), addresses in field_index.items():
            if len(addresses) < 2:
                continue

            # Determine confidence based on field type
            is_verified = False  # Would need registrar data to confirm

            if field == "email":
                base_confidence = EMAIL_MATCH_CONFIDENCE
            elif field == "twitter":
                base_confidence = TWITTER_MATCH_CONFIDENCE
            elif field in ("display", "legal"):
                # Check if they also share web or other fields
                base_confidence = DISPLAY_ONLY_CONFIDENCE
            elif field == "web":
                base_confidence = DISPLAY_WEB_MATCH_CONFIDENCE
            else:
                base_confidence = DISPLAY_ONLY_CONFIDENCE

            for i in range(len(addresses)):
                for j in range(i + 1, len(addresses)):
                    addr_a = addresses[i]
                    addr_b = addresses[j]

                    pair = (min(addr_a, addr_b), max(addr_a, addr_b))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # Check for additional shared fields
                    id_a = identity_map.get(addr_a, {})
                    id_b = identity_map.get(addr_b, {})
                    shared_fields = []
                    for f in MATCHABLE_FIELDS:
                        va = id_a.get(f, "").strip().lower()
                        vb = id_b.get(f, "").strip().lower()
                        if va and vb and va == vb:
                            shared_fields.append(f)

                    confidence = base_confidence
                    if len(shared_fields) >= 2:
                        confidence = min(
                            MAX_CONFIDENCE,
                            confidence + 0.05 * (len(shared_fields) - 1),
                        )

                    proposals.append(MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=round(confidence, 3),
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            f"Accounts share on-chain identity field(s): "
                            f"{', '.join(shared_fields)}. "
                            f"Primary match: {field}=\'{value[:32]}\'"
                            f"{'...' if len(value) > 32 else ''}. "
                            f"Matching identity registrations suggest "
                            f"common ownership."
                        ),
                        metadata={
                            "pattern": "identity_field_match",
                            "primary_field": field,
                            "primary_value": value,
                            "shared_fields": shared_fields,
                            "shared_field_count": len(shared_fields),
                        },
                    ))

        return proposals
