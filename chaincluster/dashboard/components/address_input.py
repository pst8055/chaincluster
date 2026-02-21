"""Address / transaction input with chain-aware validation."""

import re

import streamlit as st

from chaincluster.config import SUPPORTED_CHAINS


# Basic address format patterns per model type
_PATTERNS = {
    "utxo": re.compile(r"^[13][a-km-zA-HJ-NP-Z1-9]{25,34}$|^bc1[a-zA-HJ-NP-Z0-9]{25,90}$|^[LMD3][a-km-zA-HJ-NP-Z1-9]{25,34}$"),
    "evm": re.compile(r"^0x[0-9a-fA-F]{40}$"),
    "solana": re.compile(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$"),
    "tron": re.compile(r"^T[1-9A-HJ-NP-Za-km-z]{33}$"),
    "xrp": re.compile(r"^r[0-9a-zA-Z]{24,34}$"),
}


def _looks_valid(address: str, chain_id: str) -> bool:
    """Quick client-side plausibility check (not cryptographic validation)."""
    model = SUPPORTED_CHAINS.get(chain_id, {}).get("model", "")
    pattern = _PATTERNS.get(model)
    if pattern:
        return bool(pattern.match(address))
    # For chains without a pattern, accept any non-empty string
    return len(address) >= 10


def address_input(
    key: str = "addr_input",
    label: str = "Address",
    help_text: str = "Enter a wallet address to analyze",
) -> str:
    """Render an address text input and return the current value."""
    return st.text_input(label, key=key, help=help_text, placeholder="Paste address here...")


def chain_selector(key: str = "chain_sel") -> str:
    """Render a chain dropdown and return the selected chain_id."""
    options = list(SUPPORTED_CHAINS.keys())
    labels = [SUPPORTED_CHAINS[c]["display"] for c in options]
    idx = st.selectbox("Chain", labels, key=key)
    return options[labels.index(idx)] if idx else options[0]


def validated_address_input(
    chain_id: str,
    key: str = "validated_addr",
) -> str | None:
    """Address input that shows a warning if the format looks wrong.

    Returns the address string (even if invalid) so the caller can decide
    whether to proceed.
    """
    addr = address_input(key=key)
    if addr and not _looks_valid(addr, chain_id):
        st.warning("Address format looks unusual for this chain — double-check before proceeding.")
    return addr if addr else None
