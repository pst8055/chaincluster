"""Privacy-enhancing technology detection for blockchain analysis.

This module detects usage of CoinJoin, Tornado Cash, mixers, and other
privacy tools.  Identifying these patterns is essential for:

- Adjusting clustering confidence (CoinJoin breaks common-input-ownership).
- Flagging addresses that employ deliberate obfuscation.
- Assessing the deanonymisation risk for a given address or entity.
"""

from typing import Dict, List, Optional


# Known Tornado Cash pool contract addresses (Ethereum mainnet)
TORNADO_CONTRACTS: Dict[str, str] = {
    "0x12D66f87A04A9E220743712cE6d9bB1B5616B8Fc": "0.1 ETH",
    "0x47CE0C6eD5B0Ce3d3A51fdb1C52DC66a7c3c2936": "1 ETH",
    "0x910Cbd523D972eb0a6f4cAe4618aD62622b39DbF": "10 ETH",
    "0xA160cdAB225685dA1d56aa342Ad8841c3b53f291": "100 ETH",
}

# Lowercase lookup for case-insensitive matching
_TORNADO_LOOKUP: Dict[str, str] = {
    addr.lower(): pool for addr, pool in TORNADO_CONTRACTS.items()
}

# Known mixer service addresses (illustrative subset)
KNOWN_MIXER_ADDRESSES: Dict[str, str] = {
    "0x0000000000000000000000000000000000000000": "Placeholder Mixer",
}

# Common CoinJoin denominations (BTC, in satoshis)
COINJOIN_DENOMINATIONS = [
    100_000,       # 0.001 BTC
    1_000_000,     # 0.01 BTC
    5_000_000,     # 0.05 BTC
    10_000_000,    # 0.1 BTC
    50_000_000,    # 0.5 BTC
    100_000_000,   # 1.0 BTC
]


class PrivacyDetector:
    """Detect usage of privacy-enhancing technologies on-chain."""

    def detect_coinjoin_usage(self, txs: list) -> list:
        """Flag CoinJoin transactions in *txs*.

        CoinJoin characteristics:
        - Multiple inputs from distinct addresses.
        - Multiple outputs of equal (or near-equal) denomination.
        - More than 2 participants.

        Returns
        -------
        list[dict]
            Each entry: ``{txid, coinjoin_type, confidence, participants_estimate}``.
        """
        results = []
        for tx in txs:
            txid = tx.get("txid", "")
            vout = tx.get("vout", [])
            vin = tx.get("vin", [])

            if len(vin) < 3 or len(vout) < 3:
                continue

            # Count output values to find equal-denomination groups
            value_counts: Dict[int, int] = {}
            for out in vout:
                val = out.get("value", 0)
                value_counts[val] = value_counts.get(val, 0) + 1

            # Find the largest group of equal-value outputs
            max_count = max(value_counts.values()) if value_counts else 0
            if max_count < 3:
                continue

            # Determine CoinJoin type
            dominant_value = max(value_counts, key=value_counts.get)
            coinjoin_type = "unknown"
            if dominant_value in COINJOIN_DENOMINATIONS:
                coinjoin_type = "standard_denomination"
            elif max_count >= 5:
                coinjoin_type = "wasabi_like"
            else:
                coinjoin_type = "generic"

            # Extract unique input addresses
            input_addrs = set()
            for inp in vin:
                prevout = inp.get("prevout", {})
                addr = prevout.get("scriptpubkey_address") or inp.get("address")
                if addr:
                    input_addrs.add(addr)

            participants = max(max_count, len(input_addrs))
            confidence = min(0.90, 0.50 + 0.05 * max_count)

            results.append({
                "txid": txid,
                "coinjoin_type": coinjoin_type,
                "confidence": round(confidence, 3),
                "participants_estimate": participants,
            })

        return results

    def detect_tornado_cash(self, txs: list) -> list:
        """Check for interactions with known Tornado Cash contracts.

        Returns
        -------
        list[dict]
            Each entry: ``{txid, pool_size, direction}``.
        """
        results = []
        for tx in txs:
            txid = tx.get("hash", tx.get("txid", ""))
            to_addr = (tx.get("to") or "").lower()
            from_addr = (tx.get("from") or "").lower()

            # Deposit: user sends to Tornado contract
            if to_addr in _TORNADO_LOOKUP:
                results.append({
                    "txid": txid,
                    "pool_size": _TORNADO_LOOKUP[to_addr],
                    "direction": "deposit",
                })

            # Withdrawal: Tornado contract sends to user
            if from_addr in _TORNADO_LOOKUP:
                results.append({
                    "txid": txid,
                    "pool_size": _TORNADO_LOOKUP[from_addr],
                    "direction": "withdrawal",
                })

        return results

    def detect_mixer_usage(self, txs: list, chain: str) -> list:
        """General mixer detection across chains.

        Looks for:
        - Fixed denomination transactions (common mixer pattern).
        - Delayed outputs (time-locked transactions).
        - Interactions with known mixer addresses.

        Returns
        -------
        list[dict]
            Each entry: ``{txid, mixer_indicator, details}``.
        """
        results = []
        for tx in txs:
            txid = tx.get("txid", tx.get("hash", ""))
            indicators = []

            # Check for known mixer address interaction
            to_addr = (tx.get("to") or "").lower()
            from_addr = (tx.get("from") or "").lower()
            for mixer_addr, mixer_name in KNOWN_MIXER_ADDRESSES.items():
                if to_addr == mixer_addr.lower() or from_addr == mixer_addr.lower():
                    indicators.append(f"known_mixer:{mixer_name}")

            # Check for fixed-denomination outputs (Bitcoin)
            if chain == "bitcoin":
                for vout in tx.get("vout", []):
                    val = vout.get("value", 0)
                    if val in COINJOIN_DENOMINATIONS:
                        indicators.append(f"fixed_denomination:{val}")
                        break

            # Check for time-locked outputs
            locktime = tx.get("locktime", 0)
            if locktime > 0:
                indicators.append(f"timelock:{locktime}")

            # Check for Tornado Cash (Ethereum)
            if chain == "ethereum":
                if to_addr in _TORNADO_LOOKUP:
                    indicators.append(f"tornado_cash:{_TORNADO_LOOKUP[to_addr]}")

            if indicators:
                results.append({
                    "txid": txid,
                    "mixer_indicator": indicators[0].split(":")[0],
                    "details": indicators,
                })

        return results

    def calculate_privacy_score(self, address: str, txs: list) -> dict:
        """Score 0-100 for how much privacy technology an address uses.

        Factors considered:
        - CoinJoin usage (positive for privacy).
        - Mixer usage (positive for privacy).
        - Address reuse (negative for privacy).
        - UTXO management (consolidation patterns reduce privacy).

        Returns
        -------
        dict
            ``{score, factors}``.
        """
        coinjoin_txs = self.detect_coinjoin_usage(txs)
        uses_coinjoin = len(coinjoin_txs) > 0

        # Check for mixer usage (try both chains)
        mixer_btc = self.detect_mixer_usage(txs, "bitcoin")
        mixer_eth = self.detect_mixer_usage(txs, "ethereum")
        uses_mixer = len(mixer_btc) > 0 or len(mixer_eth) > 0

        # Count address reuse (how many times this address appears as input)
        address_reuse_count = 0
        for tx in txs:
            for vin in tx.get("vin", []):
                prevout = vin.get("prevout", {})
                addr = prevout.get("scriptpubkey_address") or vin.get("address")
                if addr == address:
                    address_reuse_count += 1
            # Ethereum: check from field
            if tx.get("from", "").lower() == address.lower():
                address_reuse_count += 1

        # Check UTXO consolidation (many-input txs reduce privacy)
        consolidation_count = 0
        for tx in txs:
            vin = tx.get("vin", [])
            vout = tx.get("vout", [])
            if len(vin) >= 5 and len(vout) <= 2:
                consolidation_count += 1

        # Calculate score
        score = 50  # baseline
        if uses_coinjoin:
            score += 20
        if uses_mixer:
            score += 20
        if address_reuse_count > 10:
            score -= 25
        elif address_reuse_count > 5:
            score -= 15
        elif address_reuse_count > 2:
            score -= 5
        if consolidation_count > 0:
            score -= 10

        score = max(0, min(100, score))

        return {
            "score": score,
            "factors": {
                "coinjoin": uses_coinjoin,
                "mixer": uses_mixer,
                "address_reuse_count": address_reuse_count,
                "consolidation_transactions": consolidation_count,
                "coinjoin_tx_count": len(coinjoin_txs),
                "mixer_tx_count": len(mixer_btc) + len(mixer_eth),
            },
        }

    @staticmethod
    def get_deanonymization_risk(privacy_score: dict) -> str:
        """Assess deanonymisation risk based on the privacy score.

        Parameters
        ----------
        privacy_score : dict
            Output of :meth:`calculate_privacy_score`.

        Returns
        -------
        str
            Risk level: ``"HIGH"``, ``"MEDIUM"``, or ``"LOW"``.
        """
        score = privacy_score.get("score", 50)

        if score <= 30:
            return "HIGH"
        elif score <= 60:
            return "MEDIUM"
        else:
            return "LOW"
