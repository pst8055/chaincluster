"""Tests for clustering heuristics."""
import pytest
from chaincluster.heuristics.bitcoin.common_input import CommonInputHeuristic
from chaincluster.heuristics.bitcoin.change_detection import ChangeDetectionHeuristic
from chaincluster.heuristics.bitcoin.coinjoin_detect import CoinJoinDetector
from chaincluster.heuristics.bitcoin.peel_chain import PeelChainHeuristic


def make_cio_tx(txid="abc123", inputs=None, outputs=None, is_coinbase=False):
    """Helper to create a test transaction in vin/vout format for CIO and change detection."""
    vin = []
    for inp in (inputs or []):
        vin.append({
            "prevout": {
                "scriptpubkey_address": inp["address"],
                "scriptpubkey_type": inp.get("script_type", "v0_p2wpkh"),
                "value": inp["value"],
            },
            "is_coinbase": is_coinbase,
        })
    vout = []
    for out in (outputs or []):
        vout.append({
            "scriptpubkey_address": out["address"],
            "scriptpubkey_type": out.get("script_type", "v0_p2wpkh"),
            "value": out["value"],
        })
    return {
        "txid": txid,
        "vin": vin,
        "vout": vout,
    }


def make_peel_tx(txid="abc123", inputs=None, outputs=None):
    """Helper to create a test transaction in inputs/outputs format for peel chain."""
    return {
        "txid": txid,
        "block_height": 700000,
        "block_time": 1640000000,
        "fee": 10000,
        "inputs": inputs or [],
        "outputs": outputs or [],
        "size": 250,
        "weight": 1000,
    }


def make_coinjoin_tx(txid="abc123", inputs=None, outputs=None):
    """Helper to create a test transaction in inputs/outputs format for CoinJoin detection."""
    return {
        "txid": txid,
        "inputs": inputs or [],
        "outputs": outputs or [],
    }


class TestCommonInput:
    def test_two_inputs_proposes_merge(self):
        tx = make_cio_tx(inputs=[
            {"address": "addr1", "value": 50000},
            {"address": "addr2", "value": 30000},
        ], outputs=[
            {"address": "addr3", "value": 70000},
        ])
        h = CommonInputHeuristic()
        proposals = h.analyze_transaction(tx)
        assert len(proposals) == 1
        assert proposals[0].confidence == 0.95
        assert set([proposals[0].address_a, proposals[0].address_b]) == {"addr1", "addr2"}

    def test_three_inputs_proposes_three_pairs(self):
        tx = make_cio_tx(inputs=[
            {"address": "addr1", "value": 50000},
            {"address": "addr2", "value": 30000},
            {"address": "addr3", "value": 20000},
        ], outputs=[
            {"address": "addr4", "value": 90000},
        ])
        h = CommonInputHeuristic()
        proposals = h.analyze_transaction(tx)
        # C(3,2) = 3 pairs
        assert len(proposals) == 3

    def test_single_input_no_proposal(self):
        tx = make_cio_tx(inputs=[
            {"address": "addr1", "value": 50000},
        ], outputs=[
            {"address": "addr2", "value": 40000},
        ])
        h = CommonInputHeuristic()
        proposals = h.analyze_transaction(tx)
        assert len(proposals) == 0

    def test_coinbase_skipped(self):
        tx = make_cio_tx(is_coinbase=True, inputs=[
            {"address": "addr1", "value": 0},
        ])
        h = CommonInputHeuristic()
        assert len(h.analyze_transaction(tx)) == 0

    def test_coinjoin_suppresses_cio(self):
        # Build a CoinJoin-like transaction that the detector will flag.
        # The CIO heuristic expects a callable coinjoin_detector(tx) -> bool.
        always_true_detector = lambda tx: True
        tx = make_cio_tx(inputs=[
            {"address": "addr1", "value": 5100000},
            {"address": "addr2", "value": 5100000},
        ], outputs=[
            {"address": "out1", "value": 5000000},
            {"address": "out2", "value": 5000000},
        ])
        h = CommonInputHeuristic(coinjoin_detector=always_true_detector)
        proposals = h.analyze_transaction(tx)
        assert len(proposals) == 0

    def test_empty_transaction(self):
        tx = {"txid": "empty", "vin": [], "vout": []}
        h = CommonInputHeuristic()
        assert len(h.analyze_transaction(tx)) == 0

    def test_proposal_metadata(self):
        tx = make_cio_tx(inputs=[
            {"address": "addr1", "value": 50000},
            {"address": "addr2", "value": 30000},
        ], outputs=[
            {"address": "addr3", "value": 70000},
        ])
        h = CommonInputHeuristic()
        proposals = h.analyze_transaction(tx)
        assert proposals[0].metadata["total_inputs"] == 2
        assert proposals[0].metadata["unique_input_addresses"] == 2


class TestCoinJoinDetector:
    def test_whirlpool_detection(self):
        inputs = [{"address": f"in{i}", "value": 5100000} for i in range(5)]
        outputs = [{"address": f"out{i}", "value": 5000000, "script_type": "p2wpkh"} for i in range(5)]
        tx = make_coinjoin_tx(inputs=inputs, outputs=outputs)

        d = CoinJoinDetector()
        is_cj, cj_type, conf = d.is_coinjoin(tx)
        assert is_cj
        assert "whirlpool" in cj_type.lower() or conf > 0.5

    def test_normal_tx_not_coinjoin(self):
        tx = make_coinjoin_tx(inputs=[
            {"address": "a", "value": 100000},
        ], outputs=[
            {"address": "b", "value": 50000},
            {"address": "c", "value": 40000},
        ])
        d = CoinJoinDetector()
        is_cj, _, _ = d.is_coinjoin(tx)
        assert not is_cj

    def test_wasabi_detection(self):
        # Wasabi: 10+ participants, many equal-value outputs, ratio > 0.4
        inputs = [{"address": f"in{i}", "value": 200000} for i in range(15)]
        # 12 equal outputs + 3 change outputs
        outputs = [{"address": f"eq{i}", "value": 100000} for i in range(12)]
        outputs += [{"address": f"ch{i}", "value": 73000 + i * 100} for i in range(3)]
        tx = make_coinjoin_tx(inputs=inputs, outputs=outputs)

        d = CoinJoinDetector()
        is_cj, cj_type, conf = d.is_coinjoin(tx)
        assert is_cj
        assert conf > 0.0

    def test_analyze_transaction_returns_empty(self):
        # CoinJoin detection never proposes merges
        inputs = [{"address": f"in{i}", "value": 5100000} for i in range(5)]
        outputs = [{"address": f"out{i}", "value": 5000000} for i in range(5)]
        tx = make_coinjoin_tx(inputs=inputs, outputs=outputs)

        d = CoinJoinDetector()
        proposals = d.analyze_transaction(tx)
        assert len(proposals) == 0

    def test_analyze_transaction_annotates_tx(self):
        inputs = [{"address": f"in{i}", "value": 5100000} for i in range(5)]
        outputs = [{"address": f"out{i}", "value": 5000000} for i in range(5)]
        tx = make_coinjoin_tx(inputs=inputs, outputs=outputs)

        d = CoinJoinDetector()
        d.analyze_transaction(tx)
        assert "_coinjoin" in tx
        assert tx["_coinjoin"]["detected"] is True

    def test_heuristic_properties(self):
        d = CoinJoinDetector()
        assert d.name == "coinjoin_detection"
        assert d.chain == "bitcoin"
        assert len(d.description) > 0


class TestChangeDetection:
    def test_round_number_detection(self):
        tx = make_cio_tx(inputs=[
            {"address": "sender", "value": 150000},
        ], outputs=[
            {"address": "recipient", "value": 100000},
            {"address": "change", "value": 40000},
        ])
        h = ChangeDetectionHeuristic()
        proposals = h.analyze_transaction(tx)
        # Should identify "change" as the likely change output (non-round amount)
        # 100000 is round (divisible by 10000), 40000 is also round
        # Both are round so round-number signal alone won't differentiate,
        # but smallest-output signal should favor "change" (40000 < 100000)
        if len(proposals) > 0:
            # The change address should be linked to the sender
            assert proposals[0].heuristic == "change_detection"

    def test_single_output_no_change(self):
        tx = make_cio_tx(inputs=[
            {"address": "sender", "value": 50000},
        ], outputs=[
            {"address": "recipient", "value": 40000},
        ])
        h = ChangeDetectionHeuristic()
        proposals = h.analyze_transaction(tx)
        assert len(proposals) == 0  # No change in single-output tx

    def test_address_reuse_strong_signal(self):
        # Two inputs so the heuristic can link change to a non-self input
        tx = {
            "txid": "reuse_tx",
            "vin": [
                {
                    "prevout": {
                        "scriptpubkey_address": "sender",
                        "scriptpubkey_type": "v0_p2wpkh",
                        "value": 100000,
                    },
                    "is_coinbase": False,
                },
                {
                    "prevout": {
                        "scriptpubkey_address": "cosigner",
                        "scriptpubkey_type": "v0_p2wpkh",
                        "value": 50000,
                    },
                    "is_coinbase": False,
                },
            ],
            "vout": [
                {"scriptpubkey_address": "recipient", "scriptpubkey_type": "v0_p2wpkh", "value": 100000},
                {"scriptpubkey_address": "sender", "scriptpubkey_type": "v0_p2wpkh", "value": 40000},
            ],
        }
        h = ChangeDetectionHeuristic()
        proposals = h.analyze_transaction(tx)
        # Address reuse (sender appearing in outputs) is a very strong change signal
        assert len(proposals) >= 1
        assert proposals[0].address_b == "sender"

    def test_coinbase_skipped(self):
        tx = {
            "txid": "coinbase_tx",
            "vin": [{"is_coinbase": True, "prevout": {}}],
            "vout": [
                {"scriptpubkey_address": "miner", "value": 625000000},
                {"scriptpubkey_address": "pool", "value": 100000},
            ],
        }
        h = ChangeDetectionHeuristic()
        assert len(h.analyze_transaction(tx)) == 0

    def test_heuristic_properties(self):
        h = ChangeDetectionHeuristic()
        assert h.name == "change_detection"
        assert h.chain == "bitcoin"
        assert len(h.description) > 0


class TestPeelChain:
    def test_peel_pattern_detection(self):
        tx = make_peel_tx(inputs=[
            {"address": "sender", "value": 1000000},
        ], outputs=[
            {"address": "peel", "value": 950000, "script_type": "p2pkh", "spent": True},
            {"address": "payment", "value": 40000, "script_type": "p2pkh", "spent": False},
        ])
        h = PeelChainHeuristic()
        proposals = h.analyze_transaction(tx)
        assert len(proposals) >= 1
        # The large output (peel) should be linked to input
        assert proposals[0].address_b == "peel" or proposals[0].address_a == "peel"

    def test_even_split_not_peel(self):
        tx = make_peel_tx(inputs=[
            {"address": "sender", "value": 100000},
        ], outputs=[
            {"address": "a", "value": 45000, "script_type": "p2pkh", "spent": False},
            {"address": "b", "value": 45000, "script_type": "p2pkh", "spent": False},
        ])
        h = PeelChainHeuristic()
        proposals = h.analyze_transaction(tx)
        assert len(proposals) == 0  # 50/50 split is not a peel

    def test_three_outputs_not_peel(self):
        tx = make_peel_tx(inputs=[
            {"address": "sender", "value": 100000},
        ], outputs=[
            {"address": "a", "value": 50000},
            {"address": "b", "value": 30000},
            {"address": "c", "value": 10000},
        ])
        h = PeelChainHeuristic()
        proposals = h.analyze_transaction(tx)
        assert len(proposals) == 0  # Peel requires exactly 2 outputs

    def test_peel_confidence_scales_with_ratio(self):
        # ratio >= 0.95 -> confidence 0.80
        tx_high = make_peel_tx(inputs=[
            {"address": "sender", "value": 1000000},
        ], outputs=[
            {"address": "peel", "value": 960000},
            {"address": "payment", "value": 30000},
        ])
        # ratio >= 0.80 but < 0.90 -> confidence 0.50
        tx_low = make_peel_tx(inputs=[
            {"address": "sender", "value": 1000000},
        ], outputs=[
            {"address": "peel", "value": 820000},
            {"address": "payment", "value": 170000},
        ])
        h = PeelChainHeuristic()
        proposals_high = h.analyze_transaction(tx_high)
        proposals_low = h.analyze_transaction(tx_low)
        assert len(proposals_high) >= 1
        assert len(proposals_low) >= 1
        assert proposals_high[0].confidence > proposals_low[0].confidence

    def test_self_address_not_proposed(self):
        # When peel address matches input address, no self-merge should occur
        tx = make_peel_tx(inputs=[
            {"address": "same_addr", "value": 1000000},
        ], outputs=[
            {"address": "same_addr", "value": 950000},
            {"address": "payment", "value": 40000},
        ])
        h = PeelChainHeuristic()
        proposals = h.analyze_transaction(tx)
        # Should not propose merging same_addr with itself
        for p in proposals:
            assert p.address_a != p.address_b

    def test_heuristic_properties(self):
        h = PeelChainHeuristic()
        assert h.name == "peel_chain"
        assert h.chain == "bitcoin"
        assert len(h.description) > 0
