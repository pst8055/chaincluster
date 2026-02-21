"""Tests for Union-Find with evidence tracking."""
import pytest
from chaincluster.core.union_find import UnionFind
from chaincluster.core.evidence import MergeEvidence


class TestUnionFind:
    def test_initial_state(self):
        uf = UnionFind()
        assert len(uf) == 0

    def test_find_creates_singleton(self):
        uf = UnionFind()
        rep = uf.find("addr1")
        assert rep == "addr1"
        assert len(uf) == 1

    def test_union_merges_sets(self):
        uf = UnionFind()
        evidence = MergeEvidence(
            heuristic_name="test",
            confidence=0.9,
            address_a="addr1",
            address_b="addr2",
            tx_id="tx001",
            chain="bitcoin",
            reasoning="test merge",
        )
        uf.union("addr1", "addr2", evidence)
        assert uf.find("addr1") == uf.find("addr2")
        assert len(uf) == 1  # one cluster

    def test_union_multiple(self):
        uf = UnionFind()
        e1 = MergeEvidence("cio", 0.95, "a", "b", "tx1", "bitcoin", "co-spent")
        e2 = MergeEvidence("cio", 0.95, "b", "c", "tx2", "bitcoin", "co-spent")
        uf.union("a", "b", e1)
        uf.union("b", "c", e2)
        assert uf.find("a") == uf.find("c")
        cluster = uf.get_cluster("a")
        assert len(cluster) == 3
        assert {"a", "b", "c"} == cluster

    def test_get_cluster_singleton(self):
        uf = UnionFind()
        uf.find("lonely")
        assert uf.get_cluster("lonely") == {"lonely"}

    def test_get_all_clusters(self):
        uf = UnionFind()
        e = MergeEvidence("test", 0.9, "a", "b", "tx1", "bitcoin", "test")
        uf.union("a", "b", e)
        uf.find("c")  # singleton
        clusters = uf.get_all_clusters()
        assert len(clusters) == 2

    def test_path_compression(self):
        uf = UnionFind()
        # Create a chain: a-b, b-c, c-d
        for i, (x, y) in enumerate([("a", "b"), ("b", "c"), ("c", "d")]):
            e = MergeEvidence("test", 0.9, x, y, f"tx{i}", "bitcoin", "test")
            uf.union(x, y, e)
        # After find with path compression, all should point to same root
        root = uf.find("a")
        assert uf.find("d") == root

    def test_evidence_tracking(self):
        uf = UnionFind()
        e = MergeEvidence("cio", 0.95, "a", "b", "tx1", "bitcoin", "co-spent inputs")
        uf.union("a", "b", e)
        evidence = uf.get_merge_evidence("a")
        assert len(evidence) >= 1
        assert evidence[0].heuristic_name == "cio"

    def test_no_self_merge(self):
        uf = UnionFind()
        e = MergeEvidence("test", 0.9, "a", "a", "tx1", "bitcoin", "self")
        uf.union("a", "a", e)
        assert len(uf) == 1
        assert uf.get_cluster("a") == {"a"}

    def test_contains(self):
        uf = UnionFind()
        assert "addr1" not in uf
        uf.find("addr1")
        assert "addr1" in uf

    def test_repr(self):
        uf = UnionFind()
        assert "addresses=0" in repr(uf)
        uf.find("a")
        assert "addresses=1" in repr(uf)

    def test_multiple_evidence_on_same_cluster(self):
        uf = UnionFind()
        e1 = MergeEvidence("cio", 0.95, "a", "b", "tx1", "bitcoin", "co-spent")
        e2 = MergeEvidence("change", 0.7, "a", "c", "tx2", "bitcoin", "change detection")
        uf.union("a", "b", e1)
        uf.union("a", "c", e2)
        evidence = uf.get_merge_evidence("a")
        assert len(evidence) == 2
        heuristic_names = {ev.heuristic_name for ev in evidence}
        assert "cio" in heuristic_names
        assert "change" in heuristic_names

    def test_large_cluster(self):
        uf = UnionFind()
        # Build a cluster of 100 addresses
        for i in range(99):
            e = MergeEvidence("test", 0.9, f"addr{i}", f"addr{i+1}", f"tx{i}", "bitcoin", "test")
            uf.union(f"addr{i}", f"addr{i+1}", e)
        assert len(uf) == 1
        cluster = uf.get_cluster("addr0")
        assert len(cluster) == 100

    def test_disjoint_clusters_remain_separate(self):
        uf = UnionFind()
        e1 = MergeEvidence("test", 0.9, "a", "b", "tx1", "bitcoin", "test")
        e2 = MergeEvidence("test", 0.9, "c", "d", "tx2", "bitcoin", "test")
        uf.union("a", "b", e1)
        uf.union("c", "d", e2)
        assert uf.find("a") != uf.find("c")
        assert len(uf) == 2
        assert uf.get_cluster("a") == {"a", "b"}
        assert uf.get_cluster("c") == {"c", "d"}

    def test_merge_evidence_confidence_validation(self):
        with pytest.raises(ValueError):
            MergeEvidence("test", 1.5, "a", "b", "tx1", "bitcoin", "bad confidence")
        with pytest.raises(ValueError):
            MergeEvidence("test", -0.1, "a", "b", "tx1", "bitcoin", "bad confidence")

    def test_evidence_metadata_default(self):
        e = MergeEvidence("test", 0.9, "a", "b", "tx1", "bitcoin", "test")
        assert e.metadata == {}

    def test_evidence_metadata_custom(self):
        e = MergeEvidence("test", 0.9, "a", "b", "tx1", "bitcoin", "test",
                          metadata={"extra": "info"})
        assert e.metadata["extra"] == "info"
