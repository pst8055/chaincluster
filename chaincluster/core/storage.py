"""SQLite + JSON persistence for clusters, evidence, and cached transactions."""

import json
import logging
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Dict

from chaincluster.core.union_find import UnionFind
from chaincluster.core.evidence import EvidenceChain, MergeEvidence
from chaincluster.config import StorageConfig


class ClusterStorage:
    """Persistent storage for clustering results and evidence."""

    def __init__(self, config: StorageConfig = None):
        self.db_path = config.db_path if config else "chaincluster.db"
        self.cache_ttl = config.cache_ttl if config else 3600
        self.conn: Optional[sqlite3.Connection] = None
        self.logger = logging.getLogger("chaincluster.storage")
        self._init_db()

    def _init_db(self):
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS clusters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                representative TEXT NOT NULL,
                chain TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cluster_members (
                cluster_id INTEGER NOT NULL,
                address TEXT NOT NULL,
                FOREIGN KEY (cluster_id) REFERENCES clusters(id),
                UNIQUE(cluster_id, address)
            );
            CREATE TABLE IF NOT EXISTS evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                heuristic TEXT NOT NULL,
                confidence REAL NOT NULL,
                address_a TEXT NOT NULL,
                address_b TEXT NOT NULL,
                tx_id TEXT,
                chain TEXT NOT NULL,
                reasoning TEXT,
                metadata TEXT,
                timestamp TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS transactions (
                txid TEXT PRIMARY KEY,
                chain TEXT NOT NULL,
                raw_data TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS address_labels (
                address TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                source TEXT,
                confidence REAL DEFAULT 1.0
            );
            CREATE INDEX IF NOT EXISTS idx_evidence_chain ON evidence(chain);
            CREATE INDEX IF NOT EXISTS idx_evidence_heuristic ON evidence(heuristic);
            CREATE INDEX IF NOT EXISTS idx_cluster_rep ON clusters(representative);
            CREATE INDEX IF NOT EXISTS idx_member_addr ON cluster_members(address);
        """)
        self.conn.commit()

    def save_clusters(self, union_find: UnionFind, chain: str):
        """Save all clusters from a UnionFind to the database."""
        now = datetime.now(timezone.utc).isoformat()
        clusters = union_find.get_all_clusters()
        cursor = self.conn.cursor()

        for rep, members in clusters.items():
            cursor.execute(
                "SELECT id FROM clusters WHERE representative=? AND chain=?",
                (rep, chain),
            )
            row = cursor.fetchone()
            if row:
                cluster_id = row["id"]
                cursor.execute(
                    "UPDATE clusters SET updated_at=? WHERE id=?", (now, cluster_id)
                )
            else:
                cursor.execute(
                    "INSERT INTO clusters (representative, chain, created_at, updated_at) VALUES (?,?,?,?)",
                    (rep, chain, now, now),
                )
                cluster_id = cursor.lastrowid

            for addr in members:
                cursor.execute(
                    "INSERT OR IGNORE INTO cluster_members (cluster_id, address) VALUES (?,?)",
                    (cluster_id, addr),
                )

        self.conn.commit()
        self.logger.info("Saved %d clusters for chain %s", len(clusters), chain)

    def load_clusters(self, chain: str = None) -> UnionFind:
        """Load clusters from the database into a UnionFind."""
        uf = UnionFind()
        query = "SELECT id, representative FROM clusters"
        params = []
        if chain:
            query += " WHERE chain=?"
            params.append(chain)

        cursor = self.conn.execute(query, params)
        for row in cursor:
            cluster_id = row["id"]
            rep = row["representative"]
            members_cursor = self.conn.execute(
                "SELECT address FROM cluster_members WHERE cluster_id=?",
                (cluster_id,),
            )
            members = [m["address"] for m in members_cursor]
            # Union all members together
            for member in members:
                if member != rep:
                    evidence = MergeEvidence(
                        heuristic_name="loaded_from_db",
                        confidence=1.0,
                        address_a=rep,
                        address_b=member,
                        tx_id="",
                        chain=chain or "unknown",
                        reasoning="Restored from database",
                    )
                    uf.union(rep, member, evidence)

        return uf

    def save_evidence(self, evidence_chain: EvidenceChain):
        """Persist all evidence records."""
        cursor = self.conn.cursor()
        for e in evidence_chain.get_all():
            cursor.execute(
                """INSERT INTO evidence
                   (heuristic, confidence, address_a, address_b, tx_id, chain, reasoning, metadata, timestamp)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    e.heuristic_name,
                    e.confidence,
                    e.address_a,
                    e.address_b,
                    e.tx_id,
                    e.chain,
                    e.reasoning,
                    json.dumps(e.metadata),
                    e.timestamp,
                ),
            )
        self.conn.commit()
        self.logger.info("Saved %d evidence records", len(evidence_chain))

    def load_evidence(self, chain: str = None) -> EvidenceChain:
        """Load evidence records from the database."""
        ec = EvidenceChain()
        query = "SELECT * FROM evidence ORDER BY id"
        params = []
        if chain:
            query = "SELECT * FROM evidence WHERE chain=? ORDER BY id"
            params.append(chain)

        for row in self.conn.execute(query, params):
            ec.add_evidence(
                MergeEvidence(
                    heuristic_name=row["heuristic"],
                    confidence=row["confidence"],
                    address_a=row["address_a"],
                    address_b=row["address_b"],
                    tx_id=row["tx_id"] or "",
                    chain=row["chain"],
                    reasoning=row["reasoning"] or "",
                    metadata=json.loads(row["metadata"] or "{}"),
                    timestamp=row["timestamp"],
                )
            )
        return ec

    def cache_transaction(self, txid: str, chain: str, data: dict):
        """Cache a raw transaction for future use."""
        self.conn.execute(
            "INSERT OR REPLACE INTO transactions (txid, chain, raw_data, fetched_at) VALUES (?,?,?,?)",
            (txid, chain, json.dumps(data), datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()

    def get_cached_transaction(self, txid: str) -> Optional[dict]:
        """Retrieve a cached transaction, or None if expired / missing."""
        row = self.conn.execute(
            "SELECT raw_data, fetched_at FROM transactions WHERE txid=?", (txid,)
        ).fetchone()
        if not row:
            return None
        fetched = datetime.fromisoformat(row["fetched_at"])
        age = (datetime.now(timezone.utc) - fetched).total_seconds()
        if age > self.cache_ttl:
            return None
        return json.loads(row["raw_data"])

    def save_label(self, address: str, label: str, source: str, confidence: float = 1.0):
        self.conn.execute(
            "INSERT OR REPLACE INTO address_labels (address, label, source, confidence) VALUES (?,?,?,?)",
            (address, label, source, confidence),
        )
        self.conn.commit()

    def get_label(self, address: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM address_labels WHERE address=?", (address,)
        ).fetchone()
        if not row:
            return None
        return {"label": row["label"], "source": row["source"], "confidence": row["confidence"]}

    def get_all_labels(self) -> Dict[str, dict]:
        result = {}
        for row in self.conn.execute("SELECT * FROM address_labels"):
            result[row["address"]] = {
                "label": row["label"],
                "source": row["source"],
                "confidence": row["confidence"],
            }
        return result

    def export_json(self, output_path: str):
        """Export entire database to a JSON file."""
        data = {"clusters": [], "evidence": [], "labels": {}, "stats": self.get_statistics()}
        for row in self.conn.execute("SELECT * FROM clusters"):
            members = [
                m["address"]
                for m in self.conn.execute(
                    "SELECT address FROM cluster_members WHERE cluster_id=?",
                    (row["id"],),
                )
            ]
            data["clusters"].append({
                "representative": row["representative"],
                "chain": row["chain"],
                "members": members,
            })
        for row in self.conn.execute("SELECT * FROM evidence"):
            data["evidence"].append({
                "heuristic": row["heuristic"],
                "confidence": row["confidence"],
                "address_a": row["address_a"],
                "address_b": row["address_b"],
                "tx_id": row["tx_id"],
                "chain": row["chain"],
                "reasoning": row["reasoning"],
            })
        data["labels"] = self.get_all_labels()
        Path(output_path).write_text(json.dumps(data, indent=2))

    def import_json(self, input_path: str):
        """Import from a JSON file."""
        data = json.loads(Path(input_path).read_text())
        for label_addr, info in data.get("labels", {}).items():
            self.save_label(label_addr, info["label"], info.get("source", "import"), info.get("confidence", 1.0))
        self.logger.info("Imported data from %s", input_path)

    def get_statistics(self) -> dict:
        def count(table):
            return self.conn.execute(f"SELECT COUNT(*) as c FROM {table}").fetchone()["c"]

        db_size = Path(self.db_path).stat().st_size if Path(self.db_path).exists() else 0
        return {
            "total_clusters": count("clusters"),
            "total_addresses": count("cluster_members"),
            "total_evidence": count("evidence"),
            "total_cached_txs": count("transactions"),
            "total_labels": count("address_labels"),
            "db_size_bytes": db_size,
        }

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
