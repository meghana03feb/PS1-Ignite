"""CityPulse AI — SQLite WAL Database Layer & Serialized Transaction Lock."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlparse

import numpy as np

from backend.config import DATABASE_URL, DATA_DIR

# Global write lock guaranteeing serialized multi-officer live merges
WRITE_LOCK = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_sqlite_path(db_url: str | None = None) -> Path:
    url = db_url or DATABASE_URL
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///"):]
        return Path(raw)
    parsed = urlparse(url)
    if parsed.scheme == "sqlite":
        return Path(parsed.path)
    # Placeholder hook if someone swaps DATABASE_URL to PostgreSQL later
    return DATA_DIR / "citypulse.db"


def emb_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_emb(blob: bytes | None) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


class Database:
    """Thread-safe SQLite WAL database manager."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path) if db_path else resolve_sqlite_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = WRITE_LOCK
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE transactions
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize concurrent officer writes using Python Lock + SQLite BEGIN IMMEDIATE."""
        with self.lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.lock:
            conn = self.connect()
            try:
                conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS clusters (
                    cluster_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    anchor_embedding BLOB,
                    center_lat REAL NOT NULL,
                    center_lon REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    parent_cluster_id TEXT,
                    relation_type TEXT NOT NULL DEFAULT 'root_cause',
                    severity_score REAL NOT NULL DEFAULT 0.3,
                    priority_score REAL NOT NULL DEFAULT 0.3,
                    manual_override_reason TEXT,
                    manual_tier_override TEXT,
                    is_sample INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS complaints (
                    record_id TEXT PRIMARY KEY,
                    cluster_id TEXT NOT NULL,
                    officer_id TEXT NOT NULL DEFAULT 'Citizen Portal',
                    caller_id TEXT NOT NULL DEFAULT 'ANON',
                    raw_text TEXT NOT NULL,
                    clean_text TEXT NOT NULL,
                    display_text TEXT NOT NULL,
                    category TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    location_unverified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 1,
                    embedding_blob BLOB,
                    sim_score REAL NOT NULL DEFAULT 1.0,
                    bm25_score REAL NOT NULL DEFAULT 0.0,
                    cross_enc_score REAL,
                    dist_m REAL NOT NULL DEFAULT 0.0,
                    threshold_margin REAL NOT NULL DEFAULT 0.0,
                    gps_margin_m REAL NOT NULL DEFAULT 0.0,
                    flip_reason TEXT NOT NULL DEFAULT '',
                    match_feedback TEXT,
                    rate_limited INTEGER NOT NULL DEFAULT 0,
                    needs_clarification INTEGER NOT NULL DEFAULT 0,
                    sub_issues_json TEXT NOT NULL DEFAULT '[]',
                    true_cluster_id TEXT DEFAULT '',
                    true_severity REAL,
                    FOREIGN KEY (cluster_id) REFERENCES clusters(cluster_id)
                );

                CREATE INDEX IF NOT EXISTS idx_complaints_cluster ON complaints(cluster_id);
                CREATE INDEX IF NOT EXISTS idx_complaints_created ON complaints(created_at);
                CREATE INDEX IF NOT EXISTS idx_complaints_caller ON complaints(caller_id);

                CREATE TABLE IF NOT EXISTS pair_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rec_a TEXT NOT NULL,
                    rec_b TEXT NOT NULL,
                    label INTEGER NOT NULL CHECK(label IN (0, 1)),
                    features_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    actor_id TEXT DEFAULT 'Officer A',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    version TEXT PRIMARY KEY,
                    weights_json TEXT NOT NULL,
                    decision_threshold REAL NOT NULL,
                    heldout_f1 REAL NOT NULL,
                    bcubed_f1 REAL NOT NULL,
                    purity REAL NOT NULL,
                    ari REAL NOT NULL,
                    p0_recall REAL NOT NULL,
                    status TEXT NOT NULL,
                    training_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_role TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    cluster_id TEXT,
                    old_value TEXT,
                    new_value TEXT,
                    reason TEXT,
                    timestamp TEXT NOT NULL
                );
                """
                )
            finally:
                conn.close()

    def log_audit(
        self,
        conn: sqlite3.Connection,
        actor_role: str,
        actor_id: str,
        action: str,
        cluster_id: str | None = None,
        old_value: Any = None,
        new_value: Any = None,
        reason: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_logs (actor_role, actor_id, action, cluster_id, old_value, new_value, reason, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                actor_role,
                actor_id,
                action,
                cluster_id,
                json.dumps(old_value) if isinstance(old_value, (dict, list)) else (str(old_value) if old_value is not None else None),
                json.dumps(new_value) if isinstance(new_value, (dict, list)) else (str(new_value) if new_value is not None else None),
                reason,
                utc_now_iso(),
            ),
        )

    def get_active_model(self) -> Optional[Dict[str, Any]]:
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE status='active' ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["weights"] = json.loads(d["weights_json"])
            return d

    def get_model_versions(self) -> List[Dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM model_versions ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["weights"] = json.loads(d["weights_json"])
                out.append(d)
            return out

    def get_audit_logs(self, limit: int = 120) -> List[Dict[str, Any]]:
        with self.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_complaint_count(self) -> int:
        with self.read_conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM complaints").fetchone()
            return int(row["c"]) if row else 0
