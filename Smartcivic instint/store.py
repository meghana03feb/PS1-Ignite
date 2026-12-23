"""
SQLite persistence for SmartCivic AI.

The tables follow the shape a Supabase schema would take, so moving this to
Postgres later is a copy of the column list, not a redesign:

    profiles, complaints, incident_clusters, cluster_complaints,
    priority_assessments, priority_overrides, incident_updates

Incident ids are derived from the earliest complaint in the cluster, which keeps
an incident's id stable when new complaints join it. That is what lets an
officer's status, department and priority override survive a re-clustering.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import logic
import scoring

DB_PATH = "smartcivic.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, phone TEXT, role TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS complaints (
    complaint_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    category TEXT NOT NULL,
    area TEXT, ward TEXT, district TEXT,
    lat REAL, lon REAL,
    created_at TEXT NOT NULL,
    submitted_by TEXT,
    status TEXT DEFAULT 'Submitted',
    image_name TEXT,
    is_sample INTEGER DEFAULT 1,
    incident_id_truth TEXT
);

CREATE TABLE IF NOT EXISTS incident_clusters (
    incident_id TEXT PRIMARY KEY,
    title TEXT, summary TEXT, category TEXT, area TEXT,
    lat REAL, lon REAL, reports INTEGER,
    ai_score REAL, ai_level TEXT,
    severity REAL, frequency REAL, urgency REAL, impact REAL,
    explanation TEXT,
    department TEXT, sla_hours INTEGER, sla_deadline TEXT,
    status TEXT DEFAULT 'Open',
    final_level TEXT, final_score REAL,
    resolved_at TEXT, updated_at TEXT
);

CREATE TABLE IF NOT EXISTS cluster_complaints (
    incident_id TEXT, complaint_id TEXT, similarity REAL,
    PRIMARY KEY (incident_id, complaint_id)
);

CREATE TABLE IF NOT EXISTS priority_assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT, severity REAL, frequency REAL, urgency REAL, impact REAL,
    score REAL, level TEXT, explanation TEXT, created_at TEXT
);

CREATE TABLE IF NOT EXISTS priority_overrides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT, ai_score REAL, ai_level TEXT,
    new_score REAL, new_level TEXT, reason TEXT,
    officer TEXT, created_at TEXT
);

CREATE TABLE IF NOT EXISTS incident_updates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT, ts TEXT, actor TEXT, action TEXT, note TEXT
);
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def init(threshold: float = 0.55, rebuild: bool = False) -> None:
    """Create the schema and load the sample dataset the first time."""
    conn = connect()
    conn.executescript(SCHEMA)
    conn.commit()

    if rebuild:
        for table in ("complaints", "incident_clusters", "cluster_complaints",
                      "priority_assessments", "priority_overrides", "incident_updates"):
            conn.execute(f"DELETE FROM {table}")
        conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    if count == 0:
        seed(conn)
        recompute(conn, threshold)
    conn.close()


def seed(conn: sqlite3.Connection) -> None:
    df = pd.read_csv("complaints.csv")
    rows = [
        (r.complaint_id, r.text, r.category, r.area, r.ward, r.district,
         float(r.lat), float(r.lon), str(r.created_at), "sample-citizen",
         "Submitted", None, 1, r.incident_id)
        for r in df.itertuples()
    ]
    conn.executemany(
        "INSERT OR IGNORE INTO complaints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()


def complaints_df(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM complaints", conn)
    df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601")
    return df


def complaints_with_incident(conn: sqlite3.Connection) -> pd.DataFrame:
    """Complaints plus the incident the clustering put each one in."""
    df = complaints_df(conn)
    links = pd.read_sql_query("SELECT complaint_id, incident_id FROM cluster_complaints", conn)
    return df.merge(links, on="complaint_id", how="left")


def incidents_df(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM incident_clusters", conn)
    if len(df):
        df = df.sort_values("ai_score", ascending=False).reset_index(drop=True)
    return df


def recompute(conn: sqlite3.Connection, threshold: float = 0.55) -> None:
    """Re-cluster every complaint and rewrite the incident tables."""
    df = complaints_df(conn).sort_values("complaint_id").reset_index(drop=True)
    if not len(df):
        return

    matrix = logic.vectorise(df["text"])
    sim = logic.similarity(df, matrix)
    labels = logic.cluster(sim, threshold)

    # Keep whatever officers have already decided, keyed by the stable incident id.
    previous = {
        r["incident_id"]: dict(r)
        for r in conn.execute(
            "SELECT incident_id, status, department, final_level, final_score, "
            "sla_deadline, resolved_at FROM incident_clusters").fetchall()
    }

    conn.execute("DELETE FROM incident_clusters")
    conn.execute("DELETE FROM cluster_complaints")
    conn.execute("DELETE FROM priority_assessments")

    now = datetime.now()
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        members = df.iloc[idx]
        anchor = str(members["complaint_id"].min())
        incident_id = f"INC-{anchor}"

        f = scoring.factors(members, now=now)
        title = scoring.title_for(members)
        summary = scoring.summary_for(members, f)
        kept = previous.get(incident_id, {})
        deadline = kept.get("sla_deadline") or (
            now + timedelta(hours=f["sla_hours"])).strftime("%Y-%m-%dT%H:%M:%S")

        conn.execute(
            "INSERT INTO incident_clusters VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (incident_id, title, summary, f["category"],
             members["area"].mode().iloc[0], round(members["lat"].mean(), 6),
             round(members["lon"].mean(), 6), int(f["reports"]),
             f["score"], f["level"], f["severity"], f["frequency"], f["urgency"],
             f["impact"], scoring.explain(f),
             kept.get("department") or f["department"], f["sla_hours"], deadline,
             kept.get("status") or "Open",
             kept.get("final_level") or f["level"], kept.get("final_score") or f["score"],
             kept.get("resolved_at"), _now()))

        conn.execute(
            "INSERT INTO priority_assessments (incident_id, severity, frequency, urgency, "
            "impact, score, level, explanation, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (incident_id, f["severity"], f["frequency"], f["urgency"], f["impact"],
             f["score"], f["level"], scoring.explain(f), _now()))

        for pos in idx:
            other = np.delete(sim[pos, idx], np.where(idx == pos))
            best = float(other.max()) if len(other) else 1.0
            conn.execute(
                "INSERT INTO cluster_complaints VALUES (?,?,?)",
                (incident_id, str(df["complaint_id"].iloc[pos]), round(best, 3)))

    conn.commit()


def next_complaint_id(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT MAX(complaint_id) FROM complaints").fetchone()[0]
    return f"C{int(row[1:]) + 1:04d}" if row else "C0001"


def add_complaint(conn, text, category, area, ward, district, lat, lon,
                  submitted_by="citizen", image_name=None,
                  threshold: float = 0.55) -> dict:
    """Save a new complaint, re-cluster, and report which incident it joined."""
    df = complaints_df(conn)
    match = logic.assign_new(df, np.zeros(len(df), dtype=int), text, lat, lon)

    complaint_id = next_complaint_id(conn)
    conn.execute(
        "INSERT INTO complaints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (complaint_id, text, category, area, ward, district, float(lat), float(lon),
         _now(), submitted_by, "Submitted", image_name, 0, None))
    conn.commit()

    recompute(conn, threshold)
    return {"complaint_id": complaint_id, "similarity": match["similarity"],
            "closest_complaint": match["closest_complaint"]}


def incident_members(conn, incident_id: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT c.*, cc.similarity FROM cluster_complaints cc "
        "JOIN complaints c ON c.complaint_id = cc.complaint_id "
        "WHERE cc.incident_id = ? ORDER BY cc.similarity DESC",
        conn, params=(incident_id,))


def overrides(conn, incident_id: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM priority_overrides WHERE incident_id = ? ORDER BY created_at DESC",
        conn, params=(incident_id,))


def updates(conn, incident_id: str) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM incident_updates WHERE incident_id = ? ORDER BY ts DESC",
        conn, params=(incident_id,))


def log(conn, incident_id: str, actor: str, action: str, note: str = "") -> None:
    conn.execute("INSERT INTO incident_updates (incident_id, ts, actor, action, note) "
                 "VALUES (?,?,?,?,?)", (incident_id, _now(), actor, action, note))
    conn.commit()


def override_priority(conn, incident_id: str, new_level: str, new_score: float,
                      reason: str, officer: str) -> None:
    row = conn.execute("SELECT ai_score, ai_level FROM incident_clusters "
                       "WHERE incident_id = ?", (incident_id,)).fetchone()
    conn.execute(
        "INSERT INTO priority_overrides (incident_id, ai_score, ai_level, new_score, "
        "new_level, reason, officer, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (incident_id, row["ai_score"], row["ai_level"], new_score, new_level,
         reason, officer, _now()))
    conn.execute("UPDATE incident_clusters SET final_level = ?, final_score = ?, "
                 "updated_at = ? WHERE incident_id = ?",
                 (new_level, new_score, _now(), incident_id))
    conn.commit()
    log(conn, incident_id, officer, "Priority overridden",
        f"{row['ai_level']} -> {new_level}. Reason: {reason}")


def set_status(conn, incident_id: str, status: str, officer: str, note: str = "") -> None:
    resolved = _now() if status == "Resolved" else None
    conn.execute("UPDATE incident_clusters SET status = ?, resolved_at = ?, "
                 "updated_at = ? WHERE incident_id = ?",
                 (status, resolved, _now(), incident_id))
    conn.commit()
    log(conn, incident_id, officer, f"Status set to {status}", note)


def assign_department(conn, incident_id: str, department: str, officer: str) -> None:
    conn.execute("UPDATE incident_clusters SET department = ?, updated_at = ? "
                 "WHERE incident_id = ?", (department, _now(), incident_id))
    conn.commit()
    log(conn, incident_id, officer, "Department assigned", department)
