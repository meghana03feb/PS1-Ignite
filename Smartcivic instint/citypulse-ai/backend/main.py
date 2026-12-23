"""CityPulse AI — FastAPI Server, Serialized Live Sync & Proof-First Reverse Triage API."""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    CITY_CENTER,
    DEFAULT_ACUTE_WINDOW_HOURS,
    DEFAULT_CHRONIC_WINDOW_HOURS,
    DEFAULT_RADIUS_M,
    DEFAULT_SIMILARITY_THRESHOLD,
    EMBED_MODEL,
    FRONTEND_DIR,
    LANDMARKS,
    MODEL_DEFAULT_THRESHOLDS,
    REOPEN_WINDOW_HOURS,
    SEED_CSV_PATH,
    SEED_EMBEDDINGS_PATH,
    SENSITIVE_ZONES,
    SLA_LABELS,
    SPAM_RATE_LIMIT_MINUTES,
    USE_RERANKER,
)
from backend.db import Database, blob_to_emb, emb_to_blob, utc_now_iso
from backend.evaluation import (
    compute_threshold_sweep,
    evaluate_engine,
    load_heldout_records,
    run_ablation_scorecard,
)
from backend.learning_loop import (
    detect_vocabulary_drift,
    get_active_learning_queue,
    make_predictor_from_weights,
    record_pair_feedback,
    retrain_model_version,
)
from backend.nlp_engine import get_nlp_engine, haversine_m, resolve_landmark
from backend.root_cause import compute_counterfactual, detect_causal_links
from backend.schemas import (
    ComplaintCreateRequest,
    MergeClustersRequest,
    PairFeedbackRequest,
    PriorityOverrideRequest,
    ReclusterRequest,
    StatusUpdateRequest,
    UnmergeRecordRequest,
)
from backend.seed import write_seed_files
from backend.triage import (
    HIGH_SEVERITY_ANCHORS,
    LOW_SEVERITY_ANCHORS,
    compute_cluster_metrics,
    compute_dynamic_cutoffs,
    compute_sensitive_zone_boost,
    compute_severity_score,
    evaluate_dual_track,
    parse_iso,
)

logger = logging.getLogger("citypulse")

# Global runtime state (reinitialized on startup or test factory)
STATE: Dict[str, Any] = {
    "threshold": MODEL_DEFAULT_THRESHOLDS.get("local-hybrid-svd-384", DEFAULT_SIMILARITY_THRESHOLD),
    "radius_m": DEFAULT_RADIUS_M,
    "acute_window_hours": DEFAULT_ACUTE_WINDOW_HOURS,
    "chronic_window_hours": DEFAULT_CHRONIC_WINDOW_HOURS,
}


class ConnectionManager:
    """Broadcast live mutation events over WebSocket /ws/live."""

    def __init__(self) -> None:
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, event: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        payload = json.dumps(event)
        for ws in list(self.active):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.active.discard(ws)


ws_manager = ConnectionManager()
db = Database()


def _get_effective_threshold(explicit_threshold: float | None = None) -> float:
    if explicit_threshold is not None:
        return float(explicit_threshold)
    engine = get_nlp_engine()
    if engine.active_backend == "local-hybrid-svd-384":
        return float(STATE.get("threshold", 0.62))
    return float(STATE.get("threshold", DEFAULT_SIMILARITY_THRESHOLD))


def _get_anchor_embs():
    engine = get_nlp_engine()
    hi = engine.encode_batch(HIGH_SEVERITY_ANCHORS)
    lo = engine.encode_batch(LOW_SEVERITY_ANCHORS)
    return hi, lo


def _next_cluster_id(conn) -> str:
    rows = conn.execute("SELECT cluster_id FROM clusters").fetchall()
    max_num = 0
    for r in rows:
        cid = r["cluster_id"]
        if cid.startswith("CL-"):
            try:
                max_num = max(max_num, int(cid.split("-")[1]))
            except Exception:
                pass
    return f"CL-{max_num + 1:03d}"


def _next_record_id(conn) -> str:
    row = conn.execute("SELECT COUNT(*) AS c FROM complaints WHERE is_sample=0").fetchone()
    live_n = int(row["c"]) if row else 0
    return f"LIVE-{live_n + 1:04d}-{uuid.uuid4().hex[:4].upper()}"


def _match_record_to_clusters(
    conn,
    clean_text: str,
    category: str,
    lat: float,
    lon: float,
    created_dt: datetime,
    emb: np.ndarray,
    threshold: float,
    radius_m: float,
    acute_hours: float,
    chronic_hours: float,
    predictor_fn=None,
) -> Tuple[Optional[Dict[str, Any]], float, float, Optional[float], float, float, bool]:
    """3-Gate Anti-Drift Matcher against active cluster initial anchor embeddings.

    Returns: (best_cluster_row, best_sim, best_bm25, best_cross, best_dist, confidence_margin, should_reopen)
    """
    engine = get_nlp_engine()
    rows = conn.execute("SELECT * FROM clusters ORDER BY updated_at DESC").fetchall()
    scored_candidates: List[Tuple[float, Dict[str, Any], float, float, Optional[float], float, bool]] = []

    for crow in rows:
        cdict = dict(crow)
        dist = haversine_m(lat, lon, float(cdict["center_lat"]), float(cdict["center_lon"]))
        if dist > radius_m:
            continue

        # Gate 3: Time window & resolved cluster guard
        anchor_row = conn.execute(
            "SELECT clean_text, created_at FROM complaints WHERE cluster_id=? ORDER BY created_at ASC LIMIT 1",
            (cdict["cluster_id"],),
        ).fetchone()
        latest_row = conn.execute(
            "SELECT created_at FROM complaints WHERE cluster_id=? ORDER BY created_at DESC LIMIT 1",
            (cdict["cluster_id"],),
        ).fetchone()
        if not anchor_row or not latest_row:
            continue

        gap_h = abs((created_dt - parse_iso(latest_row["created_at"])).total_seconds()) / 3600.0
        max_win = engine.active_window_hours(cdict["category"], acute_hours, chronic_hours)

        should_reopen = False
        if cdict["status"] == "Resolved":
            # Resolved clusters do NOT silently absorb fresh reports unless reopened in window
            if gap_h <= REOPEN_WINDOW_HOURS:
                should_reopen = True
            else:
                continue
        elif gap_h > max_win:
            continue

        # Gate 1: Compare against initial anchor_embedding to limit A->B->C drift
        anchor_emb = blob_to_emb(cdict["anchor_embedding"])
        if anchor_emb is None:
            continue
        dense_sim = float(np.dot(emb, anchor_emb))
        bm25 = engine.bm25_pair_score(clean_text, anchor_row["clean_text"])
        cross = None
        if USE_RERANKER and 0.45 <= dense_sim <= 0.85:
            cross = engine.rerank_pair(clean_text, anchor_row["clean_text"])

        if predictor_fn is not None:
            score = float(
                predictor_fn(
                    dense_sim=dense_sim,
                    bm25_overlap=bm25,
                    dist_m=dist,
                    time_gap_min=gap_h * 60.0,
                    negation_flag=0,
                    same_category=1 if category == cdict["category"] else 0,
                )
            )
            gate_thr = 0.50
        else:
            score = engine.hybrid_score(dense_sim, bm25, clean_text, anchor_row["clean_text"], cross)
            gate_thr = threshold

        if score >= gate_thr:
            scored_candidates.append((score, cdict, round(score, 4), round(bm25, 4), cross, round(dist, 1), should_reopen))

    if not scored_candidates:
        return None, 0.0, 0.0, None, 0.0, 1.0, False

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    top1 = scored_candidates[0]
    top2_score = scored_candidates[1][0] if len(scored_candidates) > 1 else 0.0
    conf_margin = round(max(0.0, top1[0] - top2_score), 3)
    return top1[1], top1[2], top1[3], top1[4], top1[5], conf_margin, top1[6]


def _recompute_cluster_metadata_in_tx(conn, cluster_id: str) -> None:
    """Update cluster center, dynamic title, severity, and priority fields inside open transaction."""
    engine = get_nlp_engine()
    recs = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM complaints WHERE cluster_id=? ORDER BY created_at ASC", (cluster_id,)
        ).fetchall()
    ]
    if not recs:
        conn.execute("DELETE FROM clusters WHERE cluster_id=?", (cluster_id,))
        return

    c_lat = float(np.mean([float(r["lat"]) for r in recs]))
    c_lon = float(np.mean([float(r["lon"]) for r in recs]))
    cats = Counter(r["category"] for r in recs)
    dom_cat = cats.most_common(1)[0][0]
    is_sample = 1 if all(int(r["is_sample"]) == 1 for r in recs) else 0

    anchor_emb = blob_to_emb(recs[0]["embedding_blob"])
    for r in recs:
        r["_emb"] = blob_to_emb(r["embedding_blob"])
    title = engine.generate_cluster_title(recs, anchor_emb, c_lat, c_lon)

    hi_embs, lo_embs = _get_anchor_embs()
    max_sev = 0.0
    for r in recs:
        sev, _ = compute_severity_score(
            r["clean_text"], r["category"], float(r["lat"]), float(r["lon"]), r["_emb"], hi_embs, lo_embs
        )
        max_sev = max(max_sev, sev)

    conn.execute(
        """
        UPDATE clusters
        SET title=?, category=?, center_lat=?, center_lon=?, severity_score=?, is_sample=?, updated_at=?
        WHERE cluster_id=?
        """,
        (title, dom_cat, round(c_lat, 6), round(c_lon, 6), round(max_sev, 3), is_sample, utc_now_iso(), cluster_id),
    )


def _refresh_all_causal_links(conn) -> None:
    rows = [dict(r) for r in conn.execute("SELECT cluster_id, category, center_lat, center_lon, created_at FROM clusters").fetchall()]
    links = detect_causal_links(rows)
    for cid, info in links.items():
        conn.execute(
            "UPDATE clusters SET parent_cluster_id=?, relation_type=? WHERE cluster_id=?",
            (info["parent_cluster_id"], info["relation_type"], cid),
        )


def _seed_database_if_empty(target_db: Database, force_recluster: bool = False) -> None:
    """Populate SQLite DB from deterministic 600-record seed CSV and run initial 3-gate clustering."""
    write_seed_files(force=False)
    if not force_recluster and target_db.get_complaint_count() > 0:
        if target_db.get_active_model() is None:
            _register_v1_model(target_db)
        return

    engine = get_nlp_engine()
    embs = np.load(SEED_EMBEDDINGS_PATH) if SEED_EMBEDDINGS_PATH.exists() else None
    rows: List[Dict[str, str]] = []
    with SEED_CSV_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    threshold = _get_effective_threshold()
    radius_m = float(STATE["radius_m"])
    acute_h = float(STATE["acute_window_hours"])
    chronic_h = float(STATE["chronic_window_hours"])
    hi_embs, lo_embs = _get_anchor_embs()

    with target_db.write_transaction() as conn:
        conn.execute("DELETE FROM complaints")
        conn.execute("DELETE FROM clusters")

        for idx, row in enumerate(rows):
            prep = engine.preprocess(row["raw_text"])
            lat_s, lon_s = row["lat"].strip(), row["lon"].strip()
            loc_unverified = 0
            if lat_s and lon_s:
                lat, lon = float(lat_s), float(lon_s)
            else:
                coords, _ = resolve_landmark(row["raw_text"], row.get("landmark_hint"))
                if coords:
                    lat, lon = coords
                else:
                    lat, lon = CITY_CENTER
                    loc_unverified = 1

            emb = embs[idx] if (embs is not None and idx < len(embs)) else engine.encode_one(prep["clean_text"])
            created_dt = parse_iso(row["created_at"])

            best_c, sim, bm25, cross, dist, conf_margin, _ = _match_record_to_clusters(
                conn, prep["clean_text"], prep["category"], lat, lon, created_dt,
                emb, threshold, radius_m, acute_h, chronic_h, predictor_fn=None,
            )

            if best_c is None:
                cid = _next_cluster_id(conn)
                sev, _ = compute_severity_score(
                    prep["clean_text"], prep["category"], lat, lon, emb, hi_embs, lo_embs
                )
                title = engine.generate_cluster_title([prep], emb, lat, lon)
                conn.execute(
                    """
                    INSERT INTO clusters
                    (cluster_id, title, category, anchor_embedding, center_lat, center_lon, status,
                     parent_cluster_id, relation_type, severity_score, priority_score, is_sample, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'Open', NULL, 'root_cause', ?, ?, 1, ?, ?)
                    """,
                    (cid, title, prep["category"], emb_to_blob(emb), lat, lon, sev, sev, row["created_at"], row["created_at"]),
                )
                sim = 1.0
                bm25 = 1.0
                dist = 0.0
                t_margin, g_margin, flip_reason = compute_counterfactual(1.0, 0.0, threshold, radius_m, is_anchor=True)
            else:
                cid = best_c["cluster_id"]
                t_margin, g_margin, flip_reason = compute_counterfactual(sim, dist, threshold, radius_m, is_anchor=False)

            conn.execute(
                """
                INSERT INTO complaints
                (record_id, cluster_id, officer_id, caller_id, raw_text, clean_text, display_text,
                 category, lat, lon, location_unverified, created_at, is_sample, embedding_blob,
                 sim_score, bm25_score, cross_enc_score, dist_m, threshold_margin, gps_margin_m,
                 flip_reason, match_feedback, rate_limited, needs_clarification, sub_issues_json,
                 true_cluster_id, true_severity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?, ?)
                """,
                (
                    row["record_id"], cid, row["officer_id"], row["caller_id"],
                    row["raw_text"], prep["clean_text"], prep["display_text"],
                    prep["category"], lat, lon, loc_unverified, row["created_at"],
                    emb_to_blob(emb), sim, bm25, cross, dist, t_margin, g_margin,
                    flip_reason, 1 if prep["needs_clarification"] else 0,
                    json.dumps(prep["sub_issues"]), row.get("true_cluster_id", ""),
                    float(row["true_severity"]) if row.get("true_severity") else None,
                ),
            )

        # Recompute dynamic medoid+landmark titles, centers, severities & causal links
        cids = [r["cluster_id"] for r in conn.execute("SELECT cluster_id FROM clusters").fetchall()]
        for cid in cids:
            _recompute_cluster_metadata_in_tx(conn, cid)
        _refresh_all_causal_links(conn)

    if target_db.get_active_model() is None:
        _register_v1_model(target_db)


def _register_v1_model(target_db: Database) -> None:
    """Evaluate baseline hybrid CityPulse v1 on locked held-out split and store in model_versions."""
    recs, embs = load_heldout_records()
    thr = _get_effective_threshold()
    res = evaluate_engine(recs, embs, mode="citypulse_full", threshold=thr)
    with target_db.write_transaction() as conn:
        existing = conn.execute("SELECT version FROM model_versions WHERE version='v1'").fetchone()
        if existing:
            return
        conn.execute(
            """
            INSERT INTO model_versions
            (version, weights_json, decision_threshold, heldout_f1, bcubed_f1, purity, ari, p0_recall, status, training_count, created_at)
            VALUES ('v1', ?, ?, ?, ?, ?, ?, ?, 'active', 0, ?)
            """,
            (
                json.dumps({"mode": "hybrid_dense_bm25_3gate", "embed_backend": get_nlp_engine().active_backend}),
                thr,
                float(res["pairwise_f1"]),
                float(res["bcubed_f1"]),
                float(res["purity"]),
                float(res["ari"]),
                float(res["p0_recall"]),
                utc_now_iso(),
            ),
        )


def build_clusters_payload(
    target_db: Database,
    track_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    include_records: bool = True,
    sample_only: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Build exact Phase 1 Cluster JSON Contract list sorted by priority & severity."""
    threshold = _get_effective_threshold()
    radius_m = float(STATE["radius_m"])

    with target_db.read_conn() as conn:
        c_rows = [dict(r) for r in conn.execute("SELECT * FROM clusters").fetchall()]
        r_rows = [dict(r) for r in conn.execute("SELECT * FROM complaints ORDER BY created_at ASC").fetchall()]

    recs_by_cluster: Dict[str, List[Dict[str, Any]]] = {}
    for r in r_rows:
        if sample_only is True and int(r["is_sample"]) != 1:
            continue
        if sample_only is False and int(r["is_sample"]) != 0:
            continue
        recs_by_cluster.setdefault(r["cluster_id"], []).append(r)

    active_sizes = [len(recs_by_cluster.get(c["cluster_id"], [])) for c in c_rows if len(recs_by_cluster.get(c["cluster_id"], [])) > 0]
    high_cut, med_cut = compute_dynamic_cutoffs(active_sizes)
    max_size = max(active_sizes) if active_sizes else 1

    # Map causal symptom IDs onto root-cause parents
    symptom_map: Dict[str, List[str]] = {}
    for c in c_rows:
        parent = c.get("parent_cluster_id")
        if parent:
            symptom_map.setdefault(parent, []).append(c["cluster_id"])

    hi_embs, lo_embs = _get_anchor_embs()
    output: List[Dict[str, Any]] = []

    for c in c_rows:
        cid = c["cluster_id"]
        recs = recs_by_cluster.get(cid, [])
        if not recs:
            continue

        c_lat, c_lon = float(c["center_lat"]), float(c["center_lon"])
        zone_boost, _ = compute_sensitive_zone_boost(c_lat, c_lon)
        metrics = compute_cluster_metrics(recs, c_lat, c_lon)

        # Compute representative severity reason from highest-severity record
        top_sev = float(c["severity_score"])
        sev_reason = f"category '{c['category']}' baseline"
        for r in recs[:5]:
            s_val, s_rsn = compute_severity_score(
                r["clean_text"], r["category"], float(r["lat"]), float(r["lon"]),
                blob_to_emb(r["embedding_blob"]), hi_embs, lo_embs,
            )
            if s_val >= top_sev - 0.02:
                sev_reason = s_rsn
                top_sev = max(top_sev, s_val)

        triage = evaluate_dual_track(
            call_count=len(recs),
            eff_severity=top_sev,
            severity_reason=sev_reason,
            location_risk=zone_boost,
            spatial_spread_m=metrics["spatial_spread_m"],
            burst_rate_per_hour=metrics["burst_rate_per_hour"],
            age_days=metrics["age_days"],
            high_cutoff=high_cut,
            med_cutoff=med_cut,
            max_cluster_size=max_size,
            status=c["status"],
            manual_tier_override=c.get("manual_tier_override"),
        )

        if track_filter and track_filter.lower() not in triage["track"].lower() and track_filter.lower() not in triage["tier"].lower():
            continue
        if status_filter and status_filter.lower() != c["status"].lower():
            continue

        officers = sorted({r["officer_id"] for r in recs})
        supporting = []
        if include_records:
            for idx_r, r in enumerate(recs):
                t_m, g_m, fl = compute_counterfactual(
                    float(r["sim_score"]), float(r["dist_m"]), threshold, radius_m, is_anchor=(idx_r == 0)
                )
                supporting.append(
                    {
                        "record_id": r["record_id"],
                        "officer_id": r["officer_id"],
                        "caller_id": r["caller_id"],
                        "raw_text": r["raw_text"],
                        "display_text": r["display_text"],
                        "created_at": r["created_at"],
                        "lat": float(r["lat"]),
                        "lon": float(r["lon"]),
                        "location_unverified": bool(r["location_unverified"]),
                        "category": r["category"],
                        "sim_score": round(float(r["sim_score"]), 3),
                        "bm25_score": round(float(r["bm25_score"]), 3),
                        "cross_enc_score": r["cross_enc_score"],
                        "dist_m": round(float(r["dist_m"]), 1),
                        "threshold_margin": t_m,
                        "gps_margin_m": g_m,
                        "flip_reason": r["flip_reason"] or fl,
                        "is_sample": bool(r["is_sample"]),
                        "match_feedback": r["match_feedback"],
                        "needs_clarification": bool(r["needs_clarification"]),
                        "sub_issues": json.loads(r["sub_issues_json"] or "[]"),
                    }
                )

        # Estimate cluster confidence margin from member avg threshold margin
        avg_margin = round(float(np.mean([float(r["threshold_margin"]) for r in recs[1:]])) if len(recs) > 1 else 0.32, 3)

        output.append(
            {
                "cluster_id": cid,
                "title": c["title"],
                "category": c["category"],
                "track": triage["track"],
                "tier": triage["tier"],
                "status": c["status"],
                "parent_cluster_id": c.get("parent_cluster_id"),
                "relation_type": c.get("relation_type", "root_cause"),
                "linked_symptom_ids": sorted(symptom_map.get(cid, [])),
                "is_sample": bool(c["is_sample"]),
                "call_count": len(recs),
                "frequency_tier": triage["frequency_tier"],
                "severity_score": round(top_sev, 3),
                "priority_score": triage["priority_score"],
                "center_lat": c_lat,
                "center_lon": c_lon,
                "spatial_spread_m": metrics["spatial_spread_m"],
                "burst_rate_per_hour": metrics["burst_rate_per_hour"],
                "confidence_margin": max(0.0, avg_margin),
                "priority_breakdown": triage["priority_breakdown"],
                "officers_involved": officers,
                "supporting_records": supporting,
                "sla_label": triage["sla_label"],
                "manual_override_reason": c.get("manual_override_reason"),
                "created_at": c["created_at"],
                "updated_at": c["updated_at"],
            }
        )

    # Sort Track 1 P0 first, then priority_score desc, call_count desc
    def _sort_key(item: Dict[str, Any]):
        tier_rank = 0 if item["tier"].startswith("P0") else (1 if item["tier"].startswith("P1") else 2)
        return (tier_rank, -item["priority_score"], -item["call_count"])

    output.sort(key=_sort_key)
    return output


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _seed_database_if_empty(db, force_recluster=False)
    yield


app = FastAPI(
    title="CityPulse AI — Proof-First Reverse Triage API",
    version="1.0.0",
    description="Semantic Duplicate Incident Detection, Dual-Track Reverse Triage, Causal Backtracking & Self-Learning Engine.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _broadcast_update(event_type: str, summary: Dict[str, Any] | None = None) -> None:
    await ws_manager.broadcast(
        {
            "event": event_type,
            "timestamp": utc_now_iso(),
            "summary": summary or {},
        }
    )


# ---------------------------------------------------------------------------
# Metadata & Health
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "embed_backend": get_nlp_engine().active_backend,
        "use_reranker": USE_RERANKER,
        "complaint_count": db.get_complaint_count(),
    }


@app.get("/api/meta")
def get_meta():
    engine = get_nlp_engine()
    active_model = db.get_active_model()
    with db.read_conn() as conn:
        total = int(conn.execute("SELECT COUNT(*) AS c FROM complaints").fetchone()["c"])
        live_c = int(conn.execute("SELECT COUNT(*) AS c FROM complaints WHERE is_sample=0").fetchone()["c"])
        clusters_c = int(conn.execute("SELECT COUNT(*) AS c FROM clusters").fetchone()["c"])
        fb_c = int(conn.execute("SELECT COUNT(*) AS c FROM pair_feedback").fetchone()["c"])

    return {
        "city_center": {"lat": CITY_CENTER[0], "lon": CITY_CENTER[1]},
        "landmarks": [{"name": k.title(), "key": k, "lat": v[0], "lon": v[1]} for k, v in sorted(LANDMARKS.items())],
        "sensitive_zones": SENSITIVE_ZONES,
        "sla_labels": SLA_LABELS,
        "embed_model_configured": EMBED_MODEL,
        "embed_backend_active": engine.active_backend,
        "use_reranker": USE_RERANKER,
        "threshold": _get_effective_threshold(),
        "radius_m": float(STATE["radius_m"]),
        "acute_window_hours": float(STATE["acute_window_hours"]),
        "chronic_window_hours": float(STATE["chronic_window_hours"]),
        "active_model_version": active_model["version"] if active_model else "v1",
        "active_model_f1": active_model["heldout_f1"] if active_model else 0.0,
        "counts": {
            "total_complaints": total,
            "sample_complaints": total - live_c,
            "live_complaints": live_c,
            "clusters": clusters_c,
            "feedback_pairs": fb_c,
        },
        "ws_clients": len(ws_manager.active),
    }


# ---------------------------------------------------------------------------
# Core & Demo Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/clusters")
def list_clusters(
    track: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    include_records: bool = Query(default=True),
    sample_only: Optional[bool] = Query(default=None),
):
    clusters = build_clusters_payload(
        db, track_filter=track, status_filter=status,
        include_records=include_records, sample_only=sample_only,
    )
    active_sizes = [c["call_count"] for c in clusters]
    high_cut, med_cut = compute_dynamic_cutoffs(active_sizes)
    return {
        "count": len(clusters),
        "threshold": _get_effective_threshold(),
        "radius_m": float(STATE["radius_m"]),
        "dynamic_cutoffs": {"p80_high": high_cut, "p50_med": med_cut},
        "clusters": clusters,
    }


@app.post("/api/complaints")
async def create_complaint(req: ComplaintCreateRequest):
    engine = get_nlp_engine()
    prep = engine.preprocess(req.text)
    ts_str = req.timestamp or utc_now_iso()
    created_dt = parse_iso(ts_str)

    # Resolve GPS or landmark
    loc_unverified = 0
    resolved_landmark: Optional[str] = None
    if req.lat is not None and req.lon is not None:
        lat, lon = float(req.lat), float(req.lon)
    else:
        coords, lm_name = resolve_landmark(req.text, req.landmark)
        if coords:
            lat, lon = coords
            resolved_landmark = lm_name
        else:
            lat, lon = CITY_CENTER
            loc_unverified = 1

    emb = engine.encode_one(prep["clean_text"])
    threshold = _get_effective_threshold(req.threshold)
    radius_m = float(req.radius_m if req.radius_m is not None else STATE["radius_m"])
    acute_h = float(STATE["acute_window_hours"])
    chronic_h = float(STATE["chronic_window_hours"])

    active_model = db.get_active_model()
    predictor_fn = make_predictor_from_weights(active_model["weights"]) if (active_model and active_model["version"] != "v1") else None
    hi_embs, lo_embs = _get_anchor_embs()

    with db.write_transaction() as conn:
        # 10-minute identical-spam caller rate limiting
        rate_limited = False
        recent_same = conn.execute(
            """
            SELECT record_id, cluster_id, created_at FROM complaints
            WHERE caller_id=? AND lower(clean_text)=lower(?)
            ORDER BY created_at DESC LIMIT 1
            """,
            (req.caller_id, prep["clean_text"]),
        ).fetchone()
        if recent_same:
            diff_min = abs((created_dt - parse_iso(recent_same["created_at"])).total_seconds()) / 60.0
            if diff_min <= SPAM_RATE_LIMIT_MINUTES:
                rate_limited = True

        best_c, sim, bm25, cross, dist, conf_margin, should_reopen = _match_record_to_clusters(
            conn, prep["clean_text"], prep["category"], lat, lon, created_dt,
            emb, threshold, radius_m, acute_h, chronic_h, predictor_fn=predictor_fn,
        )

        is_new_cluster = False
        if best_c is None:
            is_new_cluster = True
            cid = _next_cluster_id(conn)
            sev, _ = compute_severity_score(
                prep["clean_text"], prep["category"], lat, lon, emb, hi_embs, lo_embs
            )
            title = engine.generate_cluster_title([prep], emb, lat, lon)
            conn.execute(
                """
                INSERT INTO clusters
                (cluster_id, title, category, anchor_embedding, center_lat, center_lon, status,
                 parent_cluster_id, relation_type, severity_score, priority_score, is_sample, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'Open', NULL, 'root_cause', ?, ?, 0, ?, ?)
                """,
                (cid, title, prep["category"], emb_to_blob(emb), lat, lon, sev, sev, ts_str, ts_str),
            )
            sim = 1.0
            bm25 = 1.0
            dist = 0.0
            t_margin, g_margin, flip_reason = compute_counterfactual(1.0, 0.0, threshold, radius_m, is_anchor=True)
        else:
            cid = best_c["cluster_id"]
            if should_reopen:
                conn.execute("UPDATE clusters SET status='Reopened', updated_at=? WHERE cluster_id=?", (ts_str, cid))
                db.log_audit(conn, "System", req.officer_id, "auto_reopen", cid, "Resolved", "Reopened", "Matching report arrived within reopen window")
            t_margin, g_margin, flip_reason = compute_counterfactual(sim, dist, threshold, radius_m, is_anchor=False)

        rec_id = _next_record_id(conn)
        conn.execute(
            """
            INSERT INTO complaints
            (record_id, cluster_id, officer_id, caller_id, raw_text, clean_text, display_text,
             category, lat, lon, location_unverified, created_at, is_sample, embedding_blob,
             sim_score, bm25_score, cross_enc_score, dist_m, threshold_margin, gps_margin_m,
             flip_reason, match_feedback, rate_limited, needs_clarification, sub_issues_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
            """,
            (
                rec_id, cid, req.officer_id, req.caller_id,
                req.text, prep["clean_text"], prep["display_text"],
                prep["category"], lat, lon, loc_unverified, ts_str,
                emb_to_blob(emb), sim, bm25, cross, dist, t_margin, g_margin,
                flip_reason, 1 if rate_limited else 0,
                1 if prep["needs_clarification"] else 0,
                json.dumps(prep["sub_issues"]),
            ),
        )

        _recompute_cluster_metadata_in_tx(conn, cid)
        _refresh_all_causal_links(conn)

        db.log_audit(
            conn,
            actor_role="Officer" if "Officer" in req.officer_id else "Citizen",
            actor_id=req.officer_id,
            action="intake_new_cluster" if is_new_cluster else "intake_merged_live",
            cluster_id=cid,
            old_value=None,
            new_value=f"{rec_id} (sim={sim:.2f}, dist={dist:.1f}m{', rate_limited' if rate_limited else ''})",
            reason=flip_reason,
        )

    # Fetch hydrated cluster contract for instant reply card
    all_clusters = build_clusters_payload(db, include_records=True)
    target = next((c for c in all_clusters if c["cluster_id"] == cid), None)
    if not target:
        raise HTTPException(status_code=500, detail="Cluster creation consistency failure")

    await _broadcast_update("complaint_created", {"record_id": rec_id, "cluster_id": cid, "is_new_cluster": is_new_cluster, "officer_id": req.officer_id})

    return {
        "record_id": rec_id,
        "cluster_id": cid,
        "is_new_cluster": is_new_cluster,
        "cluster_title": target["title"],
        "category": target["category"],
        "track": target["track"],
        "tier": target["tier"],
        "call_count": target["call_count"],
        "sla_label": target["sla_label"],
        "display_text": prep["display_text"],
        "location_unverified": bool(loc_unverified),
        "resolved_landmark": resolved_landmark,
        "needs_clarification": bool(prep["needs_clarification"]),
        "sub_issues": prep["sub_issues"],
        "rate_limited": rate_limited,
        "sim_score": round(float(sim), 3),
        "bm25_score": round(float(bm25), 3),
        "cross_enc_score": cross,
        "dist_m": round(float(dist), 1),
        "threshold_margin": t_margin,
        "gps_margin_m": g_margin,
        "flip_reason": flip_reason,
        "confidence_margin": conf_margin,
        "parent_cluster_id": target.get("parent_cluster_id"),
        "officers_involved": target["officers_involved"],
        "active_model_version": active_model["version"] if active_model else "v1",
    }


@app.post("/api/recluster")
async def recluster(req: ReclusterRequest):
    STATE["threshold"] = float(req.similarity_threshold)
    STATE["radius_m"] = float(req.radius_m)
    STATE["acute_window_hours"] = float(req.acute_window_hours)

    # Preserve live rows by re-assigning all complaints cleanly under new gates
    engine = get_nlp_engine()
    with db.read_conn() as conn:
        all_rows = [dict(r) for r in conn.execute("SELECT * FROM complaints ORDER BY created_at ASC").fetchall()]

    hi_embs, lo_embs = _get_anchor_embs()
    with db.write_transaction() as conn:
        conn.execute("DELETE FROM complaints")
        conn.execute("DELETE FROM clusters")

        for r in all_rows:
            emb = blob_to_emb(r["embedding_blob"])
            if emb is None:
                emb = engine.encode_one(r["clean_text"])
            created_dt = parse_iso(r["created_at"])
            best_c, sim, bm25, cross, dist, _, _ = _match_record_to_clusters(
                conn, r["clean_text"], r["category"], float(r["lat"]), float(r["lon"]),
                created_dt, emb, req.similarity_threshold, req.radius_m,
                req.acute_window_hours, float(STATE["chronic_window_hours"]),
            )
            if best_c is None:
                cid = _next_cluster_id(conn)
                sev, _ = compute_severity_score(
                    r["clean_text"], r["category"], float(r["lat"]), float(r["lon"]), emb, hi_embs, lo_embs
                )
                title = engine.generate_cluster_title([r], emb, float(r["lat"]), float(r["lon"]))
                conn.execute(
                    """
                    INSERT INTO clusters
                    (cluster_id, title, category, anchor_embedding, center_lat, center_lon, status,
                     parent_cluster_id, relation_type, severity_score, priority_score, is_sample, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'Open', NULL, 'root_cause', ?, ?, ?, ?, ?)
                    """,
                    (cid, title, r["category"], emb_to_blob(emb), float(r["lat"]), float(r["lon"]), sev, sev, int(r["is_sample"]), r["created_at"], r["created_at"]),
                )
                sim, bm25, dist = 1.0, 1.0, 0.0
                t_m, g_m, fl = compute_counterfactual(1.0, 0.0, req.similarity_threshold, req.radius_m, is_anchor=True)
            else:
                cid = best_c["cluster_id"]
                t_m, g_m, fl = compute_counterfactual(sim, dist, req.similarity_threshold, req.radius_m, is_anchor=False)

            conn.execute(
                """
                INSERT INTO complaints
                (record_id, cluster_id, officer_id, caller_id, raw_text, clean_text, display_text,
                 category, lat, lon, location_unverified, created_at, is_sample, embedding_blob,
                 sim_score, bm25_score, cross_enc_score, dist_m, threshold_margin, gps_margin_m,
                 flip_reason, match_feedback, rate_limited, needs_clarification, sub_issues_json,
                 true_cluster_id, true_severity)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["record_id"], cid, r["officer_id"], r["caller_id"], r["raw_text"],
                    r["clean_text"], r["display_text"], r["category"], float(r["lat"]), float(r["lon"]),
                    int(r["location_unverified"]), r["created_at"], int(r["is_sample"]), r["embedding_blob"],
                    sim, bm25, cross, dist, t_m, g_m, fl, r["match_feedback"],
                    int(r["rate_limited"]), int(r["needs_clarification"]), r["sub_issues_json"],
                    r.get("true_cluster_id", ""), r.get("true_severity"),
                ),
            )

        for row in conn.execute("SELECT cluster_id FROM clusters").fetchall():
            _recompute_cluster_metadata_in_tx(conn, row["cluster_id"])
        _refresh_all_causal_links(conn)

        db.log_audit(
            conn, "Dispatcher", "Command Desk", "recluster",
            None, None, f"thr={req.similarity_threshold}, radius={req.radius_m}m, win={req.acute_window_hours}h",
            "Live 3-gate threshold/radius recomputation",
        )

    clusters = build_clusters_payload(db, include_records=True)
    await _broadcast_update("reclustered", {"cluster_count": len(clusters), "threshold": req.similarity_threshold, "radius_m": req.radius_m})
    return {"cluster_count": len(clusters), "threshold": req.similarity_threshold, "radius_m": req.radius_m, "clusters": clusters}


@app.post("/api/demo/reset")
async def demo_reset():
    """Delete ONLY is_sample=false live rows; preserve all 600 seeded sample rows intact."""
    with db.write_transaction() as conn:
        live_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM complaints WHERE is_sample=0").fetchone()["c"])
        conn.execute("DELETE FROM complaints WHERE is_sample=0")
        # Remove any now-empty clusters
        conn.execute(
            "DELETE FROM clusters WHERE cluster_id NOT IN (SELECT DISTINCT cluster_id FROM complaints)"
        )
        for row in conn.execute("SELECT cluster_id FROM clusters").fetchall():
            _recompute_cluster_metadata_in_tx(conn, row["cluster_id"])
        _refresh_all_causal_links(conn)
        db.log_audit(conn, "Admin", "Demo Reset", "demo_reset", None, f"{live_cnt} live rows", "0 live rows", "Preserved all is_sample=true seed records")

    await _broadcast_update("demo_reset", {"deleted_live_rows": live_cnt})
    return {"status": "reset_complete", "deleted_live_rows": live_cnt, "remaining_sample_rows": db.get_complaint_count()}


# ---------------------------------------------------------------------------
# Officer & Dispatcher Controls
# ---------------------------------------------------------------------------
@app.post("/api/clusters/merge")
async def merge_clusters(req: MergeClustersRequest):
    if req.source_cluster_id == req.target_cluster_id:
        raise HTTPException(status_code=400, detail="Source and target clusters must differ.")

    with db.write_transaction() as conn:
        src = conn.execute("SELECT * FROM clusters WHERE cluster_id=?", (req.source_cluster_id,)).fetchone()
        tgt = conn.execute("SELECT * FROM clusters WHERE cluster_id=?", (req.target_cluster_id,)).fetchone()
        if not src or not tgt:
            raise HTTPException(status_code=404, detail="One or both clusters not found.")

        src_anchor = conn.execute("SELECT record_id FROM complaints WHERE cluster_id=? ORDER BY created_at ASC LIMIT 1", (req.source_cluster_id,)).fetchone()
        tgt_anchor = conn.execute("SELECT record_id FROM complaints WHERE cluster_id=? ORDER BY created_at ASC LIMIT 1", (req.target_cluster_id,)).fetchone()

        moved = conn.execute(
            "UPDATE complaints SET cluster_id=?, match_feedback='merged_by_officer' WHERE cluster_id=?",
            (req.target_cluster_id, req.source_cluster_id),
        ).rowcount
        conn.execute("DELETE FROM clusters WHERE cluster_id=?", (req.source_cluster_id,))
        _recompute_cluster_metadata_in_tx(conn, req.target_cluster_id)
        _refresh_all_causal_links(conn)
        db.log_audit(conn, "Officer", req.actor_id, "merge_clusters", req.target_cluster_id, req.source_cluster_id, req.target_cluster_id, req.reason)

    # Record positive training pair for self-learning loop
    if src_anchor and tgt_anchor:
        try:
            record_pair_feedback(db, src_anchor["record_id"], tgt_anchor["record_id"], label=1, source="merge", actor_id=req.actor_id, notes=req.reason)
        except Exception:
            pass

    await _broadcast_update("clusters_merged", {"source": req.source_cluster_id, "target": req.target_cluster_id})
    return {"status": "merged", "moved_records": moved, "target_cluster_id": req.target_cluster_id}


@app.post("/api/records/unmerge")
async def unmerge_record(req: UnmergeRecordRequest):
    engine = get_nlp_engine()
    hi_embs, lo_embs = _get_anchor_embs()
    with db.write_transaction() as conn:
        rec = conn.execute("SELECT * FROM complaints WHERE record_id=?", (req.record_id,)).fetchone()
        if not rec:
            raise HTTPException(status_code=404, detail=f"Record {req.record_id} not found.")
        old_cid = rec["cluster_id"]
        count_in_cluster = int(conn.execute("SELECT COUNT(*) AS c FROM complaints WHERE cluster_id=?", (old_cid,)).fetchone()["c"])
        if count_in_cluster <= 1:
            raise HTTPException(status_code=400, detail="Record is already alone in its cluster.")

        anchor = conn.execute(
            "SELECT record_id FROM complaints WHERE cluster_id=? AND record_id!=? ORDER BY created_at ASC LIMIT 1",
            (old_cid, req.record_id),
        ).fetchone()

        new_cid = _next_cluster_id(conn)
        emb = blob_to_emb(rec["embedding_blob"])
        if emb is None:
            emb = engine.encode_one(rec["clean_text"])
        sev, _ = compute_severity_score(rec["clean_text"], rec["category"], float(rec["lat"]), float(rec["lon"]), emb, hi_embs, lo_embs)
        title = engine.generate_cluster_title([dict(rec)], emb, float(rec["lat"]), float(rec["lon"]))

        conn.execute(
            """
            INSERT INTO clusters
            (cluster_id, title, category, anchor_embedding, center_lat, center_lon, status,
             parent_cluster_id, relation_type, severity_score, priority_score, is_sample, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'Open', NULL, 'root_cause', ?, ?, ?, ?, ?)
            """,
            (new_cid, title, rec["category"], emb_to_blob(emb), float(rec["lat"]), float(rec["lon"]), sev, sev, int(rec["is_sample"]), rec["created_at"], utc_now_iso()),
        )
        conn.execute(
            """
            UPDATE complaints
            SET cluster_id=?, sim_score=1.0, dist_m=0.0, match_feedback='unmerged_by_officer',
                flip_reason='Split into standalone cluster by officer review.'
            WHERE record_id=?
            """,
            (new_cid, req.record_id),
        )
        _recompute_cluster_metadata_in_tx(conn, old_cid)
        _refresh_all_causal_links(conn)
        db.log_audit(conn, "Officer", req.actor_id, "unmerge_record", old_cid, old_cid, new_cid, req.reason)

    # Record negative training pair for self-learning loop
    if anchor:
        try:
            record_pair_feedback(db, req.record_id, anchor["record_id"], label=0, source="unmerge", actor_id=req.actor_id, notes=req.reason)
        except Exception:
            pass

    await _broadcast_update("record_unmerged", {"record_id": req.record_id, "old_cluster_id": old_cid, "new_cluster_id": new_cid})
    return {"status": "unmerged", "record_id": req.record_id, "old_cluster_id": old_cid, "new_cluster_id": new_cid}


@app.patch("/api/clusters/{cluster_id}/status")
async def update_cluster_status(cluster_id: str, req: StatusUpdateRequest):
    with db.write_transaction() as conn:
        row = conn.execute("SELECT status FROM clusters WHERE cluster_id=?", (cluster_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found.")
        old_status = row["status"]
        conn.execute("UPDATE clusters SET status=?, updated_at=? WHERE cluster_id=?", (req.status, utc_now_iso(), cluster_id))
        db.log_audit(conn, "Dispatcher", req.actor_id, "status_change", cluster_id, old_status, req.status, req.reason or f"Updated to {req.status}")

    await _broadcast_update("status_updated", {"cluster_id": cluster_id, "status": req.status})
    return {"cluster_id": cluster_id, "old_status": old_status, "new_status": req.status}


@app.patch("/api/clusters/{cluster_id}/override")
async def override_cluster_priority(cluster_id: str, req: PriorityOverrideRequest):
    with db.write_transaction() as conn:
        row = conn.execute("SELECT severity_score, manual_tier_override FROM clusters WHERE cluster_id=?", (cluster_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found.")
        old_val = row["manual_tier_override"] or "auto"
        new_sev = req.severity_score if req.severity_score is not None else float(row["severity_score"])
        conn.execute(
            "UPDATE clusters SET manual_tier_override=?, severity_score=?, manual_override_reason=?, updated_at=? WHERE cluster_id=?",
            (req.tier, new_sev, req.reason, utc_now_iso(), cluster_id),
        )
        db.log_audit(conn, "Supervisor", req.actor_id, "priority_override", cluster_id, old_val, req.tier, req.reason)

    await _broadcast_update("priority_overridden", {"cluster_id": cluster_id, "tier": req.tier})
    return {"cluster_id": cluster_id, "tier": req.tier, "severity_score": new_sev, "reason": req.reason}


@app.get("/api/audit-logs")
def get_audit_logs(limit: int = Query(default=120, ge=1, le=500)):
    return {"logs": db.get_audit_logs(limit=limit)}


@app.get("/api/tickets/{record_id}")
def lookup_ticket(record_id: str):
    with db.read_conn() as conn:
        row = conn.execute("SELECT * FROM complaints WHERE record_id=?", (record_id.strip().upper(),)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Ticket '{record_id}' not found.")
    clusters = build_clusters_payload(db, include_records=False)
    cluster = next((c for c in clusters if c["cluster_id"] == row["cluster_id"]), None)
    return {
        "record_id": row["record_id"],
        "display_text": row["display_text"],
        "created_at": row["created_at"],
        "officer_id": row["officer_id"],
        "category": row["category"],
        "cluster_id": row["cluster_id"],
        "cluster_title": cluster["title"] if cluster else "",
        "status": cluster["status"] if cluster else "Open",
        "track": cluster["track"] if cluster else "",
        "tier": cluster["tier"] if cluster else "",
        "sla_label": cluster["sla_label"] if cluster else "",
        "call_count": cluster["call_count"] if cluster else 1,
        "flip_reason": row["flip_reason"],
        "threshold_margin": row["threshold_margin"],
        "gps_margin_m": row["gps_margin_m"],
        "sim_score": row["sim_score"],
        "dist_m": row["dist_m"],
        "location_unverified": bool(row["location_unverified"]),
        "is_sample": bool(row["is_sample"]),
    }


# ---------------------------------------------------------------------------
# ML Lifecycle & Shadow-Mode Scorecard Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/feedback/pair")
async def submit_pair_feedback(req: PairFeedbackRequest):
    try:
        res = record_pair_feedback(db, req.rec_a, req.rec_b, req.label, source=req.source, actor_id=req.actor_id, notes=req.notes)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    await _broadcast_update("pair_feedback_recorded", {"rec_a": req.rec_a, "rec_b": req.rec_b, "label": req.label})
    return res


@app.get("/api/active-learning/queue")
def active_learning_queue(limit: int = Query(default=5, ge=1, le=20)):
    return {"queue": get_active_learning_queue(db, limit=limit)}


@app.post("/api/model/retrain")
async def retrain_model():
    try:
        res = retrain_model_version(db, actor_id="Officer/ML Console")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    await _broadcast_update("model_retrained", {"version": res["version"], "status": res["status"], "promoted": res["promoted"]})
    return res


@app.get("/api/model/versions")
def model_versions():
    return {"versions": db.get_model_versions()}


@app.get("/api/model/ablation")
def model_ablation():
    active = db.get_active_model()
    ver = active["version"] if active else "v1"
    pred_fn = make_predictor_from_weights(active["weights"]) if (active and ver != "v1") else None
    return run_ablation_scorecard(
        active_model_version=ver,
        active_threshold=_get_effective_threshold(),
        classifier_predict_fn=pred_fn,
    )


@app.get("/api/model/drift")
def model_drift():
    return detect_vocabulary_drift(db)


@app.get("/api/evaluation/sweep")
def evaluation_sweep():
    return compute_threshold_sweep(
        radius_m=float(STATE["radius_m"]),
        window_hours=float(STATE["acute_window_hours"]),
    )


# ---------------------------------------------------------------------------
# WebSocket Real-Time Multi-Officer Sync
# ---------------------------------------------------------------------------
@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_text(json.dumps({"event": "connected", "timestamp": utc_now_iso()}))
        while True:
            # Keep connection alive; ignore client pings gracefully
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)


# ---------------------------------------------------------------------------
# Static Frontend SPA Serving
# ---------------------------------------------------------------------------
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "CityPulse AI backend running. Frontend index.html not found."})
    return FileResponse(str(index_path))
