"""CityPulse AI — Closed-Loop Self-Learning (v1 -> v2), Active Learning & Drift Guard."""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import (
    DEFAULT_RADIUS_M,
    SEED_CSV_PATH,
    get_feature_columns,
)
from backend.db import Database, blob_to_emb, utc_now_iso
from backend.evaluation import evaluate_engine, load_heldout_ids, load_heldout_records
from backend.nlp_engine import get_nlp_engine, haversine_m, tokenize
from backend.triage import parse_iso


def build_feature_dict(
    dense_sim: float,
    bm25_overlap: float,
    dist_m: float,
    time_gap_min: float,
    negation_flag: int,
    same_category: int,
    cross_enc_score: Optional[float] = None,
) -> Dict[str, float]:
    d = {
        "dense_sim": round(float(dense_sim), 5),
        "bm25_overlap": round(float(bm25_overlap), 5),
        "dist_m": round(float(dist_m), 2),
        "time_gap_min": round(float(time_gap_min), 2),
        "negation_flag": float(int(bool(negation_flag))),
        "same_category": float(int(bool(same_category))),
    }
    if cross_enc_score is not None:
        d["cross_enc_score"] = round(float(cross_enc_score), 5)
    return d


def vectorize_features(feat_dict: Dict[str, float], columns: List[str] | None = None) -> np.ndarray:
    cols = columns or get_feature_columns(include_reranker=False)
    return np.asarray([float(feat_dict.get(c, 0.0)) for c in cols], dtype=np.float32)


def make_predictor_from_weights(weights: Dict[str, Any]) -> Optional[Callable]:
    """Reconstruct pure-NumPy calibrated LogisticRegression probability predictor from stored JSON."""
    if not weights or "coef" not in weights or "mean" not in weights or "scale" not in weights:
        return None
    coef = np.asarray(weights["coef"], dtype=np.float64)
    intercept = float(weights["intercept"])
    mean = np.asarray(weights["mean"], dtype=np.float64)
    scale = np.asarray(weights["scale"], dtype=np.float64)
    scale = np.where(scale > 1e-9, scale, 1.0)
    cols = weights.get("feature_columns", get_feature_columns(include_reranker=False))

    def _predict(**kwargs) -> float:
        x = np.asarray([float(kwargs.get(c, 0.0)) for c in cols], dtype=np.float64)
        z = (x - mean) / scale
        logit = float(np.dot(coef, z) + intercept)
        logit = max(-30.0, min(30.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    return _predict


def compute_pair_features(db: Database, rec_a: str, rec_b: str) -> Dict[str, Any]:
    """Compute exact frozen feature snapshot for any two complaint records."""
    engine = get_nlp_engine()
    with db.read_conn() as conn:
        ra = conn.execute("SELECT * FROM complaints WHERE record_id=?", (rec_a,)).fetchone()
        rb = conn.execute("SELECT * FROM complaints WHERE record_id=?", (rec_b,)).fetchone()
    if not ra or not rb:
        raise ValueError(f"Record not found: {rec_a} or {rec_b}")

    ea = blob_to_emb(ra["embedding_blob"])
    eb = blob_to_emb(rb["embedding_blob"])
    if ea is None:
        ea = engine.encode_one(ra["clean_text"])
    if eb is None:
        eb = engine.encode_one(rb["clean_text"])

    dense_sim = float(np.dot(ea, eb))
    bm25 = engine.bm25_pair_score(ra["clean_text"], rb["clean_text"])
    dist_m = haversine_m(float(ra["lat"]), float(ra["lon"]), float(rb["lat"]), float(rb["lon"]))
    gap_min = abs((parse_iso(ra["created_at"]) - parse_iso(rb["created_at"])).total_seconds()) / 60.0
    neg_flag = 1 if (engine.preprocess(ra["raw_text"])["negation_flag"] or engine.preprocess(rb["raw_text"])["negation_flag"]) else 0
    same_cat = 1 if ra["category"] == rb["category"] else 0

    return build_feature_dict(dense_sim, bm25, dist_m, gap_min, neg_flag, same_cat)


def record_pair_feedback(
    db: Database,
    rec_a: str,
    rec_b: str,
    label: int,
    source: str = "officer_action",
    actor_id: str = "Officer A",
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Store officer Merge/Unmerge/Active Learning pair label with frozen feature snapshot.

    Note: If either record is in data/heldout_ids.json, we mark its inclusion status clearly
    and NEVER pass it into LogisticRegression.fit().
    """
    heldout = load_heldout_ids()
    blocked_heldout = (rec_a in heldout) or (rec_b in heldout)
    feats = compute_pair_features(db, rec_a, rec_b)

    with db.write_transaction() as conn:
        cur = conn.execute(
            """
            INSERT INTO pair_feedback (rec_a, rec_b, label, features_json, source, actor_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (rec_a, rec_b, int(label), json.dumps(feats), source, actor_id, utc_now_iso()),
        )
        fb_id = cur.lastrowid
        db.log_audit(
            conn,
            actor_role="Officer",
            actor_id=actor_id,
            action="pair_feedback",
            cluster_id=None,
            old_value=f"{rec_a}<->{rec_b}",
            new_value=f"label={label} ({source}){' [HELDOUT_EXCLUDED_FROM_FIT]' if blocked_heldout else ''}",
            reason=notes or f"Recorded {source} pair label",
        )
    return {
        "id": fb_id,
        "rec_a": rec_a,
        "rec_b": rec_b,
        "label": int(label),
        "source": source,
        "excluded_from_training_heldout": blocked_heldout,
        "features": feats,
    }


def get_clean_training_arrays(db: Database) -> Tuple[np.ndarray, np.ndarray, List[str], int]:
    """Build (X_train, y_train, pair_ids, excluded_heldout_count) strictly excluding heldout_ids.json."""
    heldout = load_heldout_ids()
    cols = get_feature_columns(include_reranker=False)
    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    ids: List[str] = []
    excluded = 0

    with db.read_conn() as conn:
        rows = conn.execute("SELECT * FROM pair_feedback ORDER BY id ASC").fetchall()

    for r in rows:
        if r["rec_a"] in heldout or r["rec_b"] in heldout:
            excluded += 1
            continue
        feats = json.loads(r["features_json"])
        X_rows.append(vectorize_features(feats, cols))
        y_rows.append(int(r["label"]))
        ids.append(f"{r['rec_a']}::{r['rec_b']}")

    if not X_rows:
        return np.zeros((0, len(cols)), dtype=np.float32), np.zeros((0,), dtype=np.int32), [], excluded
    return np.vstack(X_rows), np.asarray(y_rows, dtype=np.int32), ids, excluded


def get_active_learning_queue(db: Database, limit: int = 5) -> List[Dict[str, Any]]:
    """Return top-K most uncertain nearby complaint pairs ranked by |p - 0.5| and dense/BM25 disagreement."""
    engine = get_nlp_engine()
    heldout = load_heldout_ids()
    active_model = db.get_active_model()
    predict_fn = make_predictor_from_weights(active_model["weights"]) if active_model else None

    with db.read_conn() as conn:
        labeled_pairs = {
            tuple(sorted((r["rec_a"], r["rec_b"])))
            for r in conn.execute("SELECT rec_a, rec_b FROM pair_feedback").fetchall()
        }
        rows = conn.execute(
            """
            SELECT record_id, cluster_id, display_text, clean_text, category, lat, lon, created_at, embedding_blob, is_sample
            FROM complaints
            ORDER BY created_at DESC
            LIMIT 140
            """
        ).fetchall()

    # Keep only non-heldout records so officer labeling directly feeds clean training
    recs = [dict(r) for r in rows if r["record_id"] not in heldout]
    embs = []
    for r in recs:
        _e = blob_to_emb(r["embedding_blob"])
        embs.append(_e if _e is not None else engine.encode_one(r["clean_text"]))

    candidates: List[Dict[str, Any]] = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            key = tuple(sorted((recs[i]["record_id"], recs[j]["record_id"])))
            if key in labeled_pairs:
                continue
            dist = haversine_m(recs[i]["lat"], recs[i]["lon"], recs[j]["lat"], recs[j]["lon"])
            if dist > 650.0:
                continue
            gap_min = abs((parse_iso(recs[i]["created_at"]) - parse_iso(recs[j]["created_at"])).total_seconds()) / 60.0
            if gap_min > 4320.0:
                continue

            dense = float(np.dot(embs[i], embs[j]))
            if dense < 0.35:
                continue
            bm25 = engine.bm25_pair_score(recs[i]["clean_text"], recs[j]["clean_text"])
            same_cat = 1 if recs[i]["category"] == recs[j]["category"] else 0

            if predict_fn is not None:
                prob = predict_fn(
                    dense_sim=dense, bm25_overlap=bm25, dist_m=dist,
                    time_gap_min=gap_min, negation_flag=0, same_category=same_cat,
                )
            else:
                prob = engine.hybrid_score(dense, bm25, recs[i]["clean_text"], recs[j]["clean_text"])

            uncertainty = abs(prob - 0.5)
            disagreement = abs(dense - bm25)
            score = uncertainty - 0.18 * disagreement

            # Human-readable uncertainty explanation
            reasons = []
            if dense >= 0.60 and dist > DEFAULT_RADIUS_M:
                reasons.append(f"High meaning match ({dense:.2f}) but {int(dist)} m apart")
            elif dense >= 0.55 and bm25 < 0.25:
                reasons.append(f"Dense ({dense:.2f}) vs BM25 ({bm25:.2f}) disagree — paraphrase or ID trap")
            elif abs(prob - 0.5) < 0.15:
                reasons.append(f"Borderline confidence ({prob:.2f}) right on decision boundary")
            else:
                reasons.append(f"Moderate match ({dense:.2f}) within {int(dist)} m")

            candidates.append(
                {
                    "rec_a": recs[i]["record_id"],
                    "rec_b": recs[j]["record_id"],
                    "text_a": recs[i]["display_text"],
                    "text_b": recs[j]["display_text"],
                    "cluster_a": recs[i]["cluster_id"],
                    "cluster_b": recs[j]["cluster_id"],
                    "category_a": recs[i]["category"],
                    "category_b": recs[j]["category"],
                    "dense_sim": round(dense, 3),
                    "bm25_score": round(bm25, 3),
                    "dist_m": round(dist, 1),
                    "predicted_prob": round(prob, 3),
                    "uncertainty_rank": round(score, 4),
                    "why_uncertain": "; ".join(reasons),
                }
            )

    candidates.sort(key=lambda c: c["uncertainty_rank"])
    return candidates[:limit]


def retrain_model_version(db: Database, actor_id: str = "ML Ops") -> Dict[str, Any]:
    """Fit <1s CPU LogisticRegression, evaluate on locked held-out split, enforce regression guard."""
    t0 = time.monotonic()
    X_train, y_train, _, excluded_heldout = get_clean_training_arrays(db)

    if len(y_train) < 6 or len(set(y_train.tolist())) < 2:
        raise ValueError(
            f"Need at least 6 clean non-heldout feedback pairs spanning both classes (0 & 1). "
            f"Currently have {len(y_train)} pairs across {sorted(set(y_train.tolist()))}."
        )

    cols = get_feature_columns(include_reranker=False)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
    pipe.fit(X_train, y_train)

    scaler: StandardScaler = pipe.named_steps["standardscaler"]
    clf: LogisticRegression = pipe.named_steps["logisticregression"]
    weights = {
        "feature_columns": cols,
        "mean": [round(float(x), 6) for x in scaler.mean_],
        "scale": [round(float(x), 6) for x in scaler.scale_],
        "coef": [round(float(x), 6) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
    }
    predict_fn = make_predictor_from_weights(weights)

    # Evaluate on locked held-out split
    heldout_recs, heldout_embs = load_heldout_records()
    eval_res = evaluate_engine(
        heldout_recs,
        heldout_embs,
        mode="citypulse_full",
        threshold=0.50,
        classifier_predict_fn=predict_fn,
    )
    new_f1 = float(eval_res["pairwise_f1"])

    active = db.get_active_model()
    active_f1 = float(active["heldout_f1"]) if active else 0.0
    versions = db.get_model_versions()
    next_num = len(versions) + 1
    new_version = f"v{next_num}"

    promoted = new_f1 >= active_f1
    status = "active" if promoted else "rejected_regression"

    with db.write_transaction() as conn:
        if promoted:
            conn.execute("UPDATE model_versions SET status='archived' WHERE status='active'")
        conn.execute(
            """
            INSERT INTO model_versions
            (version, weights_json, decision_threshold, heldout_f1, bcubed_f1, purity, ari, p0_recall, status, training_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_version,
                json.dumps(weights),
                0.50,
                new_f1,
                float(eval_res["bcubed_f1"]),
                float(eval_res["purity"]),
                float(eval_res["ari"]),
                float(eval_res["p0_recall"]),
                status,
                int(len(y_train)),
                utc_now_iso(),
            ),
        )
        db.log_audit(
            conn,
            actor_role="ML Pipeline",
            actor_id=actor_id,
            action="model_retrain_promoted" if promoted else "model_retrain_rolled_back",
            cluster_id=None,
            old_value=f"{active['version'] if active else 'none'} (F1={active_f1:.4f})",
            new_value=f"{new_version} (F1={new_f1:.4f}, status={status})",
            reason=f"Trained on {len(y_train)} clean pairs (excluded {excluded_heldout} heldout pairs).",
        )

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    return {
        "version": new_version,
        "status": status,
        "promoted": promoted,
        "training_count": int(len(y_train)),
        "excluded_heldout_count": excluded_heldout,
        "previous_active_version": active["version"] if active else None,
        "previous_active_f1": active_f1,
        "new_heldout_f1": new_f1,
        "bcubed_f1": eval_res["bcubed_f1"],
        "purity": eval_res["purity"],
        "ari": eval_res["ari"],
        "p0_recall": eval_res["p0_recall"],
        "elapsed_ms": elapsed_ms,
        "weights": weights,
    }


def detect_vocabulary_drift(db: Database) -> Dict[str, Any]:
    """Compare live incoming token distribution against seeded baseline vocabulary."""
    stop = {"the", "and", "near", "opp", "road", "street", "phone", "email", "redacted", "for", "with"}
    seed_counts: Counter = Counter()
    if SEED_CSV_PATH.exists():
        with SEED_CSV_PATH.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for tok in tokenize(row["raw_text"]):
                    if len(tok) >= 3 and tok not in stop:
                        seed_counts[tok] += 1

    with db.read_conn() as conn:
        live_rows = conn.execute("SELECT clean_text FROM complaints WHERE is_sample=0").fetchall()

    live_counts: Counter = Counter()
    for r in live_rows:
        for tok in tokenize(r["clean_text"]):
            if len(tok) >= 3 and tok not in stop:
                live_counts[tok] += 1

    total_live = max(1, sum(live_counts.values()))
    total_seed = max(1, sum(seed_counts.values()))

    surging = []
    for tok, cnt in live_counts.most_common(40):
        live_rate = cnt / total_live
        seed_rate = seed_counts.get(tok, 0) / total_seed
        if live_rate > max(0.02, seed_rate * 3.0) and cnt >= 2:
            surging.append(
                {
                    "token": tok,
                    "live_count": cnt,
                    "seed_count": seed_counts.get(tok, 0),
                    "drift_ratio": round(live_rate / max(seed_rate, 0.001), 2),
                }
            )

    return {
        "live_complaint_count": len(live_rows),
        "seed_vocab_size": len(seed_counts),
        "drift_detected": len(surging) > 0,
        "surging_tokens": surging[:10],
        "status": "Review Recommended" if surging else "Stable Baseline",
    }
