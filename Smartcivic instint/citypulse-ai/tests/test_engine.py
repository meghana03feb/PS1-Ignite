"""CityPulse AI — Core NLP, Triage, Counterfactual & Root-Cause Unit Tests."""
from __future__ import annotations

import numpy as np

from backend.config import LANDMARKS
from backend.nlp_engine import (
    expand_abbreviations,
    get_nlp_engine,
    has_active_hazard,
    has_negated_hazard,
    haversine_m,
    redact_pii,
)
from backend.root_cause import compute_counterfactual, detect_causal_links
from backend.triage import HIGH_SEVERITY_ANCHORS, LOW_SEVERITY_ANCHORS, compute_severity_score


def test_pii_masking_and_abbreviation_expansion():
    raw = "Water pipe burst nr Main Bakery rd, opp bus st. Call +91 98480 12345 or email ravi.k@example.com"
    masked = redact_pii(raw)
    assert "98480" not in masked
    assert "ravi.k@example.com" not in masked
    assert "[PHONE_REDACTED]" in masked
    assert "[EMAIL_REDACTED]" in masked

    expanded = expand_abbreviations("elec wire nr school rd opp st")
    assert "electric" in expanded
    assert "near" in expanded
    assert "road" in expanded
    assert "opposite" in expanded
    assert "street" in expanded


def test_semantic_duplicate_grouping_vs_gps_separation():
    engine = get_nlp_engine()
    p1 = engine.preprocess("Sinking road near Main Bakery corner")
    p2 = engine.preprocess("Flooded curb from water pipe burst near Main Bakery")
    e1 = engine.encode_one(p1["clean_text"])
    e2 = engine.encode_one(p2["clean_text"])
    dense_sim = float(np.dot(e1, e2))
    assert dense_sim >= 0.50, f"Expected semantic bridge similarity >= 0.50, got {dense_sim}"

    # Identical text 6+ km apart must fail GPS gate (> 350m)
    beach = LANDMARKS["beach road plaza"]
    madhu = LANDMARKS["madhurawada depot"]
    dist = haversine_m(beach[0], beach[1], madhu[0], madhu[1])
    assert dist > 4000.0, f"Expected >4km separation, got {dist}m"


def test_exact_id_trap_penalizes_bm25_and_hybrid():
    engine = get_nlp_engine()
    t1 = engine.preprocess("Drainage block overflowing in Lane 4 Dwarka Nagar")["clean_text"]
    t2 = engine.preprocess("Drainage block overflowing in Lane 14 Dwarka Nagar")["clean_text"]
    s_bm25 = engine.bm25_pair_score(t1, t2)
    hyb = engine.hybrid_score(0.92, s_bm25, t1, t2)
    assert hyb < 0.50, f"Exact ID mismatch (Lane 4 vs Lane 14) must penalize hybrid score, got {hyb}"


def test_negation_guard_vs_life_safety_p0_override():
    engine = get_nlp_engine()
    hi = engine.encode_batch(HIGH_SEVERITY_ANCHORS)
    lo = engine.encode_batch(LOW_SEVERITY_ANCHORS)

    neg_text = "no fire or gas leak here, just a loose plastic cover"
    assert has_negated_hazard(neg_text) is True
    assert has_active_hazard(neg_text)[0] is False
    neg_sev, _ = compute_severity_score(
        neg_text, "cosmetic", LANDMARKS["siripuram circle"][0], LANDMARKS["siripuram circle"][1],
        engine.encode_one(neg_text), hi, lo,
    )
    assert neg_sev < 0.50, f"Negated hazard must NOT trigger P0, got {neg_sev}"

    # Sparking electric cable outside school -> size-1 P0 override (>= 0.80)
    sch_lat, sch_lon = LANDMARKS["st marys school"]
    p0_text = "sparking electric cable dangling outside school gate"
    assert has_active_hazard(p0_text)[0] is True
    p0_sev, reason = compute_severity_score(
        p0_text, "live_wire", sch_lat, sch_lon, engine.encode_one(p0_text), hi, lo
    )
    assert p0_sev >= 0.85, f"Expected life-safety P0 override >= 0.85, got {p0_sev}"
    assert "sensitive zone" in reason.lower()


def test_counterfactual_margins_and_causal_backtracking():
    t_m, g_m, flip = compute_counterfactual(sim_score=0.84, dist_m=45.0, threshold=0.74, radius_m=350.0)
    assert t_m == 0.10
    assert g_m == 305.0
    assert "+0.11" in flip and "+306 m" in flip

    mb_lat, mb_lon = LANDMARKS["main bakery"]
    clusters = [
        {"cluster_id": "CL-A", "category": "pipe_burst", "center_lat": mb_lat, "center_lon": mb_lon, "created_at": "2026-12-22T09:00:00Z"},
        {"cluster_id": "CL-B", "category": "waterlogging", "center_lat": mb_lat + 0.0005, "center_lon": mb_lon + 0.0003, "created_at": "2026-12-22T09:20:00Z"},
        {"cluster_id": "CL-C", "category": "traffic_block", "center_lat": mb_lat + 0.0009, "center_lon": mb_lon + 0.0006, "created_at": "2026-12-22T09:45:00Z"},
    ]
    links = detect_causal_links(clusters)
    assert links["CL-B"]["parent_cluster_id"] == "CL-A"
    assert links["CL-B"]["relation_type"] == "causal_symptom"
    assert links["CL-C"]["parent_cluster_id"] == "CL-A"
    assert set(links["CL-A"]["linked_symptom_ids"]) == {"CL-B", "CL-C"}
