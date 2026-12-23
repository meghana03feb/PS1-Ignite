"""CityPulse AI — Counterfactual Boundary Proof & Symptom-to-Root-Cause Backtracking."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from backend.config import CAUSAL_LINKS, CAUSAL_MAX_DIST_M, CAUSAL_MAX_LAG_HOURS
from backend.nlp_engine import haversine_m
from backend.triage import parse_iso


def compute_counterfactual(
    sim_score: float,
    dist_m: float,
    threshold: float,
    radius_m: float,
    is_anchor: bool = False,
) -> Tuple[float, float, str]:
    """Compute exact threshold/GPS flip margins and human-readable counterfactual proof."""
    if is_anchor:
        return (
            round(max(0.0, 1.0 - threshold), 3),
            round(radius_m, 1),
            "Anchor seed record defining this incident cluster.",
        )

    threshold_margin = round(sim_score - threshold, 3)
    gps_margin_m = round(radius_m - dist_m, 1)

    if threshold_margin >= 0 and gps_margin_m >= 0:
        t_flip = round(threshold_margin + 0.01, 2)
        g_flip = int(round(gps_margin_m + 1.0))
        flip_reason = f"Raising threshold by +{t_flip:.2f} or moving +{g_flip} m farther splits this match."
    elif threshold_margin < 0:
        t_need = round(abs(threshold_margin), 2)
        flip_reason = f"Below similarity gate by {t_need:.2f}; lowering threshold enables merge."
    else:
        g_over = int(round(abs(gps_margin_m)))
        flip_reason = f"Beyond GPS radius by +{g_over} m; expanding radius enables merge."

    return threshold_margin, gps_margin_m, flip_reason


def detect_causal_links(clusters: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Backtrack downstream symptom clusters to earlier nearby root-cause clusters.

    Rule: dist <= 400 m AND 0 < (t_symptom - t_root) <= 3 hrs AND CAUSAL_LINKS[root_cat] contains symptom_cat.
    Returns mapping: cluster_id -> {parent_cluster_id, relation_type, linked_symptom_ids}.
    """
    result: Dict[str, Dict[str, Any]] = {
        c["cluster_id"]: {
            "parent_cluster_id": None,
            "relation_type": "root_cause",
            "linked_symptom_ids": [],
        }
        for c in clusters
    }

    # Sort chronologically by earliest record timestamp
    ordered = sorted(
        clusters,
        key=lambda c: parse_iso(c.get("created_at", "2026-01-01T00:00:00Z")),
    )

    for i, root_c in enumerate(ordered):
        root_cat = root_c["category"]
        downstream_cats = CAUSAL_LINKS.get(root_cat, [])
        if not downstream_cats:
            continue
        root_t = parse_iso(root_c["created_at"])

        for sym_c in ordered[i + 1:]:
            if sym_c["cluster_id"] == root_c["cluster_id"]:
                continue
            sym_cat = sym_c["category"]
            if sym_cat not in downstream_cats:
                continue

            # Skip if already assigned a closer/earlier direct parent
            if result[sym_c["cluster_id"]]["parent_cluster_id"] is not None:
                continue

            sym_t = parse_iso(sym_c["created_at"])
            lag_hours = (sym_t - root_t).total_seconds() / 3600.0
            if not (0.0 < lag_hours <= CAUSAL_MAX_LAG_HOURS):
                continue

            dist = haversine_m(
                float(root_c["center_lat"]),
                float(root_c["center_lon"]),
                float(sym_c["center_lat"]),
                float(sym_c["center_lon"]),
            )
            if dist <= CAUSAL_MAX_DIST_M:
                result[sym_c["cluster_id"]]["parent_cluster_id"] = root_c["cluster_id"]
                result[sym_c["cluster_id"]]["relation_type"] = "causal_symptom"
                result[root_c["cluster_id"]]["linked_symptom_ids"].append(sym_c["cluster_id"])

    return result
