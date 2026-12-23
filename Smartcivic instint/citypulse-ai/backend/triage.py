"""CityPulse AI — Dual-Track Reverse Triage Engine (Severity vs Dynamic Frequency)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np

from backend.config import SENSITIVE_ZONES, SLA_LABELS
from backend.nlp_engine import has_active_hazard, has_negated_hazard, haversine_m

HIGH_SEVERITY_ANCHORS = [
    "sparking live electric wire danger electrocution emergency school",
    "strong gas leak smell explosion hazard fire smoke",
    "open uncovered manhole deep sinkhole road collapse life safety",
    "transformer blast fire sparks hospital emergency gate",
    "major burst water main flooding road sinking pavement",
]

LOW_SEVERITY_ANCHORS = [
    "faded paint zebra crossing cosmetic minor scratch",
    "bent park bench loose bollard dirty wall signage",
    "peeling signboard rusty railing trimmed hedge",
    "minor gravel scatter small uneven curb stone",
]

CATEGORY_BASE_SEVERITY: Dict[str, float] = {
    "gas_leak": 0.90,
    "live_wire": 0.88,
    "transformer_blast": 0.90,
    "open_manhole": 0.84,
    "sinking_road": 0.78,
    "pipe_burst": 0.74,
    "power_cut": 0.56,
    "waterlogging": 0.58,
    "traffic_block": 0.48,
    "drainage_block": 0.48,
    "pothole": 0.42,
    "garbage_overflow": 0.36,
    "streetlight_off": 0.34,
    "cosmetic": 0.14,
    "general": 0.25,
}


def parse_iso(ts: str) -> datetime:
    try:
        s = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return datetime.now(timezone.utc)


def compute_sensitive_zone_boost(lat: float, lon: float) -> Tuple[float, str]:
    """Return (boost capped at 0.15, reason note) for nearby school/hospital/railway/highway."""
    best_boost = 0.0
    best_label = ""
    for z in SENSITIVE_ZONES:
        dist = haversine_m(lat, lon, float(z["lat"]), float(z["lon"]))
        if dist <= float(z["radius_m"]):
            b = min(0.15, float(z["boost"]))
            if b > best_boost:
                best_boost = b
                best_label = f"near {z['name']} ({z['type']}, {int(dist)}m)"
    return round(best_boost, 3), best_label


def compute_severity_score(
    text: str,
    category: str,
    lat: float,
    lon: float,
    emb: np.ndarray | None = None,
    high_anchor_embs: np.ndarray | None = None,
    low_anchor_embs: np.ndarray | None = None,
) -> Tuple[float, str]:
    """Compute severity in [0.00, 1.00] using contrastive anchors, negation-checked hazard floor, & zone boost."""
    reasons: List[str] = []
    base = CATEGORY_BASE_SEVERITY.get(category, 0.30)

    # 1. Contrastive semantic anchor shift
    if emb is not None and high_anchor_embs is not None and low_anchor_embs is not None:
        hi = float(np.max(high_anchor_embs @ emb))
        lo = float(np.max(low_anchor_embs @ emb))
        contrast = max(0.0, min(1.0, 0.5 + (hi - lo) * 1.15))
        score = 0.60 * base + 0.40 * contrast
    else:
        score = base

    # 2. Negation-checked hazard override (floor >= 0.80 ONLY when NOT negated in preceding 3 tokens)
    triggered, matched_phrases = has_active_hazard(text)
    if triggered:
        if score < 0.80:
            score = 0.84
        else:
            score = max(score, 0.84)
        reasons.append(f"hazard keyword triggered ({', '.join(matched_phrases[:2])})")
    elif has_negated_hazard(text):
        # Explicitly suppress hazard inflation when citizen said "no fire / not a live wire"
        score = min(score, 0.28)
        reasons.append("negation guard suppressed hazard escalation")

    # 3. Sensitive-zone proximity boost (up to +0.15, capped at 1.0)
    zone_boost, zone_label = compute_sensitive_zone_boost(lat, lon)
    if zone_boost > 0:
        # Don't push explicitly negated cosmetic complaints into P0 just for being near a school
        if has_negated_hazard(text) and category in ("cosmetic", "general"):
            zone_boost = round(zone_boost * 0.25, 3)
        score = min(1.0, score + zone_boost)
        reasons.append(f"sensitive zone boost (+{zone_boost:.2f} {zone_label})")

    if not reasons:
        reasons.append(f"baseline severity for category '{category}'")

    return round(max(0.0, min(1.0, score)), 3), "; ".join(reasons)


def compute_dynamic_cutoffs(cluster_sizes: List[int]) -> Tuple[int, int]:
    """Never hardcode volume cutoffs: derive P80 / P50 dynamically from active cluster distribution."""
    if not cluster_sizes:
        return 3, 2
    arr = np.asarray(cluster_sizes, dtype=np.float32)
    high_cutoff = max(3, int(round(float(np.percentile(arr, 80)))))
    med_cutoff = max(2, int(round(float(np.percentile(arr, 50)))))
    return high_cutoff, med_cutoff


def compute_cluster_metrics(
    records: List[Dict[str, Any]],
    center_lat: float,
    center_lon: float,
    now_dt: datetime | None = None,
) -> Dict[str, Any]:
    """Compute spatial spread (m), arrival burst rate (/hr), and oldest pending age (days)."""
    if not records:
        return {"spatial_spread_m": 0.0, "burst_rate_per_hour": 0.0, "age_days": 0.0}

    dists = [haversine_m(center_lat, center_lon, float(r["lat"]), float(r["lon"])) for r in records]
    spatial_spread_m = round(float(np.mean(dists)), 1)

    times = sorted(parse_iso(r["created_at"]) for r in records)
    span_hours = max(0.5, (times[-1] - times[0]).total_seconds() / 3600.0)
    burst_rate = round(len(records) / span_hours, 2)

    ref_now = now_dt or max(times[-1], datetime(2026, 12, 22, 18, 0, 0, tzinfo=timezone.utc))
    oldest_age_days = max(0.0, (ref_now - times[0]).total_seconds() / 86400.0)

    return {
        "spatial_spread_m": spatial_spread_m,
        "burst_rate_per_hour": burst_rate,
        "age_days": round(oldest_age_days, 2),
    }


def evaluate_dual_track(
    call_count: int,
    eff_severity: float,
    severity_reason: str,
    location_risk: float,
    spatial_spread_m: float,
    burst_rate_per_hour: float,
    age_days: float,
    high_cutoff: int,
    med_cutoff: int,
    max_cluster_size: int,
    status: str = "Open",
    manual_tier_override: str | None = None,
) -> Dict[str, Any]:
    """Route cluster onto Track 1 (Immediate Action) or Track 2 (Systemic/Routine)."""
    if call_count >= high_cutoff:
        freq_tier = "High"
    elif call_count >= med_cutoff:
        freq_tier = "Medium"
    else:
        freq_tier = "Low"

    freq_norm = round(min(1.0, call_count / max(1.0, float(max_cluster_size))), 3)
    geo_density = round(max(0.1, min(1.0, 1.0 - (spatial_spread_m / 450.0))), 3)

    # Pending age boost applies to open/reopened systemic issues (+0.02/day, cap +0.30)
    age_boost = 0.0
    if status in ("Open", "Reopened") and age_days >= 1.0:
        age_boost = round(min(0.30, age_days * 0.02), 3)

    if manual_tier_override:
        tier = manual_tier_override
        track = "Track 1: Immediate Action" if tier.startswith("P0") else "Track 2: Systemic Improvement" if tier.startswith("P1") else "Track 2: Routine Maintenance"
        reason = f"manual supervisor override -> {tier}"
    elif eff_severity >= 0.75:
        track = "Track 1: Immediate Action"
        tier = "P0 - Major Crisis" if call_count >= 5 else "P0 - Emergency Override"
        reason = f"{severity_reason} (Track 1 bypasses volume={call_count})"
    elif freq_tier == "High" or burst_rate_per_hour >= 3.0:
        track = "Track 2: Systemic Improvement"
        tier = "P1 - Chronic Hotspot"
        reason = f"dynamic volume tier={freq_tier} (cutoff P80={high_cutoff}), burst={burst_rate_per_hour}/hr"
    else:
        track = "Track 2: Routine Maintenance"
        tier = "P2 - Standard SLA"
        reason = f"standard volume={call_count} (below P80={high_cutoff}) and severity={eff_severity:.2f}"

    # Composite priority score in [0, 1]
    priority_score = (
        0.50 * eff_severity
        + 0.25 * freq_norm
        + 0.15 * geo_density
        + 0.10 * min(1.0, location_risk / 0.15 if location_risk > 0 else 0.0)
        + age_boost
    )
    if eff_severity >= 0.75:
        priority_score = max(priority_score, 0.85)
    priority_score = round(max(0.0, min(1.0, priority_score)), 3)

    return {
        "track": track,
        "tier": tier,
        "frequency_tier": freq_tier,
        "priority_score": priority_score,
        "sla_label": SLA_LABELS.get(tier, "Standard municipal SLA"),
        "priority_breakdown": {
            "freq_norm": freq_norm,
            "geo_density": geo_density,
            "eff_severity": round(eff_severity, 3),
            "location_risk": round(location_risk, 3),
            "age_boost": age_boost,
            "reason": reason,
        },
    }
