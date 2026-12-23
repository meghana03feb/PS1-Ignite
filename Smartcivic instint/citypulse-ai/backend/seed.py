"""CityPulse AI — Deterministic 600-Record Seed Generator & Held-Out Lock."""
from __future__ import annotations

import csv
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from backend.config import (
    HELDOUT_IDS_PATH,
    LANDMARKS,
    SEED_CSV_PATH,
    SEED_EMBEDDINGS_PATH,
)

# Fixed reference time close to demo window so active clusters stay "fresh"
BASE_NOW = datetime(2026, 12, 22, 18, 0, 0, tzinfo=timezone.utc)


def _jitter_gps(lat: float, lon: float, max_meters: float, rng: random.Random) -> Tuple[float, float]:
    """Offset (lat, lon) uniformly inside a circle of radius max_meters."""
    angle = rng.uniform(0, 2 * math.pi)
    radius_m = max_meters * math.sqrt(rng.uniform(0.0, 1.0))
    dlat = (radius_m * math.cos(angle)) / 111_320.0
    dlon = (radius_m * math.sin(angle)) / (111_320.0 * max(0.1, math.cos(math.radians(lat))))
    return round(lat + dlat, 6), round(lon + dlon, 6)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_seed_dataset(seed: int = 42) -> Tuple[List[Dict], List[str]]:
    """Build exactly 600 deterministic civic complaints with ground-truth stress cases."""
    rng = random.Random(seed)
    rows: List[Dict] = []
    heldout_ids: List[str] = []
    seq = 1

    def add_row(
        text: str,
        lat: float | None,
        lon: float | None,
        created_at: datetime,
        category: str,
        officer_id: str | None = None,
        caller_id: str | None = None,
        true_cluster_id: str = "",
        true_severity: float = 0.35,
        is_heldout: bool = False,
        landmark_hint: str = "",
    ) -> str:
        nonlocal seq
        rec_id = f"REC-{seq:04d}"
        seq += 1
        off = officer_id or rng.choice(["Officer A", "Officer B", "Officer C", "Citizen Portal"])
        call = caller_id or f"CALL-{1000 + seq}"
        rows.append(
            {
                "record_id": rec_id,
                "officer_id": off,
                "caller_id": call,
                "raw_text": text,
                "category": category,
                "lat": "" if lat is None else f"{lat:.6f}",
                "lon": "" if lon is None else f"{lon:.6f}",
                "landmark_hint": landmark_hint,
                "created_at": _iso(created_at),
                "is_sample": "true",
                "true_cluster_id": true_cluster_id,
                "true_severity": f"{true_severity:.2f}",
                "true_category": category,
                "is_heldout": "true" if is_heldout else "false",
            }
        )
        if is_heldout:
            heldout_ids.append(rec_id)
        return rec_id

    # ------------------------------------------------------------------
    # GROUP A: Acute Burst + Causal Chain #1 — Main Bakery (36 calls)
    # pipe_burst (t=0) -> waterlogging (t=+20m) -> traffic_block (t=+45m)
    # Plus paraphrased semantic duplicates with minimal keyword overlap!
    # ------------------------------------------------------------------
    mb_lat, mb_lon = LANDMARKS["main bakery"]
    t_mb = BASE_NOW - timedelta(hours=2, minutes=15)
    pipe_burst_texts = [
        "Major water pipe burst gushing near Main Bakery corner",
        "Road is sinking nr Main Bakery, muddy sinkhole forming",
        "Flooded curb outside Main Bakery from broken water main",
        "Underground supply line ruptured opposite Main Bakery",
        "Heavy water spraying out of cracked pipe by Main Bakery",
        "Broken drinking water pipeline flooding Main Bakery rd",
        "Drinking water main leak pooling fast near Main Bakery",
        "Water gusher tearing up pavement at Main Bakery",
        "Burst water pipe causing muddy sinkhole opp Main Bakery",
        "Sinking road edge right beside Main Bakery water leak",
        "Pipeline rupture soaking entire footpath near Main Bakery",
        "Huge water main burst, call me at 9876543210 — Main Bakery",
    ]
    for i, txt in enumerate(pipe_burst_texts):
        la, lo = _jitter_gps(mb_lat, mb_lon, 65, rng)
        add_row(
            txt, la, lo, t_mb + timedelta(minutes=i * 2),
            "pipe_burst",
            officer_id="Officer A" if i % 2 == 0 else "Officer B",
            true_cluster_id="GT-MB-PIPE",
            true_severity=0.88,
            is_heldout=(i < 6),
        )

    waterlog_texts = [
        "Knee deep water standing on road nr Main Bakery bus stop",
        "Entire street flooded near Main Bakery, ankle deep water",
        "Heavy water accumulation blocking entrance to Main Bakery",
        "Stagnant waterlogging spilling across lanes at Main Bakery",
        "Submerged road section 90m east of Main Bakery junction",
        "Water pooling badly around scooters parked nr Main Bakery",
        "Road completely flooded past Main Bakery crosswalk",
        "Standing muddy water turning Main Bakery rd impassable",
        "Deep waterlogging after leak near Main Bakery side lane",
        "Street submerged curb to curb opposite Main Bakery",
        "Waterlogged stretch slowing buses outside Main Bakery",
        "Deep standing water outside Main Bakery bakery row",
    ]
    for i, txt in enumerate(waterlog_texts):
        la, lo = _jitter_gps(mb_lat + 0.00055, mb_lon + 0.00045, 55, rng)
        add_row(
            txt, la, lo, t_mb + timedelta(minutes=25 + i * 3),
            "waterlogging",
            true_cluster_id="GT-MB-FLOOD",
            true_severity=0.68,
            is_heldout=(i < 5),
        )

    traffic_texts = [
        "Complete traffic block outside Main Bakery, cars stranded",
        "Bumper to bumper gridlock near Main Bakery signal",
        "Traffic jam extending 400m from Main Bakery turn",
        "Commuters stuck at complete standstill near Main Bakery",
        "Lane blocked by stalled vehicles at Main Bakery junction",
        "Choked intersection nr Main Bakery, zero vehicle movement",
        "Heavy trf jam piling up opp Main Bakery",
        "Route jammed with honking buses outside Main Bakery",
        "Traffic snarled badly near Main Bakery, ambulance delayed",
        "Road blocked both ways near Main Bakery stretch",
        "Cars stranded in gridlock around Main Bakery circle",
        "Severe traffic block building up by Main Bakery corner",
    ]
    for i, txt in enumerate(traffic_texts):
        la, lo = _jitter_gps(mb_lat + 0.0010, mb_lon + 0.00075, 65, rng)
        add_row(
            txt, la, lo, t_mb + timedelta(minutes=50 + i * 3),
            "traffic_block",
            true_cluster_id="GT-MB-TRAF",
            true_severity=0.60,
            is_heldout=(i < 5),
        )

    # ------------------------------------------------------------------
    # GROUP B: Acute Burst + Causal Chain #2 — City General Hospital (24 calls)
    # transformer_blast (t=0) -> power_cut (t=+15m) -> streetlight_off (t=+35m)
    # Sensitive zone = hospital (+0.15 boost)
    # ------------------------------------------------------------------
    hosp_lat, hosp_lon = LANDMARKS["city general hospital"]
    t_hosp = BASE_NOW - timedelta(hours=1, minutes=50)
    trans_texts = [
        "Loud transformer blast with smoke near City General Hospital",
        "Transformer exploded on pole outside KGH hospital gate",
        "Burning transformer showering sparks nr City General Hospital",
        "Transformer burst leaking oil opposite hospital emergency gate",
        "Substation transformer fire behind City General Hospital",
        "Short circuit blast at transformer by hospital entrance",
        "Heavy black smoke from transformer explosion nr hosp gate",
        "Transformer blew up loudly near City General Hospital",
    ]
    for i, txt in enumerate(trans_texts):
        la, lo = _jitter_gps(hosp_lat, hosp_lon, 50, rng)
        add_row(
            txt, la, lo, t_hosp + timedelta(minutes=i * 2),
            "transformer_blast",
            true_cluster_id="GT-HOSP-TRANS",
            true_severity=0.95,
            is_heldout=(i < 5),
        )

    pwr_texts = [
        "Total power cut across ward nr City General Hospital",
        "No electricity in buildings around City General Hospital",
        "Blackout hit the entire block opp hospital main gate",
        "Current gone for 25 minutes near City General Hospital",
        "Feeder tripped, electricity down outside KGH hospital",
        "Power outage affecting clinics near City General Hospital",
        "Zero pwr supply on ambulance lane nr hospital",
        "Whole street without electricity beside City General Hospital",
    ]
    for i, txt in enumerate(pwr_texts):
        la, lo = _jitter_gps(hosp_lat + 0.0005, hosp_lon + 0.0006, 55, rng)
        add_row(
            txt, la, lo, t_hosp + timedelta(minutes=20 + i * 3),
            "power_cut",
            true_cluster_id="GT-HOSP-PWR",
            true_severity=0.78,
            is_heldout=(i < 4),
        )

    sl_hosp_texts = [
        "All streetlights off along dark road nr City General Hospital",
        "Street lights not working outside hospital ambulance entry",
        "Pitch black road beside City General Hospital, poles dead",
        "Lamp post lights out along hospital pharmacy stretch",
        "Entire row of street light bulbs dead near hospital gate",
        "Dark lane near City General Hospital, zero pole lighting",
        "Pole light out after surge opposite KGH hospital",
        "Streetlight outage making hospital crossing unsafe",
    ]
    for i, txt in enumerate(sl_hosp_texts):
        la, lo = _jitter_gps(hosp_lat - 0.0004, hosp_lon + 0.0008, 60, rng)
        add_row(
            txt, la, lo, t_hosp + timedelta(minutes=42 + i * 3),
            "streetlight_off",
            true_cluster_id="GT-HOSP-SL",
            true_severity=0.48,
            is_heldout=(i < 4),
        )

    # ------------------------------------------------------------------
    # GROUP C: Life-Safety Size-1 / Small P0 Overrides (Sensitive zones!)
    # ------------------------------------------------------------------
    sch_lat, sch_lon = LANDMARKS["st marys school"]
    add_row(
        "Sparking live wire dangling outside St Marys School gate, kids walking",
        sch_lat + 0.0001, sch_lon - 0.0001,
        BASE_NOW - timedelta(minutes=35),
        "live_wire",
        officer_id="Officer A",
        true_cluster_id="GT-SCH-WIRE",
        true_severity=0.96,
        is_heldout=True,
    )
    add_row(
        "Exposed sparking electric cable fallen near St Marys School wall",
        sch_lat + 0.0002, sch_lon + 0.0001,
        BASE_NOW - timedelta(minutes=28),
        "live_wire",
        officer_id="Officer B",
        true_cluster_id="GT-SCH-WIRE",
        true_severity=0.96,
        is_heldout=True,
    )

    rly_lat, rly_lon = LANDMARKS["railway crossing north"]
    add_row(
        "Strong gas leak smell hissing beside Railway Crossing North booth",
        rly_lat + 0.0001, rly_lon + 0.0001,
        BASE_NOW - timedelta(minutes=22),
        "gas_leak",
        true_cluster_id="GT-RLY-GAS",
        true_severity=0.97,
        is_heldout=True,
    )
    add_row(
        "Open manhole uncovered on dark turn at Harbor Highway Junction",
        LANDMARKS["harbor highway junction"][0],
        LANDMARKS["harbor highway junction"][1],
        BASE_NOW - timedelta(minutes=45),
        "open_manhole",
        true_cluster_id="GT-HWY-MANHOLE",
        true_severity=0.91,
        is_heldout=True,
    )

    # ------------------------------------------------------------------
    # GROUP D: Identical-Text NON-Duplicates placed 5-11 km apart!
    # Tests GPS separation Gate 2
    # ------------------------------------------------------------------
    far_sites = [
        ("beach road plaza", "GT-POT-BEACH"),
        ("madhurawada depot", "GT-POT-MADHU"),
        ("gajuwaka industrial gate", "GT-POT-GAJU"),
        ("pendurthi chowk", "GT-POT-PEND"),
    ]
    for idx, (lm, gt) in enumerate(far_sites):
        la, lo = LANDMARKS[lm]
        for j in range(3):
            jla, jlo = _jitter_gps(la, lo, 40, rng)
            add_row(
                "Large deep pothole damaging car tyres on main road curve",
                jla, jlo, BASE_NOW - timedelta(hours=1, minutes=idx * 8 + j * 4),
                "pothole",
                true_cluster_id=gt,
                true_severity=0.45,
                is_heldout=(j < 2),
            )

    # ------------------------------------------------------------------
    # GROUP E: Exact ID Traps — Lane 4 vs Lane 14, Pole LP-402 vs LP-412
    # Tests BM25 hybrid exact token sensitivity
    # ------------------------------------------------------------------
    dn_lat, dn_lon = LANDMARKS["dwarka nagar lane"]
    lane4_texts = [
        "Open drainage block overflowing outside house in Lane 4 Dwarka Nagar",
        "Choked sewer drain backing up badly at Lane 4 corner Dwarka Nagar",
        "Dirty sewage spilling across entrance of Lane 4 Dwarka Nagar",
        "Blocked storm drain smelling awful near Lane 4 Dwarka Nagar",
    ]
    lane14_texts = [
        "Open drainage block overflowing outside house in Lane 14 Dwarka Nagar",
        "Choked sewer drain backing up badly at Lane 14 corner Dwarka Nagar",
        "Dirty sewage spilling across entrance of Lane 14 Dwarka Nagar",
        "Blocked storm drain smelling awful near Lane 14 Dwarka Nagar",
    ]
    for i, txt in enumerate(lane4_texts):
        la, lo = _jitter_gps(dn_lat, dn_lon, 30, rng)
        add_row(txt, la, lo, BASE_NOW - timedelta(hours=2, minutes=i * 5), "drainage_block",
                true_cluster_id="GT-LANE4", true_severity=0.55, is_heldout=(i < 2))
    for i, txt in enumerate(lane14_texts):
        la, lo = _jitter_gps(dn_lat + 0.0012, dn_lon + 0.0012, 30, rng)
        add_row(txt, la, lo, BASE_NOW - timedelta(hours=2, minutes=i * 5), "drainage_block",
                true_cluster_id="GT-LANE14", true_severity=0.55, is_heldout=(i < 2))

    sp_lat, sp_lon = LANDMARKS["seethammadhara park"]
    for pole, gt, off_m in [("LP-402", "GT-LP402", 0.0), ("LP-412", "GT-LP412", 0.0008)]:
        for j in range(4):
            la, lo = _jitter_gps(sp_lat + off_m, sp_lon + off_m, 25, rng)
            add_row(
                f"Streetlight pole {pole} completely dead near Seethammadhara Park",
                la, lo, BASE_NOW - timedelta(hours=3, minutes=j * 6),
                "streetlight_off",
                true_cluster_id=gt,
                true_severity=0.35,
                is_heldout=(j < 2),
            )

    # ------------------------------------------------------------------
    # GROUP F: Negation Guards, PII Leakage, Vague, Multi-Issue Edge Cases
    # ------------------------------------------------------------------
    negation_cases = [
        ("No fire or gas leak here, just a loose plastic manhole cover rattling", "cosmetic", 0.22, "GT-NEG-1"),
        ("Not a live wire, only a harmless cable TV line hanging low near Siripuram", "cosmetic", 0.20, "GT-NEG-2"),
        ("Without any gas smell or smoke, just a rusty park bench screw loose", "cosmetic", 0.15, "GT-NEG-3"),
        ("There is never a transformer blast here, only faded paint on zebra crossing", "cosmetic", 0.14, "GT-NEG-4"),
        ("No water leak or sinkhole, just a chipped curb edge at Beach Road Plaza", "cosmetic", 0.16, "GT-NEG-5"),
        ("Isn't an open manhole, just minor gravel scatter near AU gate", "cosmetic", 0.18, "GT-NEG-6"),
    ]
    for idx, (txt, cat, sev, gt) in enumerate(negation_cases):
        la, lo = _jitter_gps(LANDMARKS["siripuram circle"][0] + idx * 0.002, LANDMARKS["siripuram circle"][1], 50, rng)
        add_row(txt, la, lo, BASE_NOW - timedelta(hours=4, minutes=idx * 10), cat,
                true_cluster_id=gt, true_severity=sev, is_heldout=True)

    pii_cases = [
        ("Overflowing garbage bin rotting outside MVP Market Circle, call me at +91 98480 12345",
         "garbage_overflow", "mvp market circle", 0.42, "GT-MVP-GARB"),
        ("Trash dumpster overflowing nr MVP Market, email ravi.kumar@example.com for photo",
         "garbage_overflow", "mvp market circle", 0.42, "GT-MVP-GARB"),
        ("Uncollected waste heap piling up by MVP Market Circle, reach 9123456789",
         "garbage_overflow", "mvp market circle", 0.42, "GT-MVP-GARB"),
        ("Garbage overflow attracting stray dogs opp MVP Market, contact priya.n@civicmail.org",
         "garbage_overflow", "mvp market circle", 0.42, "GT-MVP-GARB"),
    ]
    for idx, (txt, cat, lm, sev, gt) in enumerate(pii_cases):
        la, lo = _jitter_gps(LANDMARKS[lm][0], LANDMARKS[lm][1], 45, rng)
        add_row(txt, la, lo, BASE_NOW - timedelta(hours=1, minutes=idx * 9), cat,
                true_cluster_id=gt, true_severity=sev, is_heldout=(idx < 2))

    # Vague reports
    vague_texts = [
        "Problem near my street",
        "Issue here please fix",
        "Something wrong on road",
        "Bad complaint area urgent",
        "Need help near my area",
    ]
    for idx, txt in enumerate(vague_texts):
        la, lo = _jitter_gps(17.728, 83.314, 1500, rng)
        add_row(txt, la, lo, BASE_NOW - timedelta(hours=5, minutes=idx * 12), "general",
                true_cluster_id=f"GT-VAGUE-{idx}", true_severity=0.25)

    # Multi-issue complaints joined by "and"
    multi_texts = [
        "Garbage overflow near Central Bus Station and sparking wire dangling off pole",
        "Heavy waterlogging at Jagadamba Junction and open manhole uncovered near curb",
        "Blocked drain overflowing nr AU gate and faded paint on crossing signboard",
        "Transformer smoke at Bheemili Road Bend and traffic jam backing up lane",
        "Deep pothole on Dwarka Nagar road and streetlight off beside park wall",
        "Garbage pile on footpath opp Siripuram Circle and gas smell from valve box",
    ]
    multi_lms = [
        "central bus station", "jagadamba junction", "andhra university gate",
        "bheemili road bend", "dwarka nagar lane", "siripuram circle",
    ]
    for idx, (txt, lm) in enumerate(zip(multi_texts, multi_lms)):
        la, lo = _jitter_gps(LANDMARKS[lm][0], LANDMARKS[lm][1], 60, rng)
        add_row(txt, la, lo, BASE_NOW - timedelta(hours=2, minutes=idx * 7),
                "live_wire" if "sparking" in txt else "open_manhole" if "manhole" in txt else "waterlogging",
                true_cluster_id=f"GT-MULTI-{idx}", true_severity=0.82 if ("sparking" in txt or "manhole" in txt or "gas" in txt) else 0.55)

    # Landmark-only entries missing GPS (~20 rows resolved via landmark lookup dictionary)
    landmark_keys = list(LANDMARKS.keys())
    lm_templates = [
        ("garbage_overflow", "Trash overflowing right outside {lm_title}", 0.38),
        ("pothole", "Deep pothole forming in middle lane nr {lm_title}", 0.44),
        ("streetlight_off", "Street light pole dead opp {lm_title}", 0.35),
        ("drainage_block", "Storm drain choked and smelling nr {lm_title}", 0.52),
    ]
    for idx in range(20):
        lm = landmark_keys[idx % len(landmark_keys)]
        cat, tpl, sev = lm_templates[idx % len(lm_templates)]
        add_row(
            tpl.format(lm_title=lm.title()),
            None, None,
            BASE_NOW - timedelta(hours=3, minutes=idx * 8),
            cat,
            true_cluster_id=f"GT-LM-{lm[:6].upper()}-{cat[:3].upper()}",
            true_severity=sev,
            landmark_hint=lm,
        )

    # ------------------------------------------------------------------
    # GROUP G: Slow Chronic Hotspot Clusters (spread across 30–55 days)
    # ------------------------------------------------------------------
    chronic_clusters = [
        ("mvp market circle", "garbage_overflow", 28, [
            "Garbage heap overflowing again behind MVP Market Circle stalls",
            "Uncollected trash pile rotting along MVP Market Circle back lane",
            "Sanitation pickup missed, dustbin overflowing at MVP Market Circle",
            "Waste mound blocking parking bay opposite MVP Market Circle",
            "Foul smelling rubbish overflow near MVP Market Circle gate",
        ], 0.42),
        ("central bus station", "pothole", 24, [
            "Cracked asphalt and potholes slowing buses at Central Bus Station",
            "Multiple potholes filled with gravel outside Central Bus Station",
            "Damaged carriageway near Central Bus Station exit ramp",
            "Tar peeling and deep pothole inside Central Bus Station bay",
            "Bumpy broken road surface opposite Central Bus Station entrance",
        ], 0.48),
        ("jagadamba junction", "drainage_block", 22, [
            "Clogged sewer backing dirty water near Jagadamba Junction curb",
            "Blocked storm drain overflowing again at Jagadamba Junction",
            "Foul gutter overflow spreading by Jagadamba Junction footpath",
            "Choked nala drain pooling muddy water opp Jagadamba Junction",
            "Sewage backup smelling strongly near Jagadamba Junction signal",
        ], 0.56),
        ("bheemili road bend", "streetlight_off", 20, [
            "Dark road stretch, streetlights off at Bheemili Road Bend",
            "Lamp posts dead on sharp curve near Bheemili Road Bend",
            "Flickering and dead street light poles along Bheemili Road Bend",
            "Pitch black turn near Bheemili Road Bend, risky for bikes",
        ], 0.40),
        ("beach road plaza", "cosmetic", 18, [
            "Faded paint on pedestrian zebra crossing at Beach Road Plaza",
            "Bent park bench frame beside Beach Road Plaza walkway",
            "Peeling signboard paint opposite Beach Road Plaza pavilion",
            "Rusty railing along promenade near Beach Road Plaza",
            "Chipped curb stone along Beach Road Plaza jogging track",
        ], 0.16),
    ]
    for lm, cat, count, templates, sev in chronic_clusters:
        base_lat, base_lon = LANDMARKS[lm]
        for j in range(count):
            la, lo = _jitter_gps(base_lat, base_lon, 110, rng)
            days_ago = rng.uniform(1.0, 52.0)
            add_row(
                rng.choice(templates),
                la, lo,
                BASE_NOW - timedelta(days=days_ago),
                cat,
                true_cluster_id=f"GT-CHRON-{lm[:5].upper()}-{cat[:4].upper()}",
                true_severity=sev,
            )

    # ------------------------------------------------------------------
    # GROUP H: Fill remaining count up to EXACTLY 600 realistic complaints
    # across all categories & landmarks
    # ------------------------------------------------------------------
    fill_templates = {
        "pipe_burst": [
            "Water pipe leak soaking sidewalk nr {lm}",
            "Burst supply pipe spraying clean water opp {lm}",
            "Underground wtr main cracked near {lm}",
        ],
        "waterlogging": [
            "Stagnant rainwater flooding side street nr {lm}",
            "Ankle deep water pooling by entrance of {lm}",
            "Waterlogged bus stop lane near {lm}",
        ],
        "sinking_road": [
            "Small road cavity and sinking patch opp {lm}",
            "Asphalt subsiding slowly along corner nr {lm}",
            "Ground caving in slightly beside drain at {lm}",
        ],
        "traffic_block": [
            "Heavy traffic congestion jamming junction nr {lm}",
            "Delivery trucks blocking left lane opp {lm}",
            "Vehicles crawling in slow traffic jam at {lm}",
        ],
        "open_manhole": [
            "Broken manhole cover leaving gap open nr {lm}",
            "Uncovered sewer chamber near footpath at {lm}",
        ],
        "live_wire": [
            "Low dangling electric wire swaying near tree at {lm}",
            "Sparking overhead cable reported opp {lm}",
        ],
        "transformer_blast": [
            "Loud electric bang and sparks from pole box nr {lm}",
            "Heavy smoke from elec transformer behind {lm}",
        ],
        "power_cut": [
            "No electricity in houses along east lane nr {lm}",
            "Frequent voltage drop and power outage at {lm}",
        ],
        "gas_leak": [
            "Faint gas odor reported near corner kitchen valve at {lm}",
            "Cooking gas leak smell drifting nr {lm}",
        ],
        "streetlight_off": [
            "Two streetlights fused on residential lane nr {lm}",
            "Dark footpath with pole light out opp {lm}",
        ],
        "drainage_block": [
            "Blocked side drain overflowing mildly near {lm}",
            "Plastic waste choking storm drain grate at {lm}",
        ],
        "garbage_overflow": [
            "Dustbin overflowing onto curb opposite {lm}",
            "Uncollected household trash bags stacked nr {lm}",
        ],
        "pothole": [
            "Wide pothole jolting two-wheelers near {lm}",
            "Rough cracked tarmac patch outside {lm}",
        ],
        "cosmetic": [
            "Faded lane markings on approach road nr {lm}",
            "Loose decorative bollard on walkway at {lm}",
            "Dirty wall signage needs repaint near {lm}",
        ],
    }
    sev_by_cat = {
        "pipe_burst": 0.72, "waterlogging": 0.60, "sinking_road": 0.78, "traffic_block": 0.50,
        "open_manhole": 0.88, "live_wire": 0.90, "transformer_blast": 0.92, "power_cut": 0.55,
        "gas_leak": 0.92, "streetlight_off": 0.34, "drainage_block": 0.48,
        "garbage_overflow": 0.38, "pothole": 0.42, "cosmetic": 0.16,
    }
    cat_weights = [
        ("pothole", 18), ("garbage_overflow", 18), ("streetlight_off", 14),
        ("drainage_block", 12), ("waterlogging", 10), ("traffic_block", 8),
        ("cosmetic", 10), ("power_cut", 5), ("pipe_burst", 4),
        ("sinking_road", 2), ("open_manhole", 1), ("live_wire", 1),
        ("transformer_blast", 1), ("gas_leak", 1),
    ]
    weighted_cats = [c for c, w in cat_weights for _ in range(w)]

    while len(rows) < 600:
        cat = rng.choice(weighted_cats)
        lm = rng.choice(landmark_keys)
        tpl = rng.choice(fill_templates[cat])
        la, lo = _jitter_gps(LANDMARKS[lm][0], LANDMARKS[lm][1], 240, rng)
        hours_ago = rng.uniform(0.5, 240.0)
        # Keep a few crisp acute items recent, chronic older
        if cat in ("live_wire", "gas_leak", "open_manhole", "transformer_blast"):
            hours_ago = rng.uniform(0.2, 4.0)
        # Keep heldout capped at exactly 80 clean labeled rows
        add_row(
            tpl.format(lm=lm.title()),
            la, lo,
            BASE_NOW - timedelta(hours=hours_ago),
            cat,
            true_cluster_id=f"GT-BG-{lm[:4].upper()}-{cat[:4].upper()}",
            true_severity=sev_by_cat[cat],
            is_heldout=False,
        )

    # Guarantee exactly 80 held-out rows
    if len(heldout_ids) < 80:
        for r in rows:
            if r["record_id"] not in heldout_ids and r["lat"] != "" and r["true_cluster_id"].startswith("GT-CHRON-"):
                r["is_heldout"] = "true"
                heldout_ids.append(r["record_id"])
                if len(heldout_ids) == 80:
                    break
    elif len(heldout_ids) > 80:
        keep = set(heldout_ids[:80])
        for r in rows:
            if r["is_heldout"] == "true" and r["record_id"] not in keep:
                r["is_heldout"] = "false"
        heldout_ids = heldout_ids[:80]

    # Sort chronologically so streaming replay feels realistic
    rows.sort(key=lambda r: r["created_at"])
    return rows, sorted(heldout_ids)


def write_seed_files(force: bool = False) -> Tuple[Path, Path, Path]:
    """Generate seed CSV, heldout_ids.json, and cached seed embeddings."""
    if not force and SEED_CSV_PATH.exists() and HELDOUT_IDS_PATH.exists() and SEED_EMBEDDINGS_PATH.exists():
        return SEED_CSV_PATH, HELDOUT_IDS_PATH, SEED_EMBEDDINGS_PATH

    rows, heldout_ids = generate_seed_dataset(seed=42)

    fieldnames = [
        "record_id", "officer_id", "caller_id", "raw_text", "category",
        "lat", "lon", "landmark_hint", "created_at", "is_sample",
        "true_cluster_id", "true_severity", "true_category", "is_heldout",
    ]
    with SEED_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with HELDOUT_IDS_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "description": "Locked ground-truth evaluation split — NEVER used in LogisticRegression.fit()",
                "count": len(heldout_ids),
                "record_ids": heldout_ids,
            },
            f,
            indent=2,
        )

    # Compute & cache L2-normalized dense embeddings via NLP engine
    from backend.nlp_engine import get_nlp_engine
    engine = get_nlp_engine(load_from_cache=False)
    clean_texts = [engine.preprocess(r["raw_text"])["clean_text"] for r in rows]
    engine.fit_corpus(clean_texts)
    embs = engine.encode_batch(clean_texts)
    np.save(SEED_EMBEDDINGS_PATH, embs.astype(np.float32))

    return SEED_CSV_PATH, HELDOUT_IDS_PATH, SEED_EMBEDDINGS_PATH


if __name__ == "__main__":
    csv_p, hold_p, emb_p = write_seed_files(force=True)
    with hold_p.open("r", encoding="utf-8") as f:
        h = json.load(f)
    print(f"Generated {csv_p.name}, {hold_p.name} ({h['count']} locked held-out rows), and {emb_p.name}.")
