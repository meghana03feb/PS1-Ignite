"""CityPulse AI — Central Configuration & Frozen Contracts."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = BASE_DIR / "frontend"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Environment & Database
# ---------------------------------------------------------------------------
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(DATA_DIR / 'citypulse.db').as_posix()}",
)

SEED_CSV_PATH: Path = DATA_DIR / "seed_complaints.csv"
HELDOUT_IDS_PATH: Path = DATA_DIR / "heldout_ids.json"
SEED_EMBEDDINGS_PATH: Path = DATA_DIR / "seed_embeddings.npy"

# ---------------------------------------------------------------------------
# Pluggable ML Model Settings
# ---------------------------------------------------------------------------
EMBED_MODEL: str = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
USE_RERANKER: bool = os.getenv("USE_RERANKER", "false").lower() in ("1", "true", "yes")
RERANKER_MODEL: str = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
)
RERANKER_TIMEOUT_S: float = float(os.getenv("RERANKER_TIMEOUT_S", "2.5"))
EMBED_DIM: int = 384

# Calibrated similarity thresholds per embedding model family
MODEL_DEFAULT_THRESHOLDS: Dict[str, float] = {
    "sentence-transformers/all-MiniLM-L6-v2": 0.74,
    "BAAI/bge-small-en-v1.5": 0.82,
    "local-hybrid-svd-384": 0.56,
}

# Active default threshold (auto-adjusted if EMBED_MODEL changes)
DEFAULT_SIMILARITY_THRESHOLD: float = float(
    os.getenv(
        "SIMILARITY_THRESHOLD",
        str(MODEL_DEFAULT_THRESHOLDS.get(EMBED_MODEL, 0.74)),
    )
)

# 3-Gate Defaults
DEFAULT_RADIUS_M: float = float(os.getenv("RADIUS_M", "350"))
DEFAULT_ACUTE_WINDOW_HOURS: float = float(os.getenv("ACUTE_WINDOW_HOURS", "6.0"))
DEFAULT_CHRONIC_WINDOW_HOURS: float = float(os.getenv("CHRONIC_WINDOW_HOURS", "72.0"))
REOPEN_WINDOW_HOURS: float = float(os.getenv("REOPEN_WINDOW_HOURS", "48.0"))
SPAM_RATE_LIMIT_MINUTES: int = int(os.getenv("SPAM_RATE_LIMIT_MINUTES", "10"))

# Hybrid Scoring Weights
HYBRID_DENSE_WEIGHT: float = 0.82
HYBRID_BM25_WEIGHT: float = 0.18

# ---------------------------------------------------------------------------
# Frozen Feature Vector Order (Shared identically by Training & Inference)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: List[str] = [
    "dense_sim",
    "bm25_overlap",
    "dist_m",
    "time_gap_min",
    "negation_flag",
    "same_category",
]
FEATURE_COLUMNS_WITH_RERANKER: List[str] = FEATURE_COLUMNS + ["cross_enc_score"]


def get_feature_columns(include_reranker: bool | None = None) -> List[str]:
    use_r = USE_RERANKER if include_reranker is None else include_reranker
    return list(FEATURE_COLUMNS_WITH_RERANKER if use_r else FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# SLA Policies (Configurable labels for Citizen Intake & Dispatch)
# ---------------------------------------------------------------------------
SLA_LABELS: Dict[str, str] = {
    "P0 - Major Crisis": "Immediate dispatch — 15 min response target",
    "P0 - Emergency Override": "Emergency life-safety override — 30 min response target",
    "P1 - Chronic Hotspot": "Systemic work order — 24–48 hr dispatch target",
    "P2 - Standard SLA": "Routine maintenance queue — 5–7 business days",
}

# ---------------------------------------------------------------------------
# City Center, Landmarks & Sensitive Zones (Visakhapatnam Demo Grid)
# ---------------------------------------------------------------------------
CITY_CENTER: Tuple[float, float] = (17.7280, 83.3140)

LANDMARKS: Dict[str, Tuple[float, float]] = {
    "main bakery": (17.7342, 83.3186),
    "central bus station": (17.7244, 83.3065),
    "city general hospital": (17.7168, 83.3092),
    "st marys school": (17.7410, 83.3245),
    "railway crossing north": (17.7375, 83.2980),
    "harbor highway junction": (17.7055, 83.2895),
    "mvp market circle": (17.7448, 83.3350),
    "beach road plaza": (17.7185, 83.3328),
    "siripuram circle": (17.7228, 83.3180),
    "jagadamba junction": (17.7118, 83.3022),
    "madhurawada depot": (17.7955, 83.3560),
    "gajuwaka industrial gate": (17.6852, 83.2145),
    "seethammadhara park": (17.7385, 83.3112),
    "dwarka nagar lane": (17.7278, 83.3052),
    "kgh main gate": (17.7155, 83.3075),
    "andhra university gate": (17.7295, 83.3215),
    "pendurthi chowk": (17.8120, 83.2250),
    "bheemili road bend": (17.7720, 83.3680),
}

# Sensitive zones confer up to +0.15 severity boost (capped at 1.0)
SENSITIVE_ZONES: List[Dict[str, object]] = [
    {
        "id": "SZ-01",
        "name": "St. Mary's Public School",
        "type": "school",
        "lat": 17.7410,
        "lon": 83.3245,
        "radius_m": 300.0,
        "boost": 0.14,
    },
    {
        "id": "SZ-02",
        "name": "City General Hospital (KGH)",
        "type": "hospital",
        "lat": 17.7168,
        "lon": 83.3092,
        "radius_m": 350.0,
        "boost": 0.15,
    },
    {
        "id": "SZ-03",
        "name": "Railway Crossing North",
        "type": "railway",
        "lat": 17.7375,
        "lon": 83.2980,
        "radius_m": 250.0,
        "boost": 0.14,
    },
    {
        "id": "SZ-04",
        "name": "Harbor Highway Junction",
        "type": "highway",
        "lat": 17.7055,
        "lon": 83.2895,
        "radius_m": 300.0,
        "boost": 0.12,
    },
]

# ---------------------------------------------------------------------------
# Civic NLP Dictionaries
# ---------------------------------------------------------------------------
ABBREVIATIONS: Dict[str, str] = {
    "rd": "road",
    "rds": "roads",
    "nr": "near",
    "st": "street",
    "elec": "electric",
    "opp": "opposite",
    "junc": "junction",
    "jn": "junction",
    "hosp": "hospital",
    "schl": "school",
    "ln": "lane",
    "blvd": "boulevard",
    "dr": "drain",
    "blk": "block",
    "pwr": "power",
    "trf": "traffic",
    "wtr": "water",
    "stk": "stuck",
    "brk": "broken",
    "dmg": "damaged",
    "govt": "government",
    "rly": "railway",
}

NEGATION_WORDS = frozenset(
    {"no", "not", "without", "never", "isn't", "isnt", "wasn't", "wasnt", "none", "zero", "false", "neither"}
)

HAZARD_PHRASES: List[str] = [
    "live wire",
    "sparking wire",
    "sparking electric",
    "sparking cable",
    "exposed wire",
    "exposed live",
    "electrocution",
    "electric shock",
    "gas leak",
    "gas smell",
    "lpg leak",
    "open manhole",
    "uncovered manhole",
    "missing manhole",
    "sinkhole",
    "road collapsing",
    "road collapsed",
    "building collapse",
    "wall collapse",
    "fire",
    "flames",
    "smoke",
    "transformer blast",
    "transformer burst",
    "transformer exploded",
    "short circuit",
]

VAGUE_STOPWORDS = frozenset(
    {
        "problem", "issue", "help", "fix", "bad", "broken", "near", "my", "street",
        "road", "area", "here", "there", "please", "urgent", "something", "wrong",
        "complaint", "need", "check", "look", "this", "that", "very", "happened",
        "happening", "city", "municipal", "office", "call", "report",
    }
)

CATEGORIES: List[str] = [
    "pipe_burst",
    "waterlogging",
    "sinking_road",
    "traffic_block",
    "open_manhole",
    "live_wire",
    "transformer_blast",
    "power_cut",
    "gas_leak",
    "streetlight_off",
    "drainage_block",
    "garbage_overflow",
    "pothole",
    "cosmetic",
    "general",
]

ACUTE_CATEGORIES = frozenset(
    {
        "pipe_burst",
        "waterlogging",
        "sinking_road",
        "traffic_block",
        "open_manhole",
        "live_wire",
        "transformer_blast",
        "power_cut",
        "gas_leak",
    }
)

# Directed causal-chain table for Symptom-to-Root-Cause Backtracking
# Key = earlier root-cause category; Value = list of plausible downstream symptom categories
CAUSAL_LINKS: Dict[str, List[str]] = {
    "pipe_burst": ["waterlogging", "sinking_road", "traffic_block"],
    "waterlogging": ["traffic_block", "pothole"],
    "sinking_road": ["traffic_block"],
    "transformer_blast": ["power_cut", "streetlight_off", "live_wire"],
    "live_wire": ["power_cut", "streetlight_off", "traffic_block"],
    "drainage_block": ["waterlogging", "garbage_overflow"],
}

CAUSAL_MAX_DIST_M: float = 400.0
CAUSAL_MAX_LAG_HOURS: float = 3.0

# Category keyword ontology (used for lightweight category tagging, multi-issue splitting,
# and enhancing local fallback embeddings with semantic equivalence across paraphrases)
CATEGORY_CONCEPTS: Dict[str, List[str]] = {
    "pipe_burst": [
        "pipe burst", "burst pipe", "broken water main", "water main leak", "gushing water",
        "water pipe", "pipeline rupture", "main leak", "supply line", "ruptured", "cracked pipe",
        "water spraying", "ruptured pipe", "water gusher", "underground pipe", "drinking water leak",
    ],
    "waterlogging": [
        "waterlogging", "water logged", "waterlogged", "flooded road", "flooded street", "knee deep water",
        "standing water", "submerged road", "heavy water accumulation", "water pooling", "stagnant water",
        "street flooded", "ankle deep water", "flooding road", "rainwater stagnant", "flooded curb",
    ],
    "sinking_road": [
        "sinking road", "road sinking", "sinkhole", "muddy sinkhole", "pavement caving",
        "asphalt collapse", "road cavity", "cave in", "road depression", "ground caving",
        "deep crater", "road subsiding", "collapsing pavement", "caving curb",
    ],
    "traffic_block": [
        "traffic block", "traffic jam", "gridlock", "road blocked", "vehicles stuck",
        "bumper to bumper", "cars stranded", "complete standstill", "lane blocked",
        "choked intersection", "traffic snarled", "commuters stuck", "route jammed",
    ],
    "open_manhole": [
        "open manhole", "uncovered manhole", "missing manhole", "manhole lid missing",
        "exposed sewer hole", "open drain chamber", "missing cover", "manhole broken",
        "danger hole", "open shaft", "sewer pit open",
    ],
    "live_wire": [
        "live wire", "exposed wire", "sparking wire", "sparking cable", "dangling wire",
        "electric shock", "sparking electric", "snapped cable", "arcing power line",
        "overhead wire fallen", "high voltage wire", "hanging wire", "burning cable",
    ],
    "transformer_blast": [
        "transformer blast", "transformer burst", "transformer exploded", "transformer blew", "explosion pole",
        "transformer fire", "burning transformer", "transformer smoke", "loud bang electric",
        "substation blast", "oil leak transformer", "transformer explosion",
    ],
    "power_cut": [
        "power cut", "power outage", "no electricity", "blackout", "current gone", "without electricity",
        "supply off", "electricity down", "outage whole block", "no power", "feeder tripped", "zero power",
    ],
    "gas_leak": [
        "gas leak", "gas smell", "lpg leak", "pungent gas", "cooking gas odor",
        "pipeline gas hiss", "strong gas fumes", "suspected gas leak", "gas escaping",
    ],
    "streetlight_off": [
        "streetlight off", "street light not working", "dark street", "lamp post", "dark lane",
        "bulb fused", "bulbs dead", "pole light", "pitch black road", "flickering street light",
        "lights out", "streetlight outage", "pole lighting", "streetlights off", "street lights",
    ],
    "drainage_block": [
        "drainage block", "blocked drain", "clogged sewer", "storm drain overflowing",
        "sewage backup", "foul gutter overflow", "choked nala", "drain choked",
        "sewerage spilling", "dirty water drain",
    ],
    "garbage_overflow": [
        "garbage overflow", "trash overflowing", "dumpster full", "uncollected waste",
        "garbage pile", "rubbish mound", "rotting trash", "dustbin overflowing",
        "waste heap", "litter overflowing", "sanitation pickup missed",
    ],
    "pothole": [
        "pothole", "road pothole", "cracked asphalt", "bumpy road", "broken surface",
        "multiple potholes", "tar peeling", "uneven tarmac", "damaged carriageway",
    ],
    "cosmetic": [
        "faded paint", "bent bench", "peeling signboard", "rusty railing", "chipped curb",
        "dirty wall", "minor scratch", "faded zebra crossing", "park bench loose",
        "cosmetic graffiti", "trimmed hedge", "loose sign",
    ],
}

# Semantic cross-equivalence pairs so paraphrases like
# "sinking road near bakery" <-> "flooded curb / pipe burst" score high semantically
SEMANTIC_BRIDGE_GROUPS: List[List[str]] = [
    ["pipe_burst", "waterlogging", "sinking_road"],
    ["transformer_blast", "live_wire", "power_cut"],
    ["drainage_block", "waterlogging"],
]
