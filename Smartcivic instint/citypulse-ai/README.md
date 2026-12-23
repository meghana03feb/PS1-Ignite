# CityPulse AI — Proof-First Reverse Triage Civic Command Center

**CityPulse AI** is a standalone, full-stack web application solving **Semantic Duplicate Incident Detection and Intelligent Complaint Clustering** using a **5-layer Proof-First Reverse Triage Engine**.

Zero paid API keys. Zero Docker required. Zero Node.js build required — FastAPI serves both the REST/WebSocket API and the responsive multi-tab web command center directly on `http://localhost:8000`.

---

## Architecture Overview

1. **3-Gate Semantic Foundation (`backend/nlp_engine.py`)**
   - PII redaction (`[PHONE_REDACTED]`, `[EMAIL_REDACTED]`) while preserving `raw_text` for audit
   - Civic abbreviation expansion (`rd`, `nr`, `st`, `elec`, `opp`), vague detection, multi-issue splitting
   - Hybrid Dense + Sparse (`BM25Okapi`) matching with exact-ID trap protection (`Lane 4` vs. `Lane 14`, `LP-402` vs. `LP-412`)
   - Pluggable embeddings: automatically uses `sentence-transformers/all-MiniLM-L6-v2` (or `BAAI/bge-small-en-v1.5`) when installed, with a fast zero-download deterministic 384-dim SVD + semantic ontology vector fallback
   - Optional Stage-2 `CrossEncoder` reranker (`USE_RERANKER=true`) with sigmoid mapping & circuit-breaker fallback
   - Anchor-embedding anti-drift 3-Gate matcher (Meaning/Hybrid, GPS Haversine Radius, Active Time Window / Resolved guard)
   - Dynamic automatic cluster title generation (medoid + top terms + nearest landmark)

2. **Dual-Track Reverse Triage + Explanations (`backend/triage.py`, `backend/root_cause.py`)**
   - Separates life-safety **Severity** (P0 override, negation-guarded within preceding 3 words, sensitive-zone proximity boost up to `+0.15`) from dynamic **Frequency** (`P80`/`P50` cluster percentiles, burst rate, spatial spread, pending age boost)
   - **Counterfactual Boundary Proof** (`threshold_margin`, `gps_margin_m`, exact flip explanation)
   - **Symptom-to-Root-Cause Backtracking** (`pipe_burst -> waterlogging -> traffic_block`, `transformer_blast -> power_cut -> streetlight_off`)

3. **Multi-Officer Shared Live Incident Frame (`backend/db.py`, `backend/main.py`)**
   - SQLite WAL mode (`PRAGMA journal_mode=WAL; synchronous=NORMAL; busy_timeout=5000`)
   - `threading.Lock()` + `BEGIN IMMEDIATE` serialized write transactions
   - Real-time WebSocket `/ws/live` with automatic 2-second polling fallback

4. **Closed-Loop Self-Learning (`backend/learning_loop.py`)**
   - Officer Merge / Unmerge / Active Learning labels stored with frozen feature vector snapshots
   - Strict anti-leakage guard excluding `data/heldout_ids.json` from `LogisticRegression.fit()`
   - `<1s` CPU live retrain with automatic held-out regression rollback (`rejected_regression`)
   - Vocabulary drift detector comparing live tokens vs. seed baseline

5. **Shadow-Mode Ablation Scorecard (`backend/evaluation.py`)**
   - Benchmarks **Legacy Keyword 311**, **TF-IDF Cosine**, **Frozen Dense Embeddings**, and **CityPulse Full Stack** on the exact same locked 80-row held-out split
   - Metrics: B-Cubed P/R/F1, Pairwise P/R/F1, Cluster Purity, Adjusted Rand Index (ARI), P0 Emergency Recall
   - Live Threshold vs. Quality sweep (`0.50 -> 0.95`)

---

## Single-Command Startup

```bash
cd citypulse-ai
python -m backend.seed
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser.

(Optional) Run the full automated test suite:

```bash
python -m pytest -v
```
