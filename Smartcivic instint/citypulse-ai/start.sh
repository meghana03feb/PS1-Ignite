#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
echo "Seeding CityPulse AI deterministic dataset (600 records)..."
python -m backend.seed
echo "Starting CityPulse AI on http://localhost:8000 ..."
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
