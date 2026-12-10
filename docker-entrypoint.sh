#!/usr/bin/env bash
# Container start: create the datastore schema, seed demo data, launch the app.
set -euo pipefail

echo "[entrypoint] generating demo catalog + listing-alerts snapshot..."
python scripts/make_demo_data.py || echo "[entrypoint] demo-data step skipped (non-fatal)"

echo "[entrypoint] creating datastore schema..."
python -c "from pipeline.data import datastore; datastore.init_db()"

echo "[entrypoint] seeding demo data..."
python scripts/seed_demo.py || echo "[entrypoint] seed step skipped (non-fatal)"

echo "[entrypoint] starting app on :8501"
exec streamlit run pipeline/app.py \
  --server.port=8501 --server.address=0.0.0.0 --server.headless=true
