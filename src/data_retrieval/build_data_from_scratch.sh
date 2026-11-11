#!/usr/bin/env bash
# Builds the full data pipeline from scratch, in order, and uploads the result to S3.
# Needs CENSUS_API_KEY set first (export CENSUS_API_KEY=your_key). Run inside tmux --
# acs_national.py alone is ~30-90 min on a first run.
#
# Unlike run_training.sh, this is a strict dependency chain, not independent jobs: each
# step needs the previous one's output, so it fails fast (set -e) instead of continuing
# past a failure -- a partial/stale build must never reach the shared S3 upload.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

python acs_national.py
python tract_points.py
python build_mind_cache.py
python build_splits.py
python analyze_targets.py
python select_variables.py --split-file ../../data/processed/splits/splits.parquet --write-variables

# upload to S3 -- only reached if every step above succeeded
aws s3 sync ../../data/processed/ s3://cs-230-data/processed/
