#!/usr/bin/env bash
# Runs the ridge baseline under all three CV comparisons (split, split-nobuffer, random --
# the partitioning section), trains the MLP's main design and the full-information MLP,
# on the real split. Assumes
# "Before a run"'s prerequisites are already done (README.md): the MIND cache, the split
# (build_splits.py) and its target analysis (analyze_targets.py). Uploads data/runs/ to S3
# at the end regardless of whether any run failed, so a crash partway through doesn't
# lose what already finished.
set -uo pipefail  # no -e: later runs and the upload should still happen after a failure

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$HERE"

SPLIT_FILE="../../data/processed/splits/splits.parquet"
status=0

# Ridge baseline: the partitioning section's three CV comparisons (report "split")
python run_ridge_baseline.py --split-file "$SPLIT_FILE" || status=1
python run_ridge_baseline.py --split-file "$SPLIT_FILE" --cv split-nobuffer || status=1
python run_ridge_baseline.py --split-file "$SPLIT_FILE" --cv random || status=1

# MLP, main design (--train-targets main, the default)
python run_mlp.py --split-file "$SPLIT_FILE" || status=1

# Full-information MLP (D3's upper reference): with the ridge "split" run and the MLP
# above, the inputs to ceiling_check.py (is the MLP or MIND what limits R^2?)
python run_mlp.py --split-file "$SPLIT_FILE" --full-info || status=1

echo "+ aws s3 cp $REPO_ROOT/data/runs/ s3://cs-230-data/runs/ --recursive"
aws s3 cp "$REPO_ROOT/data/runs/" s3://cs-230-data/runs/ --recursive  # always, win or lose

exit "$status"
