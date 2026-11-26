#!/usr/bin/env bash
# Build and profile HGI, train the shared encoder, and run the Matryoshka
# comparison. Archive this job's log and outputs even if a stage fails.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
REPO_ROOT="$(cd "$HERE/../.." && pwd)" || exit 1
cd "$REPO_ROOT" || exit 1

PYTHON=".venv/bin/python"
GRAPHS="data/processed/hgi_graphs"
TRACTS="data/processed/ACS/acs_tracts_filtered.parquet"
SPLIT="data/processed/splits/splits.parquet"
RUNS="data/runs"
WIDTH=64  # train_hgi.py's own default; a different width can never resume a checkpoint
          # (the saved weights are shaped for the old width), so --width always starts a new job

if [[ $# == 0 ]]; then
    mkdir -p "$RUNS" || exit 1
    timestamp="$(date -u +%Y%m%d-%H%M%S)" || exit 1
    job_dir="$(mktemp -d "$RUNS/$timestamp-hgi-XXXXXX")" || exit 1
elif [[ $# == 2 && $1 == --resume && $2 =~ ^[0-9]{8}-[0-9]{6}-hgi-[[:alnum:]]{6}$ ]]; then
    job_dir="$RUNS/$2"
    if [[ ! -d "$job_dir" ]]; then
        echo "Job directory not found: $job_dir" >&2
        exit 1
    fi
elif [[ $# == 2 && $1 == --width && $2 =~ ^[0-9]+$ ]]; then
    WIDTH="$2"
    mkdir -p "$RUNS" || exit 1
    timestamp="$(date -u +%Y%m%d-%H%M%S)" || exit 1
    job_dir="$(mktemp -d "$RUNS/$timestamp-hgi-XXXXXX")" || exit 1
else
    echo "Usage: bash src/modeling/run_hgi_training.sh [--resume JOB_ID | --width N]" >&2
    exit 2
fi

embeddings="$job_dir/embeddings"
s3_uri="s3://cs-230-data/runs/${job_dir##*/}/"

run_job() {
    local train_args=(--graphs "$GRAPHS" --out-dir "$embeddings" --epochs 100 --width "$WIDTH")
    echo "HGI job directory: $job_dir (width $WIDTH)"
    "$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU"; print(torch.cuda.get_device_name(0))' || return

    if [[ -f "$GRAPHS/manifest.json" ]]; then
        echo "Checking existing graphs in $GRAPHS"
        "$PYTHON" - "$GRAPHS" "$TRACTS" <<'PY' || return
import json
from pathlib import Path
import sys

import pandas as pd

graphs = Path(sys.argv[1])
states = set(json.loads((graphs / "manifest.json").read_text())["states"])
tracts = pd.read_parquet(sys.argv[2], columns=["GEOID"])
expected = set(tracts.GEOID.astype(str).str.zfill(11).str[:2])
if states != expected or any(not (graphs / f"{state}.npz").is_file() for state in states):
    sys.exit(f"{graphs} does not contain the full graph build for this tract file.")
PY
    else
        echo "Building nationwide HGI graphs"
        "$PYTHON" src/modeling/build_hgi_graphs.py --out-dir "$GRAPHS" || return
    fi
    "$PYTHON" src/modeling/train_hgi.py --graphs "$GRAPHS" --width "$WIDTH" \
        --out-dir "$embeddings" --profile-state 06 || return

    if [[ -f "$embeddings/hgi_checkpoint.pt" ]]; then
        train_args+=(--resume)
    fi
    "$PYTHON" src/modeling/train_hgi.py "${train_args[@]}" || return
    "$PYTHON" src/modeling/run_mlp.py --input-kind hgi \
        --cache "$embeddings/hgi_cache.npz" --split-file "$SPLIT" \
        --out-root "$job_dir/matryoshka" \
        --hidden 512,512 --dropout 0.3 --weight-decay 0.01 --lr 0.001
}

run_job 2>&1 | tee -a "$job_dir/job.log"
status=$?

# Wait for tee to finish before uploading the log. Copy this job only, including
# any completed checkpoint, and leave the reusable input graphs on EC2.
echo "Training workflow exit status: $status. Uploading $job_dir to $s3_uri" | tee -a "$job_dir/job.log"
aws s3 cp "$job_dir/" "$s3_uri" --recursive --only-show-errors
upload_status=$?
if (( upload_status != 0 )); then
    echo "Upload failed (exit $upload_status). Outputs remain at $job_dir." >&2
    exit "$upload_status"
fi
echo "HGI job archived at $s3_uri"
exit "$status"
