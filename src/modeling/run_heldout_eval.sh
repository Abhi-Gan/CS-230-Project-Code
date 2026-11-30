#!/usr/bin/env bash
# #49, the held-out-PUMA evaluation (D9), as one job. Downloads the inputs from S3 and
# checks them by SHA-256 against the frozen model's CV run (REF below); makes the three
# baselines' CV runs on this machine (ridge on the same input, chunked ridge on full MIND
# over D8's gammas, IDW); then runs heldout_eval.py --check, which reads no held-out
# target. ONLY WITH --final does it go on to the one-time evaluation. Uploads every run
# it makes, and its logs to s3://cs-230-data/runs/<UTC>-h49-logs/, whether it finishes
# or not. About 20-30 min, mostly the MIND ridge; works on a laptop too, with the aws CLI.
#
#   (on EC2, from the repo root, on the branch with this file)
#   source .venv/bin/activate
#   tmux new -s h49 'bash src/modeling/run_heldout_eval.sh; sudo shutdown -h now'          # prepare + check
#   tmux new -s h49 'bash src/modeling/run_heldout_eval.sh --final; sudo shutdown -h now'  # the evaluation (once)
set -uo pipefail  # no -e: a failed step is reported and the logs still upload

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$REPO_ROOT" || exit 1
S3=s3://cs-230-data
REF=20261130-051700-mlp-split-w286g1-pruned-0206b0     # the frozen model's CV run (seed 0),
                                                        # made with the headline flags (D15)
FINAL=0
[ "${1:-}" = "--final" ] && FINAL=1
LOGS=data/logs_h49
mkdir -p "$LOGS" data/processed/ACS data/processed/poi_hgi_combined "data/runs/$REF"
STAMP=$(date -u +%Y%m%d-%H%M%S)
SPLIT=data/processed/splits/splits.parquet
CACHE=data/processed/poi_hgi_combined/combined_cache.npz

upload_logs() { aws s3 cp "$LOGS/" "$S3/runs/$STAMP-h49-logs/" --recursive --quiet; }
fail() { echo "STOPPED: $1" | tee -a "$LOGS/status.txt"; upload_logs; exit 1; }
art() { grep '^Artifacts:' "$1" | tail -1 | cut -d' ' -f2-; }

echo "== downloading inputs ($([ $FINAL = 1 ] && echo FINAL || echo 'check only'))" | tee "$LOGS/status.txt"
for d in splits target_analysis mind_embeddings; do
  aws s3 cp "$S3/processed/$d/" "data/processed/$d/" --recursive --quiet || fail "download $d"
done
for f in BUILD_INFO.txt variables.csv acs_tracts_filtered.parquet; do
  aws s3 cp "$S3/processed/ACS/$f" "data/processed/ACS/$f" --quiet || fail "download $f"
done
aws s3 cp "$S3/processed/poi_hgi_combined/combined_cache.npz" "$CACHE" --quiet || fail "download the cache"
aws s3 cp "$S3/runs/$REF/artifacts/" "data/runs/$REF/artifacts/" --recursive --quiet \
  --exclude "checkpoints/*" || fail "download the reference run $REF"

echo "== checking inputs against $REF" | tee -a "$LOGS/status.txt"
python - "data/runs/$REF/artifacts/run_info.json" > "$LOGS/check_inputs.log" 2>&1 <<'EOF'
import hashlib, json, sys
from pathlib import Path
ref = json.loads(Path(sys.argv[1]).read_text()); d = ref["data"]
local = {"split": "data/processed/splits/splits.parquet",
         "tracts": "data/processed/ACS/acs_tracts_filtered.parquet",
         "variables": "data/processed/ACS/variables.csv",
         "target analysis": "data/processed/target_analysis/targets.csv",
         "input cache": "data/processed/poi_hgi_combined/combined_cache.npz"}
recorded = {"split": d["split"]["sha256"], "tracts": d["sha256"]["tracts"],
            "variables": d["sha256"]["variables"],
            "target analysis": ref["target_analysis"]["targets_csv_sha256"],
            "input cache": d["sha256"]["cache"]}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
ok = True
for k, p in local.items():
    if not Path(p).exists(): print(f"MISSING   {k:<16} {p}"); ok = False; continue
    same = sha(p) == recorded[k]; ok &= same
    print(f"{'match' if same else 'DIFFERS':<9} {k:<16} {p}")
print("All inputs match the reference run." if ok else "Some inputs differ.")
sys.exit(0 if ok else 1)
EOF
CHECK=$?
cat "$LOGS/check_inputs.log"
[ $CHECK -eq 0 ] || fail "inputs differ from the reference run (see check_inputs.log)"

echo "== CV run: ridge on the same input" | tee -a "$LOGS/status.txt"
python src/modeling/run_poi_baseline.py --split-file "$SPLIT" --cache "$CACHE" \
  > "$LOGS/ridge_input.log" 2>&1 || fail "ridge-input CV run"
echo "== CV run: chunked ridge on full MIND (D8 gammas)" | tee -a "$LOGS/status.txt"
python src/modeling/run_ridge_baseline.py --split-file "$SPLIT" --gammas 1,3,10,100,1000 \
  > "$LOGS/ridge_mind.log" 2>&1 || fail "MIND ridge CV run"
echo "== CV run: IDW" | tee -a "$LOGS/status.txt"
python src/modeling/run_coordinate_baseline.py --split-file "$SPLIT" \
  > "$LOGS/idw.log" 2>&1 || fail "IDW CV run"

RUNS=(--mlp "data/runs/$REF" --ridge-input "$(dirname "$(art "$LOGS/ridge_input.log")")"
      --ridge-mind "$(dirname "$(art "$LOGS/ridge_mind.log")")"
      --idw "$(dirname "$(art "$LOGS/idw.log")")")
echo "== heldout_eval.py --check (reads no held-out target)" | tee -a "$LOGS/status.txt"
python src/modeling/heldout_eval.py --check "${RUNS[@]}" > "$LOGS/check.log" 2>&1 \
  || fail "heldout_eval.py --check (see check.log)"
cat "$LOGS/check.log"

UPLOAD=(ridge_input ridge_mind idw)
if [ $FINAL = 1 ]; then
  echo "== heldout_eval.py --final (D9: once)" | tee -a "$LOGS/status.txt"
  python src/modeling/heldout_eval.py --final "${RUNS[@]}" > "$LOGS/final.log" 2>&1 \
    || fail "heldout_eval.py --final (see final.log)"
  UPLOAD+=(final)
fi

echo "== uploading runs" | tee -a "$LOGS/status.txt"
for L in "${UPLOAD[@]}"; do
  d=$(dirname "$(art "$LOGS/$L.log")")
  aws s3 cp "$d/" "$S3/runs/$(basename "$d")/" --recursive --quiet || fail "upload $L"
  echo "$L: $S3/runs/$(basename "$d")/" | tee -a "$LOGS/status.txt"
done
echo "DONE ($([ $FINAL = 1 ] && echo 'FINAL: the held-out evaluation ran' || echo 'check only: no held-out target read'))" \
  | tee -a "$LOGS/status.txt"
upload_logs
