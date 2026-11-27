#!/usr/bin/env bash
# D17's held-out-family runs, start to finish: downloads the inputs from S3, checks them
# by SHA-256 against Abhi's 11/26 all-families run (REF below), trains the all-families
# model and the three rotations (run_mlp.py --holdout-family), runs plain ridge on the
# same input, writes transfer_report.py's report, and uploads every run to S3. Stops
# before training if any input differs, and uploads its logs (data/logs/) to
# s3://cs-230-data/runs/<UTC>-d17-logs/ whether it finishes or not. All five runs happen
# on the one machine running this, so their comparison can't pick up hardware or package
# differences. About 35 min of CPU; works on a laptop too, with the aws CLI configured.
#
#   (on EC2, from the repo root, on the branch with this file)
#   source .venv/bin/activate
#   tmux new -s d17 'bash src/modeling/run_transfer_d17.sh; sudo shutdown -h now'
set -uo pipefail  # no -e: a failed step is reported and the logs still upload

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$REPO_ROOT" || exit 1
S3=s3://cs-230-data
REF=20261126-161928-mlp-split-w286g1-pruned-ef2c3b      # Abhi's all-families run (11/26)
LOGS=data/logs
mkdir -p "$LOGS" data/processed/ACS data/processed/poi_hgi_combined
STAMP=$(date -u +%Y%m%d-%H%M%S)

upload_logs() { aws s3 cp "$LOGS/" "$S3/runs/$STAMP-d17-logs/" --recursive --quiet; }
fail() { echo "STOPPED: $1" | tee -a "$LOGS/status.txt"; upload_logs; exit 1; }
art() { grep '^Artifacts:' "$1" | tail -1 | cut -d' ' -f2-; }

echo "== downloading inputs" | tee "$LOGS/status.txt"
for d in splits target_analysis; do
  aws s3 cp "$S3/processed/$d/" "data/processed/$d/" --recursive --quiet || fail "download $d"
done
for f in BUILD_INFO.txt variables.csv acs_tracts_filtered.parquet; do
  aws s3 cp "$S3/processed/ACS/$f" "data/processed/ACS/$f" --quiet || fail "download $f"
done
aws s3 cp "$S3/processed/poi_hgi_combined/combined_cache.npz" \
  data/processed/poi_hgi_combined/combined_cache.npz --quiet || fail "download the cache"
aws s3 cp "$S3/runs/$REF/artifacts/run_info.json" "$LOGS/reference_run_info.json" --quiet \
  || fail "download the reference run_info.json"

echo "== checking inputs against $REF" | tee -a "$LOGS/status.txt"
python - "$LOGS/reference_run_info.json" > "$LOGS/check.log" 2>&1 <<'EOF'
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
bi = Path("data/processed/ACS/BUILD_INFO.txt")
sid = next((l.split(":", 1)[1].strip() for l in bi.read_text().splitlines()
            if l.startswith("Settings ID:")), None) if bi.exists() else None
ok &= sid == d.get("settings_id")
print(f"{'match' if sid == d.get('settings_id') else 'DIFFERS':<9} build settings")
print("All inputs match the reference run." if ok else "Some inputs differ.")
sys.exit(0 if ok else 1)
EOF
CHECK=$?
cat "$LOGS/check.log"
[ $CHECK -eq 0 ] || fail "inputs differ from the reference run (see check.log)"

ARGS=(--split-file data/processed/splits/splits.parquet --input-kind raw
      --cache data/processed/poi_hgi_combined/combined_cache.npz
      --hidden 512,512 --dropout 0.3 --weight-decay 0.01 --lr 0.001)

echo "== all families" | tee -a "$LOGS/status.txt"
python src/modeling/run_mlp.py "${ARGS[@]}" > "$LOGS/all.log" 2>&1 || fail "all-families run"
for F in demographics economic housing; do
  echo "== $F held out" | tee -a "$LOGS/status.txt"
  python src/modeling/run_mlp.py "${ARGS[@]}" --holdout-family "$F" \
    > "$LOGS/heldout-$F.log" 2>&1 || fail "$F rotation"
done
echo "== ridge on the same input" | tee -a "$LOGS/status.txt"
python src/modeling/run_poi_baseline.py --split-file data/processed/splits/splits.parquet \
  --cache data/processed/poi_hgi_combined/combined_cache.npz > "$LOGS/ridge.log" 2>&1 \
  || fail "ridge run"
echo "== transfer report" | tee -a "$LOGS/status.txt"
python src/modeling/transfer_report.py --all "$(art "$LOGS/all.log")" \
  --holdout "$(art "$LOGS/heldout-demographics.log")" \
  --holdout "$(art "$LOGS/heldout-economic.log")" \
  --holdout "$(art "$LOGS/heldout-housing.log")" \
  --ridge "$(art "$LOGS/ridge.log")" > "$LOGS/transfer.log" 2>&1 || fail "transfer report"

echo "== uploading runs" | tee -a "$LOGS/status.txt"
for L in all heldout-demographics heldout-economic heldout-housing ridge transfer; do
  d=$(dirname "$(art "$LOGS/$L.log")")
  aws s3 cp "$d/" "$S3/runs/$(basename "$d")/" --recursive --quiet || fail "upload $L"
  echo "$L: $S3/runs/$(basename "$d")/" | tee -a "$LOGS/status.txt"
done
echo "DONE" | tee -a "$LOGS/status.txt"
upload_logs
