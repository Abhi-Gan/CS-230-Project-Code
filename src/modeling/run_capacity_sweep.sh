#!/usr/bin/env bash
# Capacity sweep for the Matryoshka MLP: trains each architecture below on the real
# split's PUMA-grouped CV folds (with fold buffers), everything else at run_mlp.py's
# defaults, then selects one with capacity_sweep.py (the 1-SE rule, as D6). Uploads
# data/runs/ to S3 at the end whether or not a run failed. About 5-10 min per
# architecture on a g4dn.xlarge (the larger ones take longer).
#
#   cd src/modeling && tmux new -s capacity
#   ./run_capacity_sweep.sh ; sudo shutdown -h now
#
# Extra run_mlp.py options (the same for every architecture) can be passed through:
#   ./run_capacity_sweep.sh --lr 3e-4
set -uo pipefail  # no -e: later runs, the selection and the upload still happen

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$HERE"

SPLIT_FILE="../../data/processed/splits/splits.parquet"
RUNS="$REPO_ROOT/data/runs"
ARCHS=("512" "1024" "512,512" "1024,1024" "2048,2048" "1024,1024,1024" "1024,1024,1024,1024" "2048,1024,512")
status=0

mkdir -p "$RUNS"
marker="$(mktemp)"   # runs newer than this file are this sweep's
for h in "${ARCHS[@]}"; do
  echo "=== hidden $h"
  python run_mlp.py --split-file "$SPLIT_FILE" --hidden "$h" "$@" || status=1
done

new=()
while IFS= read -r d; do new+=("$d"); done < <(find "$RUNS" -maxdepth 1 -type d -name '*-mlp-split-*' -newer "$marker" | sort)
rm -f "$marker"
if [ "${#new[@]}" -ge 2 ]; then
  python capacity_sweep.py "${new[@]}" || status=1
else
  echo "fewer than two architectures finished; no selection" ; status=1
fi

echo "+ aws s3 cp $RUNS/ s3://cs-230-data/runs/ --recursive"
aws s3 cp "$RUNS/" s3://cs-230-data/runs/ --recursive  # always, win or lose

exit "$status"
