#!/usr/bin/env bash
# Uploads this run's local checkpoints/artifacts up to S3, under the
# POC-only cs-230-data/poc prefix (never the real processed/ or runs/ prefixes).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUCKET="cs-230-data"
SRC="${REPO_ROOT}/data/poc/runs/"
DEST="s3://${BUCKET}/poc/runs/"

echo "+ aws s3 cp $SRC $DEST --recursive"
aws s3 cp "$SRC" "$DEST" --recursive
