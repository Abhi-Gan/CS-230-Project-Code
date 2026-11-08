#!/usr/bin/env bash
# Pulls the processed ACS data from S3 into data/processed/ACS/ at the repo root.
# On EC2 this uses the instance role automatically. Locally, run
# `export AWS_PROFILE=cs230` first (see docs/AWS-Setup.md).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUCKET="cs-230-data"
SRC="s3://${BUCKET}/processed/ACS/acs_tracts_filtered.parquet"
DEST="${REPO_ROOT}/data/processed/ACS/acs_tracts_filtered.parquet"

echo "Checking AWS credentials..."
if ! aws sts get-caller-identity > /dev/null; then
  echo "No AWS credentials found. If you're running this locally, run" >&2
  echo "  export AWS_PROFILE=cs230" >&2
  echo "first (see docs/AWS-Setup.md). On EC2, check the instance role is attached." >&2
  exit 1
fi

mkdir -p "$(dirname "$DEST")"
echo "+ aws s3 cp $SRC $DEST"
aws s3 cp "$SRC" "$DEST"
