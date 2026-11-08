#!/usr/bin/env bash
# Pulls the small POC dataset (sklearn's diabetes dataset, staged in S3 by
# generate_upload_dataset.py) into data/poc/diabetes.csv at the repo root. Deliberately
# small and fast, since the POC is about proving the S3 + training +
# checkpoint + upload mechanics, not real data -- real training will need its
# own download step for the actual (large) ACS dataset once that's ready.
#
# On EC2 this uses the instance role automatically. Locally, run
# `export AWS_PROFILE=cs230` first (see docs/AWS-Setup.md).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUCKET="cs-230-data"
SRC="s3://${BUCKET}/poc/data/diabetes.csv"
DEST="${REPO_ROOT}/data/poc/diabetes.csv"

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
