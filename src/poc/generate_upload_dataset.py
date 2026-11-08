"""
Exports scikit-learn's standard `load_diabetes` regression dataset to CSV and
uploads it to S3, for the POC pipeline (download_poc_data.sh / train.py) to pull
down and train on. A real, well-known dataset rather than hand-rolled
synthetic data, but small enough to stay fast -- the point of the POC is
proving the S3 + training + checkpoint + upload mechanics, not model quality.

Run this locally, occasionally, whenever the POC dataset needs
(re)generating -- it's not part of the EC2 job flow, and nothing else in
src/poc/ needs scikit-learn, so it's deliberately not in requirements.txt.

Requires: pip install scikit-learn

Usage:
    python src/poc/generate_upload_dataset.py
"""
from __future__ import annotations

import csv
import subprocess
from pathlib import Path

from sklearn.datasets import load_diabetes

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/poc -> src -> repo root
LOCAL_CSV = REPO_ROOT / "data" / "poc" / "diabetes.csv"
S3_DEST = "s3://cs-230-data/poc/data/diabetes.csv"


def export() -> None:
    d = load_diabetes()
    cols = list(d.feature_names)

    LOCAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCAL_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["target"])
        for row, y in zip(d.data, d.target):
            w.writerow([*row.tolist(), float(y)])
    print(f"Wrote {len(d.data)} rows, {len(cols)} features to {LOCAL_CSV}")

    cmd = ["aws", "s3", "cp", str(LOCAL_CSV), S3_DEST]
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    export()
