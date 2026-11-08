#!/usr/bin/env python3
"""
build_mind_cache.py -- builds the MIND embedding cache (data inventory C3).

Runs every tract point in tract_points.csv through the pretrained MIND coordinate
encoder (https://github.com/taylor-geospatial/mind) and caches the full 3072-d
embedding, float16, keyed by GEOID. This is the shared input every model and
baseline reads from (D1-D11); the input-width sweep (D5) is just truncation of
this cache.

If the MIND ONNX weights aren't already in data/mind_weights/ (e.g. on a fresh
EC2 checkout, since data/ is gitignored), they're downloaded from Hugging Face
automatically, same as src/test_mind_usage.ipynb does.

Usage:
    # quick timed test: first N points only, written to mind_embeddings_dryrun/
    python build_mind_cache.py --limit 1000 --dry-run

    # full run (~84k tracts)
    python build_mind_cache.py

Output (in --out-dir, default data/processed/mind_embeddings/; DRY RUN goes to
data/processed/mind_embeddings_dryrun/):
    mind_cache.npz          geoid (str array) + embedding (float16, N x 3072) array
    mind_cache_report.txt   row count, shape, timing, provider used
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # src/data_retrieval -> src -> repo root

EMBED_DIM = 3072


def load_session(weights_dir: Path):
    import onnxruntime as ort

    onnx_path = weights_dir / "mind.onnx"
    data_path = weights_dir / "mind.onnx.data"
    if not onnx_path.exists() or not data_path.exists():
        from huggingface_hub import hf_hub_download

        print(f"MIND weights not found in {weights_dir}, downloading from Hugging Face...")
        weights_dir.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo_id="taylor-geospatial/MIND", filename="mind.onnx", local_dir=weights_dir)
        hf_hub_download(repo_id="taylor-geospatial/MIND", filename="mind.onnx.data", local_dir=weights_dir)

    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def embed_all(session, lat: np.ndarray, lon: np.ndarray, batch_size: int) -> np.ndarray:
    from tqdm import tqdm

    n = len(lat)
    out = np.empty((n, EMBED_DIM), dtype=np.float16)
    # MIND takes [latitude, longitude] order (see data inventory B1 caveat).
    coords = np.stack([lat, lon], axis=1).astype(np.float32)
    for start in tqdm(range(0, n, batch_size), desc="embedding tracts"):
        end = min(start + batch_size, n)
        batch = session.run(None, {"latlon": coords[start:end]})[0]
        out[start:end] = np.asarray(batch, dtype=np.float16)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points-csv", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "tract_points.csv")
    p.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "data" / "mind_weights")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: data/processed/mind_embeddings "
                        "(or .../mind_embeddings_dryrun with --dry-run)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--limit", type=int, default=None, help="only embed the first N points (quick test)")
    p.add_argument("--dry-run", action="store_true", help="write to a DO-NOT-USE dryrun output dir")
    args = p.parse_args()

    out_dir = args.out_dir
    if out_dir is None:
        name = "mind_embeddings_dryrun" if args.dry_run else "mind_embeddings"
        out_dir = REPO_ROOT / "data" / "processed" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.points_csv, dtype={"GEOID": str})
    if args.limit is not None:
        df = df.iloc[: args.limit].copy()

    n_nan = int(df[["lat", "lon"]].isna().any(axis=1).sum())
    if n_nan:
        sys.exit(f"{n_nan} tract points have missing lat/lon -- fix tract_points.csv before caching")

    session = load_session(args.weights_dir)

    t0 = time.time()
    embedding = embed_all(session, df["lat"].to_numpy(), df["lon"].to_numpy(), args.batch_size)
    elapsed = time.time() - t0

    cache_path = out_dir / "mind_cache.npz"
    np.savez(cache_path, geoid=df["GEOID"].to_numpy(dtype=str), embedding=embedding)

    size_mb = cache_path.stat().st_size / 1e6
    report = (
        f"MIND embedding cache{' (DRY RUN -- do not use)' if args.dry_run else ''}\n"
        f"tracts embedded: {len(df)}\n"
        f"embedding shape: {embedding.shape}, dtype: {embedding.dtype}\n"
        f"cache file: {cache_path.name} ({size_mb:.1f} MB)\n"
        f"elapsed: {elapsed:.1f}s ({elapsed / max(len(df), 1) * 1000:.2f} ms/tract)\n"
        f"provider: {session.get_providers()}\n"
    )
    (out_dir / "mind_cache_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
