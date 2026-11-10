#!/usr/bin/env python3
"""
build_mind_cache.py -- builds the MIND embedding cache (data inventory C3).

Runs every tract point in tract_points.csv through the pretrained MIND coordinate
encoder (https://github.com/taylor-geospatial/mind) and caches the full 3072-d
embedding, keyed by GEOID. This is the shared input every model and baseline reads
from (D1-D11); the input-width sweep (D5) is just truncation of this cache.

If the MIND ONNX weights aren't already in data/mind_weights/ (e.g. on a fresh EC2
checkout, since data/ is gitignored), they're downloaded from Hugging Face
automatically, same as src/notebooks/test_mind_usage.ipynb does.

Usage:
    # quick timed test: first N points only, always written to mind_embeddings_dryrun/
    python build_mind_cache.py --limit 1000

    # full run (~84k tracts), float16 (default) or float32
    python build_mind_cache.py
    python build_mind_cache.py --dtype float32

    # verify an existing cache against MIND: re-embed a seeded sample of tracts in
    # float32 and compare with the cached rows (writes only mind_cache_spotcheck.txt).
    # Run it once on a cache built before this version (which records neither its
    # coordinates nor its exact float16 rounding), and after any change of weights.
    # Its report, like mind_cache_check.txt, records the SHA-256 of the cache it checked.
    python build_mind_cache.py --spot-check 2000

Output (in --out-dir; default data/processed/mind_embeddings/, and
data/processed/mind_embeddings_dryrun/ for --dry-run or --limit):
    mind_cache.npz            arrays: geoid (str), embedding (N x 3072, float16 or
                              float32), lat, lon (the points embedded, float64), and
                              manifest (JSON: inputs, weight hashes, versions, float16
                              rounding measured against the float32 output)
    mind_cache_manifest.json  the same manifest, readable without numpy
    mind_cache_check.txt      check_mind_cache.py's report on the new cache
    mind_cache_report.txt     row count, shape, timing, provider; written last, so if
                              it is missing the build did not finish
    tract_points_subset.csv   --limit builds only: the points embedded, which the
                              check compares the partial cache against
    mind_cache_spotcheck.txt  --spot-check only: the comparison with MIND re-run; a
                              successful build removes it (it described the old cache)
    mind_cache.failed.npz,    a new cache that failed a check, and that check's
    mind_cache.failed_check.txt   report (removed by the next successful build)

Safeguards:
  - A partial (--limit) or --dry-run build can never be written into
    data/processed/mind_embeddings/, so it can't replace (or be uploaded over) the
    real cache.
  - The new cache is written to a temporary file and checked with
    check_mind_cache.py first. Only if no check FAILs does it replace mind_cache.npz;
    otherwise the old cache and all its files are left untouched, the new one is
    kept as mind_cache.failed.npz with its report in mind_cache.failed_check.txt, and
    the script exits 1. The float16 rounding check uses the exact numbers measured
    here against the float32 output, not check_mind_cache.py's estimate.
  - Embeddings are checked for NaN/inf in float32 and again after the float16 cast
    (float16 overflows to inf above 65,504).
  - The input order is fixed in code: MIND takes [latitude, longitude] (data
    inventory B1). check_mind_cache.py can't detect swapped coordinates; --spot-check
    can, because it compares against MIND run with the correct order.

Memory: a full float16 build peaked at about 0.9 GB in testing (83,763 points, with a
small stand-in model); MIND's own runtime memory comes on top. The float32 output is
never held in full, and the cache is released before the checks reload it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # src/data_retrieval -> src -> repo root
sys.path.insert(0, str(HERE))
import check_mind_cache as checks  # noqa: E402

EMBED_DIM = 3072
INPUT_NAME = "latlon"
HF_REPO = "taylor-geospatial/MIND"
WEIGHT_FILES = ("mind.onnx", "mind.onnx.data")
REAL_OUT = REPO_ROOT / "data" / "processed" / "mind_embeddings"
DRYRUN_OUT = REPO_ROOT / "data" / "processed" / "mind_embeddings_dryrun"
# Spot check: a value is "off" if it differs from MIND re-run by more than SPOT_TOL_SD of
# its dimension's spread across the sampled tracts (and by more than one float16 step).
# Real mismatches (rows misaligned, [lon, lat] input, other weights) differ by about a
# dimension's whole spread. Float32 arithmetic differs between machines (CPU type,
# onnxruntime version, threads) by far less, ~1e-5 of it in practice, but for values
# near zero that is more than a float16 step, so a step alone is the wrong yardstick.
SPOT_TOL_SD = 0.01
SPOT_FAIL_SHARE = 1e-3  # FAIL if more than this share of values is off


def load_session(weights_dir: Path, revision: str):
    """Returns (session, downloaded): downloaded is True if the weights were fetched now."""
    import onnxruntime as ort

    onnx_path = weights_dir / "mind.onnx"
    data_path = weights_dir / "mind.onnx.data"
    downloaded = False
    if not onnx_path.exists() or not data_path.exists():
        from huggingface_hub import hf_hub_download

        print(f"MIND weights not found in {weights_dir}, downloading from Hugging Face "
              f"(revision {revision})...")
        weights_dir.mkdir(parents=True, exist_ok=True)
        for name in WEIGHT_FILES:
            hf_hub_download(repo_id=HF_REPO, filename=name, local_dir=weights_dir,
                            revision=revision)
        downloaded = True

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    if INPUT_NAME not in names:
        sys.exit(f"MIND model inputs are {names}, expected '{INPUT_NAME}'; the weights "
                 "changed? Check the model card before going on.")
    return session, downloaded


class RoundingStats:
    """Exact float16 rounding effect per dimension, accumulated batch by batch:
    r = SD(float32 - float16) / SD(float32). Batches are merged with Chan et al.'s
    pairwise update, which stays accurate for dimensions with a large mean. Unlike
    check_mind_cache.py's estimate, this uses the float32 values themselves."""

    def __init__(self):
        self.n = 0
        self.mean = {k: np.zeros(EMBED_DIM) for k in ("x", "err")}
        self.m2 = {k: np.zeros(EMBED_DIM) for k in ("x", "err")}

    def update(self, x32: np.ndarray, x16: np.ndarray):
        nb = len(x32)
        if nb == 0:
            return
        x = x32.astype(np.float64)
        for k, v in (("x", x), ("err", x - x16.astype(np.float64))):
            mb = v.mean(axis=0)
            m2b = ((v - mb) ** 2).sum(axis=0)
            delta = mb - self.mean[k]
            tot = self.n + nb
            self.mean[k] = self.mean[k] + delta * nb / tot
            self.m2[k] = self.m2[k] + m2b + delta ** 2 * self.n * nb / tot
        self.n += nb

    def result(self) -> dict:
        sd_x = np.sqrt(self.m2["x"] / max(self.n, 1))
        sd_e = np.sqrt(self.m2["err"] / max(self.n, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(sd_x > 0, sd_e / sd_x, np.nan)
        finite = r[np.isfinite(r)]
        return {"mean_r2": float(np.mean(finite ** 2)) if finite.size else None,
                "max_r": float(np.max(finite)) if finite.size else None,
                "n_dims_r_above_0.1": int((finite > 0.1).sum()),
                "n_constant_dims_float32": int(np.isnan(r).sum())}


def embed(session, lat: np.ndarray, lon: np.ndarray, batch_size: int, desc: str,
          dtype=np.float32, stats: RoundingStats | None = None):
    """MIND embeddings, N x 3072, stored in `dtype`. MIND takes [latitude, longitude]
    order (data inventory B1); swapping them would still give smooth-looking
    embeddings, so the order is fixed here. Each batch is checked for NaN/inf in
    float32 and again after the cast (float16 overflows to inf above 65,504); with
    `stats`, float16 rounding is measured against the float32 batch. Only the stored
    array is kept: the full float32 output (about 1 GB) never exists at once."""
    from tqdm import tqdm

    n = len(lat)
    out = np.empty((n, EMBED_DIM), dtype=dtype)
    coords = np.stack([lat, lon], axis=1).astype(np.float32)
    for start in tqdm(range(0, n, batch_size), desc=desc):
        end = min(start + batch_size, n)
        batch = np.asarray(session.run(None, {INPUT_NAME: coords[start:end]})[0],
                           dtype=np.float32)
        if batch.shape != (end - start, EMBED_DIM):
            sys.exit(f"MIND returned shape {batch.shape} for {end - start} points; expected "
                     f"({end - start}, {EMBED_DIM})")
        if not np.isfinite(batch).all():
            sys.exit(f"MIND returned NaN/inf for points {start}-{end - 1}; nothing was written")
        with np.errstate(over="ignore"):
            cast = batch.astype(dtype)
        if not np.isfinite(cast).all():
            sys.exit(f"Values beyond {np.dtype(dtype).name}'s range (|x| > 65,504 for float16) "
                     f"at points {start}-{end - 1}; rerun with --dtype float32. Nothing was "
                     "written.")
        if stats is not None:
            stats.update(batch, cast)
        out[start:end] = cast
    return out


def sha256_file(path: Path) -> str:
    return checks.sha256_file(path)


def load_points(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"GEOID": str})
    dup = int(df["GEOID"].duplicated().sum())
    if dup:
        sys.exit(f"{dup} GEOIDs repeat in {path.name}; fix tract_points.csv before caching")
    n_nan = int(df[["lat", "lon"]].isna().any(axis=1).sum())
    if n_nan:
        sys.exit(f"{n_nan} tract points have missing lat/lon -- fix tract_points.csv before "
                 "caching")
    return df


def spot_check(args, session) -> int:
    """Compare an existing cache with MIND re-run in float32 on a seeded sample. Catches
    what check_mind_cache.py can't: swapped input order, other weights, rows whose
    GEOID sits with another tract's embedding. Returns the exit status."""
    cache = args.out_dir / "mind_cache.npz"
    if not cache.exists():
        sys.exit(f"--spot-check: no cache at {cache}")
    npz = np.load(cache, allow_pickle=False)
    geoid, emb = npz["geoid"].astype(str), npz["embedding"]
    if "lat" in npz.files:  # the points the cache was built from
        lat, lon = npz["lat"].astype(float), npz["lon"].astype(float)
        source = "coordinates stored in the cache"
    else:                   # older caches: assume today's tract_points.csv
        pts = load_points(args.points_csv).set_index("GEOID")
        missing = [g for g in geoid if g not in pts.index]
        if missing:
            sys.exit(f"--spot-check: {len(missing)} cache tracts aren't in "
                     f"{args.points_csv.name}; can't recover their coordinates")
        lat, lon = pts.loc[geoid, "lat"].to_numpy(float), pts.loc[geoid, "lon"].to_numpy(float)
        source = f"{args.points_csv.name} (the cache stores no coordinates)"
    rng = np.random.default_rng(args.seed)
    take = np.sort(rng.choice(len(geoid), size=min(args.spot_check, len(geoid)), replace=False))
    fresh = embed(session, lat[take], lon[take], args.batch_size, "spot check")
    cached = emb[take].astype(np.float32)
    scale = fresh.astype(np.float64).std(axis=0)  # each dimension's spread over the sample
    floor = float(np.median(scale[scale > 0])) if (scale > 0).any() else 1.0
    scale = np.where(scale > 0, scale, floor)     # constant dimensions: a typical spread
    diff = np.abs(cached.astype(np.float64) - fresh)
    tol = SPOT_TOL_SD * scale
    if emb.dtype == np.float16:
        tol = np.maximum(tol, np.spacing(np.abs(emb[take])).astype(np.float64))
    off = diff > tol
    share = float(off.mean())
    rows_off = int(off.any(axis=1).sum())
    rel_rms = np.sqrt((diff ** 2).mean(axis=0)) / scale  # per dimension, in spreads
    lines = [f"MIND cache spot check: {cache}",
             f"cache sha256 {sha256_file(cache)}",
             f"sampled tracts: {len(take):,} (seed {args.seed}); points from {source}",
             f"differences from MIND re-run, in units of each dimension's spread: RMS median "
             f"{np.median(rel_rms):.1e}, worst dimension {rel_rms.max():.1e}; largest single "
             f"value {float((diff / scale).max()):.1e} (a real mismatch is about 1)",
             f"values off by more than {SPOT_TOL_SD:g} of their dimension's spread: "
             f"{share:.2e} of all values, in {rows_off:,} of {len(take):,} rows "
             f"(fail above {SPOT_FAIL_SHARE:g})"]
    if emb.dtype == np.float16:
        acc = RoundingStats()
        acc.update(fresh, emb[take])
        st = acc.result()
        flat = int(((emb[take].astype(np.float32).std(axis=0) == 0)
                    & (fresh.std(axis=0) > 0)).sum())
        lines.append(f"float16 rounding on this sample: {st['mean_r2']:.1e} of the "
                     f"standardized input's variance; worst dimension r = {st['max_r']:.3f}")
        lines.append(f"dimensions constant in the cache but not in float32 (flattened by "
                     f"rounding): {flat}")
    verdict = "FAIL" if share > SPOT_FAIL_SHARE else "PASS"
    lines.append(f"Result: {verdict}" + ("; the cache does not match MIND at these points "
                                         "(rows misaligned, coordinates swapped, other "
                                         "weights, or the points moved since the build): "
                                         "rebuild it" if verdict == "FAIL" else ""))
    text = "\n".join(lines)
    print(text)
    (args.out_dir / "mind_cache_spotcheck.txt").write_text(text + "\n")
    return 1 if verdict == "FAIL" else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points-csv", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "tract_points.csv")
    p.add_argument("--filtered", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet",
                   help="filtered tract file, for the coverage check")
    p.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "data" / "mind_weights")
    p.add_argument("--hf-revision", default="main",
                   help="Hugging Face revision to download if the weights are missing "
                        "(the weights' SHA-256 is recorded either way)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: data/processed/mind_embeddings "
                        "(or .../mind_embeddings_dryrun with --dry-run or --limit)")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16",
                   help="float16 (default, ~0.5 GB) or float32 (~1 GB) if float16 rounding "
                        "fails check_mind_cache.py")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--limit", type=int, default=None,
                   help="only embed the first N points (quick test); always a dry run")
    p.add_argument("--dry-run", action="store_true", help="write to a DO-NOT-USE dryrun output dir")
    p.add_argument("--spot-check", type=int, default=None, metavar="N",
                   help="don't build: compare the cache in --out-dir with MIND re-run in "
                        "float32 on N sampled tracts")
    p.add_argument("--seed", type=int, default=0, help="sample seed for --spot-check")
    args = p.parse_args()

    if args.limit is not None and not args.dry_run:
        print("--limit builds only part of the cache, so it is a dry run.")
        args.dry_run = True
    if args.out_dir is None:
        args.out_dir = DRYRUN_OUT if args.dry_run else REAL_OUT
    if args.dry_run and args.out_dir.resolve() == REAL_OUT.resolve():  # --limit set dry_run
        sys.exit(f"Refusing to write a dry-run or partial cache into {REAL_OUT}: it would "
                 "replace the real cache (and be uploaded over it). Use the default "
                 "dry-run folder or another --out-dir.")

    if args.spot_check is not None:
        session, _ = load_session(args.weights_dir, args.hf_revision)
        sys.exit(spot_check(args, session))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_points(args.points_csv)
    if args.limit is not None:
        df = df.iloc[: args.limit].copy()

    session, downloaded = load_session(args.weights_dir, args.hf_revision)

    t0 = time.time()
    stats = RoundingStats() if args.dtype == "float16" else None
    embedding = embed(session, df["lat"].to_numpy(), df["lon"].to_numpy(), args.batch_size,
                      "embedding tracts", dtype=np.dtype(args.dtype), stats=stats)
    elapsed = time.time() - t0
    rounding = stats.result() if stats is not None else None

    import onnxruntime as ort
    manifest = {
        "format_version": 2,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_tracts": int(len(df)), "embed_dim": EMBED_DIM, "dtype": args.dtype,
        "input_name": INPUT_NAME, "input_order": "latitude, longitude",
        "points_csv": args.points_csv.name, "points_sha256": sha256_file(args.points_csv),
        "weights_sha256": {n: sha256_file(args.weights_dir / n) for n in WEIGHT_FILES},
        "hf_repo": HF_REPO, "weights_downloaded_this_run": downloaded,
        "hf_revision_downloaded": args.hf_revision if downloaded else None,
        "onnxruntime": ort.__version__, "numpy": np.__version__,
        "provider": session.get_providers(), "batch_size": args.batch_size,
        "limit": args.limit, "dry_run": bool(args.dry_run),
        "float16_rounding_exact": rounding,
    }

    # Write to a temporary file, check it, and only then replace the cache. A build that
    # fails leaves the old cache and all its files untouched. Once the new cache passes,
    # the old report and manifest sidecar are removed just before the swap and rewritten
    # after it, report last: if the report is missing, the build did not finish. The
    # manifest inside mind_cache.npz is the authoritative copy.
    final = args.out_dir / "mind_cache.npz"
    tmp = args.out_dir / "mind_cache.tmp.npz"
    failed = args.out_dir / "mind_cache.failed.npz"
    with open(tmp, "wb") as f:  # a file object, so numpy doesn't append ".npz"
        np.savez(f, geoid=df["GEOID"].to_numpy(dtype=str), embedding=embedding,
                 lat=df["lat"].to_numpy(dtype=np.float64), lon=df["lon"].to_numpy(dtype=np.float64),
                 manifest=np.array(json.dumps(manifest)))

    shape, dtype = embedding.shape, embedding.dtype
    del embedding  # the checks load the file again; don't hold two copies

    # A --limit build covers only part of tract_points.csv, so check it against the same
    # subset of points; the coverage check would otherwise fail by design.
    points_for_check = args.points_csv
    if args.limit is not None:
        points_for_check = args.out_dir / "tract_points_subset.csv"
        df.to_csv(points_for_check, index=False)
    # The checks read the temporary file (including the exact float16 rounding stored in
    # its manifest); the report names the file it is about to become.
    results = checks.run_checks(tmp, points_for_check,
                                None if args.limit is not None else args.filtered)
    check_text = checks.format_report(final, results)
    print(check_text)
    if any(r[0] == "FAIL" for r in results):
        os.replace(tmp, failed)
        (args.out_dir / "mind_cache.failed_check.txt").write_text(check_text + "\n")
        sys.exit(f"\nThe new cache failed a check; it was kept as {failed.name} (report in "
                 f"mind_cache.failed_check.txt) and {final.name} was left unchanged.")
    # the old report, manifest and spot check describe the cache about to be replaced
    for stale in ("mind_cache_report.txt", "mind_cache_manifest.json",
                  "mind_cache_spotcheck.txt"):
        (args.out_dir / stale).unlink(missing_ok=True)
    os.replace(tmp, final)
    for stale in (failed, args.out_dir / "mind_cache.failed_check.txt"):
        stale.unlink(missing_ok=True)
    (args.out_dir / "mind_cache_check.txt").write_text(check_text + "\n")
    (args.out_dir / "mind_cache_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    size_mb = final.stat().st_size / 1e6
    report = (
        f"MIND embedding cache{' (DRY RUN -- do not use)' if args.dry_run else ''}\n"
        f"tracts embedded: {len(df)}\n"
        f"embedding shape: {shape}, dtype: {dtype}\n"
        f"cache file: {final.name} ({size_mb:.1f} MB)\n"
        f"elapsed: {elapsed:.1f}s ({elapsed / max(len(df), 1) * 1000:.2f} ms/tract)\n"
        f"provider: {session.get_providers()}\n"
        + (f"float16 rounding (exact): {rounding['mean_r2']:.1e} of the standardized "
           f"input's variance; worst dimension r = {rounding['max_r']:.3f}\n"
           if rounding and rounding["mean_r2"] is not None else "")
        + "checks: see mind_cache_check.txt\n"
    )
    (args.out_dir / "mind_cache_report.txt").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
