#!/usr/bin/env python3
"""
build_multipoint_cache.py -- a multi-point MIND input (D10's "population-weighted average
of MIND" option): each tract's embedding is the population-weighted mean of MIND at the
2020 Centers of Population of its block groups, instead of MIND at one tract point.

Why: a tract is an area, and one point (the tract's population-weighted center) can sit
between neighborhoods that MIND tells apart. Averaging over where the tract's people
live gives the model a fuller picture of the tract. The output is a drop-in MIND cache
(same arrays, N x 3072, same GEOIDs and recorded tract points as mind_cache.npz), so
every runner takes it with --cache and nothing else changes: widths, chunk penalties,
probes and folds all work as before.

Source (data inventory A2's block-group sibling): Census Bureau 2020 Centers of
Population by block group, one text file per state,
    https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG{ss}.txt
(columns STATEFP, COUNTYFP, TRACTCE, BLKGRPCE, POPULATION, LATITUDE, LONGITUDE),
downloaded once into data/raw/ref/ and reused, like the tract files. Connecticut's
2020-coded tracts are mapped to the ACS's 2022 codes with the same crosswalk (A4).

Per tract: its block groups with POPULATION > 0 and a location, weighted by population.
A tract with none (water-only, or no 2020 population) keeps its single tract point
(weight 1), so every tract in tract_points.csv gets a row. The cache records how many
points each tract used (n_points).

Usage:
    # quick test: first N tracts only, written to mind_embeddings_bg_dryrun/
    python build_multipoint_cache.py --limit 2000

    # full build (~250k block groups; about 6 minutes on CPU at MIND's ~1.4 ms/point)
    python build_multipoint_cache.py

    # then compare it with the single-point cache on the same split (D10's switch gate)
    cd ../modeling
    python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet \\
        --cache ../../data/processed/mind_embeddings_bg/mind_cache.npz
    python compare_inputs.py --a <single-point ridge run> --b <multi-point ridge run>

Output (--out-dir; default data/processed/mind_embeddings_bg/, and ..._bg_dryrun/ for
--limit or --dry-run): mind_cache.npz with geoid, embedding, lat, lon (the tract's own
point from tract_points.csv, so the loader's stale-cache check still applies), n_points
and manifest; mind_cache_manifest.json, mind_cache_check.txt (check_mind_cache.py's
checks, run before the cache is kept) and mind_cache_report.txt (written last). A cache
that fails a check is kept as mind_cache.failed.npz and the old cache is left alone, as
in build_mind_cache.py. Never writes into data/processed/mind_embeddings/ (the
single-point cache).

Memory: tracts are embedded in chunks (--chunk-tracts), so the float32 embeddings of all
block groups never exist at once; the output is about 0.5 GB in float16.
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
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import acs_slice as S  # noqa: E402  (Census download, parsing and the Connecticut remap)
import build_mind_cache as B  # noqa: E402
import check_mind_cache as checks  # noqa: E402

BG_URL = ("https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/"
          "CenPop2020_Mean_BG{state}.txt")
REAL_OUT = REPO_ROOT / "data" / "processed" / "mind_embeddings_bg"
DRYRUN_OUT = REPO_ROOT / "data" / "processed" / "mind_embeddings_bg_dryrun"
SINGLE_POINT_OUT = B.REAL_OUT


def load_block_groups(states, raw: Path, refresh: bool = False, report=None) -> pd.DataFrame:
    """Block-group centers of population for the given state FIPS codes: one row per
    block group with the tract GEOID it belongs to (Connecticut remapped to 2022 codes),
    its 2020 population and its location."""
    report = [] if report is None else report
    frames = []
    for st in sorted(states):
        url = BG_URL.format(state=st)
        d = S.read_table_flex(S.download_cached(url, raw / "ref" / url.rsplit("/", 1)[1], refresh))
        f = pd.DataFrame({"pop": pd.to_numeric(d["POPULATION"], errors="coerce"),
                          "lat": pd.to_numeric(d["LATITUDE"], errors="coerce"),
                          "lon": pd.to_numeric(d["LONGITUDE"], errors="coerce")})
        f.index = S.geoid_from(d)
        if st == "09":
            f = S.ct_remap(f, raw, refresh, "block-group centers of population", report)
        frames.append(f)
    out = pd.concat(frames) if frames else pd.DataFrame(columns=["pop", "lat", "lon"])
    out.index.name = "GEOID"
    return out.reset_index()


def tract_points_multi(tracts: pd.DataFrame, bg: pd.DataFrame):
    """The points and weights for each tract, in tracts' order. Returns (lat, lon, w,
    starts, n_points, fallback): the points of tract i are rows starts[i] to
    starts[i] + n_points[i] - 1, with weights summing to 1; fallback[i] is True where
    the tract had no usable block group and keeps its own point."""
    ok = (bg["pop"] > 0) & bg["lat"].notna() & bg["lon"].notna()
    g = bg[ok & bg["GEOID"].isin(set(tracts["GEOID"]))]
    groups = {k: v for k, v in g.groupby("GEOID", sort=False)}
    lat, lon, w, n = [], [], [], []
    fallback = np.zeros(len(tracts), bool)
    for i, (geoid, tlat, tlon) in enumerate(tracts[["GEOID", "lat", "lon"]].itertuples(index=False)):
        v = groups.get(geoid)
        if v is None:
            lat.append([tlat]); lon.append([tlon]); w.append([1.0]); n.append(1)
            fallback[i] = True
        else:
            p = v["pop"].to_numpy(float)
            lat.append(v["lat"].to_numpy(float)); lon.append(v["lon"].to_numpy(float))
            w.append(p / p.sum()); n.append(len(v))
    n = np.array(n, int)
    starts = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(int)
    cat = (lambda a: np.concatenate(a) if a else np.zeros(0))
    return cat(lat), cat(lon), cat(w), starts, n, fallback


def embed_pooled(session, lat, lon, w, starts, n_points, *, dtype, chunk_tracts=2000,
                 batch_size=512, stats=None):
    """The weighted mean of MIND over each tract's points, N_tracts x 3072 in `dtype`.
    Embeds chunk_tracts tracts' points at a time in float32 (MIND's [latitude, longitude]
    order, fixed in build_mind_cache.py), checks them for NaN/inf, pools, and casts;
    `stats` measures the float16 rounding of the pooled values."""
    from tqdm import tqdm
    N = len(starts)
    out = np.empty((N, B.EMBED_DIM), dtype=dtype)
    for a in tqdm(range(0, N, chunk_tracts), desc="embedding block groups"):
        b = min(a + chunk_tracts, N)
        lo, hi = starts[a], starts[b - 1] + n_points[b - 1]
        coords = np.stack([lat[lo:hi], lon[lo:hi]], axis=1).astype(np.float32)
        emb = np.empty((hi - lo, B.EMBED_DIM), np.float32)
        for s in range(0, hi - lo, batch_size):
            e = min(s + batch_size, hi - lo)
            batch = np.asarray(session.run(None, {B.INPUT_NAME: coords[s:e]})[0], np.float32)
            if batch.shape != (e - s, B.EMBED_DIM):
                sys.exit(f"MIND returned shape {batch.shape} for {e - s} points; expected "
                         f"({e - s}, {B.EMBED_DIM})")
            emb[s:e] = batch
        if not np.isfinite(emb).all():
            sys.exit(f"MIND returned NaN/inf for tracts {a}-{b - 1}; nothing was written")
        pooled = np.add.reduceat(emb.astype(np.float64) * w[lo:hi, None],
                                 starts[a:b] - lo, axis=0).astype(np.float32)
        with np.errstate(over="ignore"):
            cast = pooled.astype(dtype)
        if not np.isfinite(cast).all():
            sys.exit(f"Values beyond {np.dtype(dtype).name}'s range at tracts {a}-{b - 1}; "
                     "rerun with --dtype float32. Nothing was written.")
        if stats is not None:
            stats.update(pooled, cast)
        out[a:b] = cast
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points-csv", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "tract_points.csv",
                   help="tract points (the GEOIDs to cover, and each tract's fallback point)")
    p.add_argument("--filtered", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet",
                   help="filtered tract file, for the coverage check")
    p.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw",
                   help="where the block-group files are cached (ref/)")
    p.add_argument("--refresh", action="store_true", help="download the block-group files again")
    p.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "data" / "mind_weights")
    p.add_argument("--hf-revision", default="main")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--chunk-tracts", type=int, default=2000)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N tracts (quick test); always a dry run")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.limit is not None:
        args.dry_run = True
    if args.out_dir is None:
        args.out_dir = DRYRUN_OUT if args.dry_run else REAL_OUT
    out_dir = args.out_dir.resolve()
    if out_dir == SINGLE_POINT_OUT.resolve():
        sys.exit(f"Refusing to write into {SINGLE_POINT_OUT}: that is the single-point "
                 "cache. Use the default (mind_embeddings_bg/) or another --out-dir.")
    if args.dry_run and out_dir == REAL_OUT.resolve():
        sys.exit(f"Refusing to write a dry-run or partial cache into {REAL_OUT}.")

    tracts = B.load_points(args.points_csv)
    if args.limit is not None:
        tracts = tracts.iloc[: args.limit].copy()
    states = set(tracts["GEOID"].str[:2])
    remap = []
    bg = load_block_groups(states, args.raw_dir, args.refresh, remap)
    lat, lon, w, starts, n_points, fallback = tract_points_multi(tracts, bg)
    print(f"{len(tracts):,} tracts in {len(states)} states; {len(bg):,} block groups read, "
          f"{len(lat):,} points to embed (median {int(np.median(n_points))} per tract); "
          f"{int(fallback.sum()):,} tracts keep their single point")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    session, downloaded = B.load_session(args.weights_dir, args.hf_revision)
    t0 = time.time()
    stats = B.RoundingStats() if args.dtype == "float16" else None
    embedding = embed_pooled(session, lat, lon, w, starts, n_points, dtype=np.dtype(args.dtype),
                             chunk_tracts=args.chunk_tracts, batch_size=args.batch_size,
                             stats=stats)
    elapsed = time.time() - t0
    rounding = stats.result() if stats is not None else None

    try:
        import onnxruntime as ort
        ort_version = ort.__version__
    except ImportError:  # only the version is recorded; load_session needs the package
        ort_version = None
    bg_files = sorted((args.raw_dir / "ref").glob("CenPop2020_Mean_BG*.txt"))
    manifest = {
        "format_version": 2, "kind": "multipoint",
        "pooling": "population-weighted mean of MIND over 2020 block-group centers of "
                   "population; tracts without one keep their tract point",
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_tracts": int(len(tracts)), "n_points": int(len(lat)),
        "n_fallback_tracts": int(fallback.sum()),
        "points_per_tract": {"median": float(np.median(n_points)), "max": int(n_points.max())},
        "embed_dim": B.EMBED_DIM, "dtype": args.dtype,
        "input_name": B.INPUT_NAME, "input_order": "latitude, longitude",
        "points_csv": args.points_csv.name, "points_sha256": B.sha256_file(args.points_csv),
        "block_group_source": BG_URL,
        "block_group_files_sha256": {f.name: B.sha256_file(f) for f in bg_files
                                     if f.name[-6:-4] in states},
        "connecticut": remap,
        "weights_sha256": {n: B.sha256_file(args.weights_dir / n) for n in B.WEIGHT_FILES},
        "hf_repo": B.HF_REPO, "weights_downloaded_this_run": downloaded,
        "onnxruntime": ort_version, "numpy": np.__version__,
        "provider": session.get_providers(), "batch_size": args.batch_size,
        "limit": args.limit, "dry_run": bool(args.dry_run),
        "float16_rounding_exact": rounding,
    }

    final, tmp = args.out_dir / "mind_cache.npz", args.out_dir / "mind_cache.tmp.npz"
    failed = args.out_dir / "mind_cache.failed.npz"
    with open(tmp, "wb") as f:
        np.savez(f, geoid=tracts["GEOID"].to_numpy(dtype=str), embedding=embedding,
                 lat=tracts["lat"].to_numpy(np.float64), lon=tracts["lon"].to_numpy(np.float64),
                 n_points=n_points, manifest=np.array(json.dumps(manifest)))
    shape, dtype = embedding.shape, embedding.dtype
    del embedding

    points_for_check = args.points_csv
    if args.limit is not None:
        points_for_check = args.out_dir / "tract_points_subset.csv"
        tracts.to_csv(points_for_check, index=False)
    results = checks.run_checks(tmp, points_for_check,
                                None if args.limit is not None else args.filtered)
    check_text = checks.format_report(final, results)
    print(check_text)
    if any(r[0] == "FAIL" for r in results):
        os.replace(tmp, failed)
        (args.out_dir / "mind_cache.failed_check.txt").write_text(check_text + "\n")
        sys.exit(f"\nThe new cache failed a check; it was kept as {failed.name} and "
                 f"{final.name} was left unchanged.")
    for stale in ("mind_cache_report.txt", "mind_cache_manifest.json", "mind_cache_spotcheck.txt"):
        (args.out_dir / stale).unlink(missing_ok=True)
    os.replace(tmp, final)
    for stale in (failed, args.out_dir / "mind_cache.failed_check.txt"):
        stale.unlink(missing_ok=True)
    (args.out_dir / "mind_cache_check.txt").write_text(check_text + "\n")
    (args.out_dir / "mind_cache_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    report = (
        f"Multi-point MIND cache (block-group centers of population, population-weighted)"
        f"{' (DRY RUN -- do not use)' if args.dry_run else ''}\n"
        f"tracts: {len(tracts)}; points embedded: {len(lat)} (median "
        f"{int(np.median(n_points))}, max {int(n_points.max())} per tract); "
        f"{int(fallback.sum())} tracts kept their single point\n"
        f"embedding shape: {shape}, dtype: {dtype}\n"
        f"cache file: {final.name} ({final.stat().st_size / 1e6:.1f} MB)\n"
        f"elapsed: {elapsed:.1f}s ({elapsed / max(len(lat), 1) * 1000:.2f} ms/point)\n"
        + (f"float16 rounding (exact): {rounding['mean_r2']:.1e} of the standardized input's "
           f"variance; worst dimension r = {rounding['max_r']:.3f}\n"
           if rounding and rounding["mean_r2"] is not None else "")
        + "checks: see mind_cache_check.txt\n")
    (args.out_dir / "mind_cache_report.txt").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
