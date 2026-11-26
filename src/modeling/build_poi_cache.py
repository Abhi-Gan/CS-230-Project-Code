#!/usr/bin/env python3
"""
build_poi_cache.py -- a POI-distance feature cache (the POI-only pilot, sibling of D8's
coordinate baseline, #48): each tract's "embedding" is, for every Overture Places
basic_category kept by the frequency filter, log1p of the tract's mean great-circle
distance (km) to its 3 nearest POIs of that category. Pulled directly off Overture Maps'
public S3 bucket via DuckDB -- no download of the full dataset. Same cache schema as
mind_cache.npz (geoid, embedding, lat, lon, manifest), so it is a drop-in --cache for
run_ridge_baseline.py-style scripts (here, run_poi_baseline.py), scored by the exact same
harness as MIND-ridge and the coordinate baseline: is POI-only input worth more than raw
location alone, cheaply, before investing in the HGI method properly.

Why DuckDB straight off S3, not the `overturemaps` CLI: the CLI (and this package's own
Python helpers) fetch every column of every matching row -- websites, phones, sources,
brand, ... Here only basic_category and each place's point are needed. A place's bbox IS
its point (confirmed against ST_X/ST_Y: equal to floating-point noise), so the point reads
straight off bbox.xmin/ymin with no geometry parsing. Over the whole CONUS bbox at once,
DuckDB's column projection and the parquet files' row-group statistics on the bbox columns
make this cheap: a count of ~20M categorized CONUS places took under 15s in testing. See
src/notebooks/poi_distance_pilot.ipynb for the small-bbox pilot this generalizes (its
SF/rural-Nebraska category counts matched this script's CONUS pull almost exactly).

Usage:
    # quick test: first N tracts only, written to poi_distance_features_dryrun/
    python build_poi_cache.py --limit 2000

    # full build (one national pull, cached locally; then every filtered tract)
    python build_poi_cache.py

    # re-pull Overture (a new release, or to pick up a changed --bbox)
    python build_poi_cache.py --refresh-places

    # then compare with MIND-ridge and the coordinate baseline on the same split
    cd ../modeling
    python run_poi_baseline.py --split-file ../../data/processed/splits/splits.parquet

Categories: kept if their CONUS count is at least --min-count (default 2000; printed
distribution lets you judge the cut). Each kept category's distance is computed from a
tract's 3 nearest POIs of that category nationally (--k); log1p'd (long right tail, like
other distance features in this project).

Output (--out-dir; default data/processed/poi_distance_features/, and ..._dryrun/ for --limit or
--dry-run): poi_cache.npz (geoid, embedding [N x P, log1p km], lat, lon, manifest -- the
shape run_ridge_baseline.py-style --cache loaders expect); poi_cache_manifest.json;
poi_cache_report.txt. Never writes into data/processed/mind_embeddings/.

The raw national pull (lon, lat, basic_category; CONUS bbox; categorized places only) is
cached locally at --raw-cache (default data/raw/overture_poi/places_conus.parquet) and
reused across runs; --refresh-places re-downloads it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_ridge_baseline import git_commit, parse_list  # noqa: E402

DEFAULT_TRACTS = REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet"
RAW_CACHE = REPO_ROOT / "data" / "raw" / "overture_poi" / "places_conus.parquet"
REAL_OUT = REPO_ROOT / "data" / "processed" / "poi_distance_features"
DRYRUN_OUT = REPO_ROOT / "data" / "processed" / "poi_distance_features_dryrun"
MIND_CACHE = REPO_ROOT / "data" / "processed" / "mind_embeddings"
EARTH_KM = 6371.0
CONUS_BBOX = (-125.0, 24.0, -66.0, 50.0)  # xmin, ymin, xmax, ymax


def latest_release() -> str:
    from overturemaps import core
    return core.get_latest_release()


def pull_places(raw_cache: Path, bbox, release: str, refresh: bool, log=print) -> pd.DataFrame:
    """CONUS places with a basic_category, as (lon, lat, category), pulled once via DuckDB
    straight off Overture's public S3 bucket and cached locally; reused unless refresh."""
    if raw_cache.exists() and not refresh:
        log(f"Reusing cached places pull: {raw_cache}")
        return pd.read_parquet(raw_cache)

    import duckdb
    con = duckdb.connect()
    con.execute("install httpfs; load httpfs;")
    con.execute("SET s3_region='us-west-2';")
    path = (f"s3://overturemaps-us-west-2/release/{release}/theme=places/type=place/"
            "*.parquet")
    xmin, ymin, xmax, ymax = bbox
    q = f"""
        SELECT t.bbox.xmin AS lon, t.bbox.ymin AS lat, t.basic_category AS category
        FROM read_parquet('{path}', hive_partitioning=1) AS t
        WHERE t.bbox.xmin BETWEEN {xmin} AND {xmax}
          AND t.bbox.ymin BETWEEN {ymin} AND {ymax}
          AND t.basic_category IS NOT NULL
    """
    log(f"Pulling Overture places release {release}, bbox {bbox} ...")
    t0 = time.time()
    df = con.execute(q).fetchdf()
    log(f"  {len(df):,} places, {df['category'].nunique():,} categories, "
        f"{time.time() - t0:.0f}s")
    raw_cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_cache)
    return df


def to_xyz(lat, lon):
    """Unit-sphere xyz for great-circle nearest-neighbor search (tract_geo.py's / the
    coordinate baseline's approach)."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def category_distances(places: pd.DataFrame, categories: list[str], tract_xyz: np.ndarray,
                       k: int, log=print) -> np.ndarray:
    """log1p of each tract's mean great-circle distance (km) to its k nearest POIs of each
    category, N_tracts x len(categories). A category with fewer than k POIs nationally
    (shouldn't happen above the frequency filter) gets NaN for every tract."""
    from scipy.spatial import cKDTree
    out = np.full((tract_xyz.shape[0], len(categories)), np.nan)
    groups = {c: g for c, g in places.groupby("category", sort=False)}
    for j, cat in enumerate(categories):
        g = groups.get(cat)
        if g is None or len(g) < k:
            continue
        tree = cKDTree(to_xyz(g["lat"].to_numpy(), g["lon"].to_numpy()))
        chord, _ = tree.query(tract_xyz, k=k)
        km = 2 * EARTH_KM * np.arcsin(np.minimum(chord / 2, 1.0))
        out[:, j] = np.log1p(km.mean(axis=1))
        if (j + 1) % 20 == 0 or j + 1 == len(categories):
            log(f"  {j + 1}/{len(categories)} categories done")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracts", type=Path, default=DEFAULT_TRACTS,
                   help="filtered tract file (GEOID, lat, lon)")
    p.add_argument("--raw-cache", type=Path, default=RAW_CACHE,
                   help="local cache of the national places pull")
    p.add_argument("--refresh-places", action="store_true",
                   help="re-pull Overture even if --raw-cache exists")
    p.add_argument("--release", default=None,
                   help="Overture release (default: the latest, via the overturemaps package)")
    p.add_argument("--bbox", default=",".join(str(x) for x in CONUS_BBOX),
                   help="xmin,ymin,xmax,ymax to pull places from (default: CONUS)")
    p.add_argument("--min-count", type=int, default=2000,
                   help="keep a category only if it has at least this many CONUS places")
    p.add_argument("--k", type=int, default=3, help="nearest POIs per category to average")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N tracts (quick test); always a dry run")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.limit is not None:
        args.dry_run = True
    if args.out_dir is None:
        args.out_dir = DRYRUN_OUT if args.dry_run else REAL_OUT
    out_dir = args.out_dir.resolve()
    if out_dir == MIND_CACHE.resolve():
        sys.exit(f"Refusing to write into {MIND_CACHE}: that is the MIND cache. Use the "
                 "default (poi_distance_features/) or another --out-dir.")
    if args.dry_run and out_dir == REAL_OUT.resolve():
        sys.exit(f"Refusing to write a dry-run or partial cache into {REAL_OUT}.")

    bbox = tuple(parse_list(args.bbox, float))
    if len(bbox) != 4:
        sys.exit("--bbox must be xmin,ymin,xmax,ymax")
    release = args.release or latest_release()

    t_start = time.time()
    places = pull_places(args.raw_cache, bbox, release, args.refresh_places)

    counts = places["category"].value_counts()
    categories = sorted(counts[counts >= args.min_count].index.tolist())
    print(f"{len(counts):,} categories seen nationally; {len(categories):,} kept at "
          f">= {args.min_count:,} places")
    print(counts.describe().to_string())

    tracts = pd.read_parquet(args.tracts, columns=["GEOID", "lat", "lon"])
    if args.limit is not None:
        tracts = tracts.iloc[: args.limit].copy()
    tract_xyz = to_xyz(tracts["lat"].to_numpy(), tracts["lon"].to_numpy())

    if args.dry_run and args.limit is None:
        print(f"Would compute {len(categories)} categories' distances for "
              f"{len(tracts):,} tracts. Dry run: nothing written.")
        return

    print(f"Computing distances for {len(tracts):,} tracts x {len(categories)} categories ...")
    t0 = time.time()
    embedding = category_distances(places, categories, tract_xyz, args.k)
    elapsed = time.time() - t0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "poi_distance", "feature": "log1p(mean great-circle km to k nearest POIs)",
        "k": args.k, "min_count": args.min_count, "bbox": list(bbox), "release": release,
        "categories": categories,
        "category_counts": {c: int(counts[c]) for c in categories},
        "n_places_pulled": int(len(places)), "n_categories_seen": int(len(counts)),
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tracts_path": str(args.tracts), "n_tracts": int(len(tracts)),
        "limit": args.limit, "dry_run": bool(args.dry_run),
        "raw_cache": str(args.raw_cache), "git_commit": git_commit(),
    }

    final = args.out_dir / "poi_cache.npz"
    with open(final, "wb") as f:
        np.savez(f, geoid=tracts["GEOID"].to_numpy(dtype=str), embedding=embedding.astype(np.float32),
                 lat=tracts["lat"].to_numpy(np.float64), lon=tracts["lon"].to_numpy(np.float64),
                 manifest=np.array(json.dumps(manifest)))
    (args.out_dir / "poi_cache_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    nan_frac = np.isnan(embedding).mean()
    report = (
        f"POI-distance feature cache{' (DRY RUN -- do not use)' if args.dry_run else ''}\n"
        f"Overture release {release}, bbox {bbox}\n"
        f"{len(places):,} CONUS places pulled; {len(counts):,} categories seen, "
        f"{len(categories):,} kept at >= {args.min_count:,} places; k = {args.k}\n"
        f"tracts: {len(tracts):,}\n"
        f"embedding shape: {embedding.shape}; {nan_frac:.2%} NaN\n"
        f"cache file: {final.name} ({final.stat().st_size / 1e6:.1f} MB)\n"
        f"elapsed: {elapsed:.1f}s ({time.time() - t_start:.1f}s total)\n"
    )
    (args.out_dir / "poi_cache_report.txt").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
