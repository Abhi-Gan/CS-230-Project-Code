#!/usr/bin/env python3
"""
build_combined_cache.py -- concatenate two or more flat feature caches (same tracts) into
one cache for `run_mlp.py --input-kind raw` and `run_poi_baseline.py`. This is how the
final model's input is made: POI-distance features (`build_poi_cache.py`, 222-d) followed
by the width-64 HGI embedding (`run_hgi_training.sh`, 64-d), 286-d in all.

It is the script form of the cell in src/notebooks/hgi_vs_poi_pertarget.ipynb ("Does
HGI-64 add anything on top of POI-distance?") that built
data/processed/poi_hgi_combined/combined_cache.npz, with the same steps in the same order:
rows sorted by GEOID, each cache's embedding cast to float32 and concatenated in the order
given, lat/lon taken from the first cache, manifest kind "poi_distance_hgi". Run ids then
carry that kind (e.g. `...-poi_distance_hgi-...` for ridge, `w286g1` for the MLP).

Checks beyond the notebook's (each would otherwise fail later, in the loader): no GEOID
repeats within a cache, and lon (not only lat) agrees across caches to 1e-9.

Usage (from src/modeling/):
    python build_combined_cache.py \\
        --cache ../../data/processed/poi_distance_features/poi_cache.npz \\
        --cache ../../data/runs/<HGI job id>/embeddings/hgi_cache.npz

    # check-only: is a cache I already have the same as what this script builds?
    python build_combined_cache.py --cache ... --cache ... \\
        --compare ../../data/processed/poi_hgi_combined/combined_cache.npz

It refuses to overwrite an existing output (pass --force): later jobs pin this file by
SHA-256 (run_transfer_d17.sh, heldout_eval.py's provenance). A rebuilt file has the same
arrays but a different SHA-256, because np.savez stores write times and the manifest
records the source paths. `--compare` checks the arrays, which is what the models read.

Tests: python test_combined_cache.py (offline, seconds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "poi_hgi_combined" / "combined_cache.npz"
COORD_TOL = 1e-9  # the loader's tolerance (data.py) and the notebook's


class CombineError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_cache(path: Path):
    """geoid, embedding, lat, lon, manifest kind -- as the notebook's load_cache()."""
    with np.load(path, allow_pickle=False) as npz:
        missing = [k for k in ("geoid", "embedding", "lat", "lon") if k not in npz.files]
        if missing:
            raise CombineError(f"{path} lacks {missing}; expected a build_poi_cache.py / "
                               "train_hgi.py-style cache")
        kind = (json.loads(str(npz["manifest"])).get("kind")
                if "manifest" in npz.files else None)
        return (npz["geoid"].astype(str), npz["embedding"], npz["lat"].astype(float),
                npz["lon"].astype(float), kind)


def combine(paths):
    """The combined arrays (geoid, embedding, lat, lon) and per-source info, or CombineError."""
    if len(paths) < 2:
        raise CombineError("give at least two --cache files")
    loaded = []
    for p in paths:
        geoid, emb, lat, lon, kind = load_cache(p)
        if emb.ndim != 2 or len(emb) != len(geoid) or len(lat) != len(geoid) \
                or len(lon) != len(geoid):
            raise CombineError(f"{p}: embedding, geoid, lat and lon have different lengths")
        if len(np.unique(geoid)) != len(geoid):
            raise CombineError(f"GEOIDs repeat in {p}")
        order = np.argsort(geoid)
        loaded.append((p, geoid[order], emb[order], lat[order], lon[order], kind))

    p0, geoid0, _, lat0, lon0, _ = loaded[0]
    for p, geoid, _, lat, lon, _ in loaded[1:]:
        if set(geoid) != set(geoid0):
            only_a = len(set(geoid0) - set(geoid))
            only_b = len(set(geoid) - set(geoid0))
            raise CombineError(f"{p0.name} and {p} cover different tracts "
                               f"({only_a} only in the first, {only_b} only in this one)")
        if np.abs(lat - lat0).max() >= COORD_TOL or np.abs(lon - lon0).max() >= COORD_TOL:
            raise CombineError(f"{p0.name} and {p} disagree on tract coordinates")

    embedding = np.concatenate([e.astype(np.float32) for _, _, e, _, _, _ in loaded], axis=1)
    sources = [{"path": str(p), "kind": kind, "width": int(e.shape[1]),
                "sha256": sha256_file(p)} for p, _, e, _, _, kind in loaded]
    return geoid0, embedding, lat0, lon0, sources


def compare(arrays, existing: Path):
    """[(name, same?)] for each array against an existing cache."""
    geoid, embedding, lat, lon = arrays
    with np.load(existing, allow_pickle=False) as npz:
        other = {k: npz[k] for k in ("geoid", "embedding", "lat", "lon")}
    checks = [("geoid", np.array_equal(geoid, other["geoid"].astype(str))),
              ("embedding", embedding.dtype == other["embedding"].dtype
               and np.array_equal(embedding, other["embedding"])),
              ("lat", np.array_equal(lat, other["lat"].astype(float))),
              ("lon", np.array_equal(lon, other["lon"].astype(float)))]
    return checks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, action="append", required=True,
                   help="a feature cache; give it once per cache, in concatenation order "
                        "(the final model: POI-distance first, then HGI-64)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"output cache (default {DEFAULT_OUT.relative_to(REPO_ROOT)})")
    p.add_argument("--kind", default="poi_distance_hgi",
                   help="manifest kind; run ids and report labels use it")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out")
    p.add_argument("--compare", type=Path, default=None,
                   help="write nothing; check that this existing cache has the same arrays")
    args = p.parse_args(argv)

    try:
        geoid, embedding, lat, lon, sources = combine(args.cache)
    except CombineError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 1
    widths = " + ".join(f"{s['width']}-d {s['kind'] or 'unlabeled'}" for s in sources)
    print(f"Combined: {len(geoid):,} tracts, {embedding.shape[1]}-d ({widths})")
    nonfinite = int((~np.isfinite(embedding)).any(axis=1).sum())
    if nonfinite:
        print(f"Note: {nonfinite:,} tracts have NaN/inf features; the loader refuses them "
              "only if they are filtered tracts")

    if args.compare is not None:
        checks = compare((geoid, embedding, lat, lon), args.compare)
        for name, same in checks:
            print(f"  {'same' if same else 'DIFFERS':<8} {name}")
        same = all(s for _, s in checks)
        print(f"{args.compare}: {'identical arrays' if same else 'arrays differ'}")
        return 0 if same else 1

    if args.out.exists() and not args.force:
        print(f"STOPPED: {args.out} exists (later runs pin it by SHA-256); pass --force to "
              "overwrite, or --compare to check it", file=sys.stderr)
        return 1
    manifest = {"kind": args.kind, "sources": [s["path"] for s in sources],
                "source_details": sources,
                "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "builder": "src/modeling/build_combined_cache.py"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".partial")
    with open(tmp, "wb") as f:
        np.savez(f, geoid=geoid, embedding=embedding, lat=lat, lon=lon,
                 manifest=np.array(json.dumps(manifest)))
    os.replace(tmp, args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
