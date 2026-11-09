#!/usr/bin/env python3
"""
check_mind_cache.py -- validates the MIND embedding cache (data inventory C3) before
anything trains on it.

Usage:
    python check_mind_cache.py                     # default cache, points and tract files
    python check_mind_cache.py --cache data/processed/mind_embeddings_dryrun/mind_cache.npz

build_mind_cache.py runs these same checks right after it writes a cache.

Checks. FAIL means do not train on this cache; WARN means look before using it.
  1. Structure: arrays 'geoid' and 'embedding'; embedding is N x 3072, float16 or float32.
  2. GEOIDs: 11-digit strings, all unique.
  3. Coverage: the cache holds exactly the tracts in tract_points.csv, and every tract
     in acs_tracts_filtered.parquet. Row order may differ; loaders join on GEOID.
     Caches written by the current build_mind_cache.py also store each tract's lat/lon;
     those must equal tract_points.csv's, or the points changed after the cache was
     built (e.g. D10 centroid snapping) and the cache is stale.
  4. Finite: no NaN or infinite values (float16 overflows to inf above 65,504).
  5. Float16 rounding: for each dimension, r = estimated rounding-noise SD / that
     dimension's SD across tracts. Rounding to float16 adds noise of up to about 0.03%
     of a value's magnitude, which only matters for a dimension whose values vary
     little relative to their size; after standardization, r^2 is the share of that
     dimension's variance that is rounding noise. Because the remedy is cheap
     (build_mind_cache.py --dtype float32, about 1 GB instead of 0.5 GB), the bar is
     strict: WARN if any r > 0.1 (noise above 1% of a dimension's variance); FAIL if
     the mean of r^2 over dimensions exceeds 1e-3 (noise above 0.1% of the whole
     standardized input) or any r > 0.5 (a dimension more than 25% noise).
     Caches from the current build_mind_cache.py record the exact rounding effect,
     measured against the float32 output before the cast; the check uses those exact
     numbers when present and an estimate otherwise (the estimate assumes rounding
     error spread evenly over each float16 step, so it errs on the high side).
     Constant dimensions are a WARN: standardization must skip them. From an older
     float16 cache alone you can't tell whether one was constant from the start or was
     flattened by rounding (spread below half a float16 step rounds to a single
     value); the exact numbers show it (a flattened dimension has r of about 1, a
     FAIL), and for older caches the float32 spot check (build_mind_cache.py
     --spot-check) settles it.
  6. Duplicates: identical embedding rows for different tracts (WARN, with how many
     share coordinates, which is the expected cause).
  7. Geography: for a seeded sample of tracts, the embedding distance to the nearest
     tract (by location) versus to a random tract. MIND varies smoothly in space, so
     the ratio of medians is well below 1 when every row sits with its own GEOID;
     shuffled or misaligned rows give about 1. FAIL at 0.8 or above. This cannot
     detect [lat, lon] passed in the wrong order (that is a one-to-one relabeling, so
     neighbors stay neighbors); build_mind_cache.py fixes the order in code.
  8. Provenance (current caches only): the manifest stored in the cache, including
     whether it was a dry run or a partial (--limit) build, and whether
     tract_points.csv has changed since (by hash; check 3 compares coordinates).

Prints a report, writes it next to the cache as mind_cache_check.txt (unless
--no-report-file, or there is no cache file to check), and exits 1 if any check FAILs. The report records the SHA-256 of the
cache file it checked; src/modeling/data.py applies a report only to the file it
describes, so a report left next to a replaced cache (e.g. one downloaded from S3) is
ignored with a warning rather than trusted. Needs about 0.85 GB of memory and
10 seconds for the full ~84k-tract float16 cache (the cache itself is 0.5 GB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # src/data_retrieval -> src -> repo root
DEFAULT_CACHE = REPO_ROOT / "data" / "processed" / "mind_embeddings" / "mind_cache.npz"
DEFAULT_POINTS = REPO_ROOT / "data" / "processed" / "ACS" / "tract_points.csv"
DEFAULT_FILTERED = REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet"

EMBED_DIM = 3072
ROUNDING_WARN = 0.1      # any dimension: rounding-noise SD / dimension SD
ROUNDING_FAIL = 0.5      # any dimension
ROUNDING_FAIL_MEAN = 1e-3  # mean over dimensions of (noise SD / SD)^2
GEO_FAIL = 0.8                            # median NN distance / median random distance
GEO_SAMPLE = 2000
COORD_TOL = 1e-9                          # degrees
COL_BLOCK = 32                            # columns per block in check 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(npz) -> dict | None:
    """The JSON manifest stored in caches from the current build_mind_cache.py, or None."""
    if "manifest" not in npz.files:
        return None
    return json.loads(str(npz["manifest"]))


def _unit_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def run_checks(cache: Path, points: Path, filtered: Path | None, seed: int = 0):
    """Run every check. Returns a list of (level, check, message), level in
    PASS / WARN / FAIL / SKIP. Stops early only when later checks can't run."""
    out = []

    def add(level, check, msg):
        out.append((level, check, msg))

    # 1. structure ------------------------------------------------------------------
    if not cache.exists():
        add("FAIL", "structure", f"cache not found: {cache}")
        return out
    add("INFO", "file", f"sha256 {sha256_file(cache)}")
    npz = np.load(cache, allow_pickle=False)
    missing = [k for k in ("geoid", "embedding") if k not in npz.files]
    if missing:
        add("FAIL", "structure", f"arrays missing from the cache: {missing}")
        return out
    geoid = npz["geoid"].astype(str)
    emb = npz["embedding"]
    if emb.ndim != 2 or emb.shape[1] != EMBED_DIM or emb.shape[0] != len(geoid):
        add("FAIL", "structure", f"embedding shape {emb.shape} with {len(geoid)} GEOIDs; "
                                 f"expected N x {EMBED_DIM} with N = number of GEOIDs")
        return out
    if emb.dtype not in (np.float16, np.float32):
        add("FAIL", "structure", f"embedding dtype {emb.dtype}; expected float16 or float32")
        return out
    add("PASS", "structure", f"{emb.shape[0]:,} tracts x {emb.shape[1]} dims, {emb.dtype}")
    manifest = read_manifest(npz)

    # 2. GEOIDs ------------------------------------------------------------------------
    bad_fmt = int((~pd.Series(geoid).str.fullmatch(r"\d{11}")).sum())
    n_dup = len(geoid) - len(set(geoid))
    if bad_fmt or n_dup:
        add("FAIL", "geoids", f"{bad_fmt} not 11-digit strings, {n_dup} repeated")
        return out
    add("PASS", "geoids", "11-digit strings, all unique")

    # 3. coverage --------------------------------------------------------------------
    if not points.exists():
        add("FAIL", "coverage", f"points file not found: {points}")
        return out
    pts = pd.read_csv(points, dtype={"GEOID": str})
    if pts["GEOID"].duplicated().any():
        add("FAIL", "coverage", f"{int(pts['GEOID'].duplicated().sum())} GEOIDs repeat in "
                                f"{points.name}; fix the points file first")
        return out
    pts_set, cache_set = set(pts["GEOID"]), set(geoid)
    lacking, extra = pts_set - cache_set, cache_set - pts_set
    if lacking or extra:
        add("FAIL", "coverage", f"{len(lacking):,} tracts in tract_points.csv are not in the "
                                f"cache; {len(extra):,} cache tracts are not in "
                                f"tract_points.csv (e.g. {sorted(lacking or extra)[:3]})")
    else:
        add("PASS", "coverage", f"same {len(pts_set):,} tracts as tract_points.csv")
    if filtered is not None and filtered.exists():
        fgeo = set(pd.read_parquet(filtered, columns=["GEOID"])["GEOID"].astype(str))
        miss_f = fgeo - cache_set
        if miss_f:
            add("FAIL", "coverage", f"{len(miss_f):,} filtered tracts have no embedding")
        else:
            add("PASS", "coverage", f"all {len(fgeo):,} filtered tracts have an embedding")
    else:
        add("SKIP", "coverage", "acs_tracts_filtered.parquet not found; filtered coverage "
                                "not checked")
    pts_idx = pts.set_index("GEOID")
    in_both = [g in pts_set for g in geoid]
    if "lat" in npz.files and "lon" in npz.files:
        both = np.array(in_both)
        ref = pts_idx.loc[geoid[both], ["lat", "lon"]].to_numpy(dtype=float)
        got = np.column_stack([npz["lat"][both], npz["lon"][both]]).astype(float)
        moved = int((np.abs(ref - got) > COORD_TOL).any(axis=1).sum())
        if moved:
            add("FAIL", "coverage", f"{moved:,} tracts have different coordinates in "
                                    "tract_points.csv than when the cache was built; rebuild")
        else:
            add("PASS", "coverage", "stored coordinates match tract_points.csv")
    else:
        add("SKIP", "coverage", "cache stores no coordinates (built before they were "
                                "recorded); check 7 tests row alignment instead")

    # 4. finite --------------------------------------------------------------------------
    row_ok = np.empty(len(emb), dtype=bool)  # every value in the row is finite
    n_bad = 0
    for start in range(0, len(emb), 8192):
        fin = np.isfinite(emb[start:start + 8192])
        n_bad += int((~fin).sum())
        row_ok[start:start + 8192] = fin.all(axis=1)
    rows_bad = int((~row_ok).sum())
    if n_bad:
        add("FAIL", "finite", f"{n_bad:,} NaN/infinite values in {rows_bad:,} rows")
    else:
        add("PASS", "finite", "no NaN or infinite values")

    # 5. float16 rounding ----------------------------------------------------------------
    sd = np.empty(EMBED_DIM)
    noise = np.full(EMBED_DIM, np.nan)
    with warnings.catch_warnings():  # all-NaN columns warn; check 4 already reports them
        warnings.simplefilter("ignore", RuntimeWarning)
        # 32 columns at a time: the float64 copies and nan-statistics temporaries of a
        # block stay near 100 MB for ~84k tracts (256-column blocks peaked at ~1.4 GB)
        for c in range(0, EMBED_DIM, COL_BLOCK):
            block = emb[:, c:c + COL_BLOCK]
            x = block.astype(np.float64)
            x[~np.isfinite(x)] = np.nan
            sd[c:c + COL_BLOCK] = np.nanstd(x, axis=0)
            if emb.dtype == np.float16:
                # rounding to nearest leaves error within half the gap to the next float16;
                # uniform on that interval, its variance is gap^2 / 12
                spacing = np.spacing(np.abs(block)).astype(np.float64)
                spacing[~np.isfinite(x)] = np.nan
                noise[c:c + COL_BLOCK] = np.sqrt(np.nanmean(spacing ** 2, axis=0) / 12.0)
    const = int((sd == 0).sum())
    exact = (manifest or {}).get("float16_rounding_exact")
    if emb.dtype == np.float16 and exact and exact.get("max_r") is not None:
        worst, mean_sq = float(exact["max_r"]), float(exact["mean_r2"])
        n_warn = int(exact["n_dims_r_above_0.1"])
        level = ("FAIL" if worst > ROUNDING_FAIL or mean_sq > ROUNDING_FAIL_MEAN
                 else "WARN" if worst > ROUNDING_WARN else "PASS")
        add(level, "float16",
            f"exact, measured at build: rounding noise is {mean_sq:.1e} of the standardized "
            f"input's variance (fail above {ROUNDING_FAIL_MEAN:.0e}); worst dimension "
            f"r = {worst:.3f} (warn above {ROUNDING_WARN}, fail above {ROUNDING_FAIL}); "
            f"{n_warn} dimensions above {ROUNDING_WARN}"
            + ("; if it fails, rebuild with --dtype float32" if level != "PASS" else ""))
    elif emb.dtype == np.float16:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(sd > 0, noise / sd, np.nan)
        if np.isfinite(ratio).any():
            worst = float(np.nanmax(ratio))
            mean_sq = float(np.nanmean(ratio ** 2))
            n_warn = int((ratio > ROUNDING_WARN).sum())
            level = ("FAIL" if worst > ROUNDING_FAIL or mean_sq > ROUNDING_FAIL_MEAN
                     else "WARN" if worst > ROUNDING_WARN else "PASS")
            add(level, "float16",
                f"estimated: rounding noise is {mean_sq:.1e} of the standardized input's "
                f"variance (fail "
                f"above {ROUNDING_FAIL_MEAN:.0e}); worst dimension r = {worst:.3f} (warn above "
                f"{ROUNDING_WARN}, fail above {ROUNDING_FAIL}); {n_warn} dimensions above "
                f"{ROUNDING_WARN}" + ("; if it fails, rebuild with --dtype float32"
                                      if level != "PASS" else ""))
        else:
            add("SKIP", "float16", "no dimension with finite, nonzero spread to assess")
    else:
        add("SKIP", "float16", "cache is float32; no float16 rounding")
    if const:
        if emb.dtype != np.float16:
            why = ""
        elif exact and exact.get("n_constant_dims_float32") is not None:
            why = (f"; {exact['n_constant_dims_float32']} were constant before rounding too "
                   "(any flattened by rounding show up as r of about 1 above)")
        else:
            why = ("; in a float16 cache they may have been flattened by rounding, which "
                   "build_mind_cache.py --spot-check settles")
        add("WARN", "float16", f"{const} constant dimensions (SD = 0): standardization must "
                               "skip them instead of dividing by zero" + why)

    # 6. duplicate rows ------------------------------------------------------------------
    seen, dup_rows = {}, []
    for i in range(len(emb)):
        key = hashlib.blake2b(emb[i].tobytes(), digest_size=16).digest()
        if key in seen:
            dup_rows.append((seen[key], i))
        else:
            seen[key] = i
    if dup_rows:
        same_pt = sum(
            1 for a, b in dup_rows
            if in_both[a] and in_both[b]
            and np.allclose(pts_idx.loc[geoid[a], ["lat", "lon"]].to_numpy(float),
                            pts_idx.loc[geoid[b], ["lat", "lon"]].to_numpy(float)))
        add("WARN", "duplicates", f"{len(dup_rows):,} rows repeat an earlier row exactly; "
                                  f"{same_pt:,} of them share that tract's coordinates")
    else:
        add("PASS", "duplicates", "no two tracts have identical embeddings")

    # 7. geography -------------------------------------------------------------------------
    usable = np.array(in_both) & row_ok
    idx_all = np.flatnonzero(usable)
    if len(idx_all) < 10:
        add("SKIP", "geography", "too few tracts with coordinates to test")
    else:
        from scipy.spatial import cKDTree
        ll = pts_idx.loc[geoid[idx_all], ["lat", "lon"]].to_numpy(dtype=float)
        xyz = _unit_xyz(ll[:, 0], ll[:, 1])
        tree = cKDTree(xyz)
        rng = np.random.default_rng(seed)
        take = rng.choice(len(idx_all), size=min(GEO_SAMPLE, len(idx_all)), replace=False)
        _, nn = tree.query(xyz[take], k=2)
        nn = np.where(nn[:, 0] == take, nn[:, 1], nn[:, 0])  # nearest tract other than itself
        rand = rng.integers(0, len(idx_all) - 1, size=len(take))
        rand = rand + (rand >= take)                         # any tract but itself
        e = lambda j: emb[idx_all[j]].astype(np.float32)
        d_nn = np.linalg.norm(e(take) - e(nn), axis=1)
        d_rand = np.linalg.norm(e(take) - e(rand), axis=1)
        geo_km = 6371.0 * np.linalg.norm(xyz[take] - xyz[nn], axis=1)
        r = float(np.median(d_nn) / np.median(d_rand)) if np.median(d_rand) > 0 else float("inf")
        add("FAIL" if not r < GEO_FAIL else "PASS", "geography",  # NaN/inf ratio fails too
            f"median embedding distance to the nearest tract / to a random tract = {r:.3f} "
            f"(fail at >= {GEO_FAIL}; median nearest-tract distance {np.median(geo_km):.2f} km, "
            f"{len(take):,} sampled tracts)")

    # 8. provenance -----------------------------------------------------------------------
    if manifest is None:
        add("SKIP", "provenance", "no manifest (cache built before manifests were recorded)")
    else:
        if manifest.get("dry_run") or manifest.get("limit") is not None:
            add("WARN", "provenance", f"built as a dry run or partial build (dry_run="
                                      f"{manifest.get('dry_run')}, limit={manifest.get('limit')})")
        if manifest.get("points_sha256") and manifest["points_sha256"] != sha256_file(points):
            add("WARN", "provenance", "tract_points.csv has changed since the cache was built "
                                      "(check 3 shows whether any coordinates moved)")
        add("PASS", "provenance", f"built {manifest.get('built_utc')} from "
                                  f"{manifest.get('n_tracts')} points; weights "
                                  + ", ".join(f"{k} {v[:12]}" for k, v in
                                              (manifest.get('weights_sha256') or {}).items()))
    return out


def format_report(cache: Path, results) -> str:
    n_fail = sum(r[0] == "FAIL" for r in results)
    n_warn = sum(r[0] == "WARN" for r in results)
    lines = [f"MIND cache check: {cache}", ""]
    lines += [f"{lvl:<4}  {chk:<10}  {msg}" for lvl, chk, msg in results]
    lines += ["", f"Result: {'FAIL' if n_fail else 'PASS'} ({n_fail} failed, {n_warn} warnings)"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--points-csv", type=Path, default=DEFAULT_POINTS)
    p.add_argument("--filtered", type=Path, default=DEFAULT_FILTERED,
                   help="filtered tract file; skipped if it doesn't exist")
    p.add_argument("--seed", type=int, default=0, help="sample seed for the geography check")
    p.add_argument("--no-report-file", action="store_true",
                   help="print only; don't write mind_cache_check.txt next to the cache")
    args = p.parse_args()

    results = run_checks(args.cache, args.points_csv, args.filtered, args.seed)
    text = format_report(args.cache, results)
    print(text)
    # Write the report only when there was a file to check: a "cache not found" report
    # carries no file hash, so it would otherwise keep applying to a cache added later.
    if not args.no_report_file and args.cache.exists():
        (args.cache.parent / "mind_cache_check.txt").write_text(text + "\n")
    sys.exit(1 if any(r[0] == "FAIL" for r in results) else 0)


if __name__ == "__main__":
    main()
