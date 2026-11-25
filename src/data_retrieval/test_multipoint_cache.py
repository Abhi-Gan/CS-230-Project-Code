#!/usr/bin/env python3
"""
test_multipoint_cache.py -- offline tests for build_multipoint_cache.py.

No downloads and no MIND weights: synthetic block-group files (including a Connecticut
one on 2020 county codes, with a crosswalk) are placed where download_cached() finds
them, and MIND is replaced by a smooth stand-in session with its interface (input
"latlon", float32 N x 2 -> float32 N x 3072).

Checks the points and weights per tract (population weighting, unpopulated block groups
dropped, the single-point fallback), the pooled embedding against a direct weighted
mean across chunk boundaries, the Connecticut remap, and a full build: a drop-in cache
(same GEOIDs and recorded tract points) that passes check_mind_cache.py and loads.

Run from anywhere: python src/data_retrieval/test_multipoint_cache.py
Exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_mind_cache as B  # noqa: E402
import build_multipoint_cache as MP  # noqa: E402

RESULTS = []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail):
        print("    " + str(detail)[-2000:])


class FakeMind:
    """Smooth in location, like MIND: cos(xyz W + b)."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((3, B.EMBED_DIM)) * 20
        self.b = rng.uniform(0, 2 * np.pi, B.EMBED_DIM)
        self.calls = 0

    def run(self, names, feed):
        self.calls += 1
        x = np.radians(feed[B.INPUT_NAME].astype(np.float64))
        la, lo = x[:, 0], x[:, 1]
        xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        return [np.cos(xyz @ self.W + self.b).astype(np.float32)]

    def get_inputs(self):
        class I:  # noqa: E742
            name = B.INPUT_NAME
        return [I()]

    def get_providers(self):
        return ["FakeProvider"]


def synthetic(root: Path, n_per_state=40, seed=0):
    """Tract points in three states (06, 17, 09 = Connecticut on 2022 codes) and
    block-group files for them (Connecticut's on 2020 codes, with a crosswalk)."""
    rng = np.random.default_rng(seed)
    rows, bgs = [], {}
    centers = {"06": (37.0, -121.0), "17": (41.8, -87.7), "09": (41.6, -72.7)}
    for st, (clat, clon) in centers.items():
        out = []
        for t in range(n_per_state):
            tract = f"{t + 100:06d}"
            county22 = "110" if st == "09" else "001"          # CT planning-region code
            county20 = "003" if st == "09" else county22         # CT 2020 county code
            lat, lon = clat + rng.uniform(-0.5, 0.5), clon + rng.uniform(-0.5, 0.5)
            rows.append({"GEOID": st + county22 + tract, "lat": lat, "lon": lon})
            if t == 0:
                continue                                       # no block groups: fallback
            for g in range(1, int(rng.integers(2 if t == 1 else 1, 5)) + 1):
                pop = 0 if (t == 1 and g == 1) else int(rng.integers(50, 3000))
                out.append({"STATEFP": st, "COUNTYFP": county20, "TRACTCE": tract,
                            "BLKGRPCE": str(g), "POPULATION": pop,
                            "LATITUDE": f"{lat + rng.normal(0, 0.01):.6f}",
                            "LONGITUDE": f"{lon + rng.normal(0, 0.01):.6f}"})
        bgs[st] = pd.DataFrame(out)
    ref = root / "raw" / "ref"
    ref.mkdir(parents=True)
    for st, d in bgs.items():
        d.to_csv(ref / f"CenPop2020_Mean_BG{st}.txt", index=False)
    ct = bgs["09"][["STATEFP", "COUNTYFP", "TRACTCE"]].drop_duplicates()
    pd.DataFrame({"TRACT_FIPS_2020": ct["STATEFP"] + ct["COUNTYFP"] + ct["TRACTCE"],
                  "TRACT_FIPS_2022": ct["STATEFP"] + "110" + ct["TRACTCE"]}).to_csv(
        ref / "ct_2022tractcrosswalk.csv", index=False)
    pts = pd.DataFrame(rows)
    return pts, bgs


def tests(tmp: Path):
    pts, bgs = synthetic(tmp)
    remap = []
    bg = MP.load_block_groups({"06", "17", "09"}, tmp / "raw", report=remap)
    ct_geoids = set(bg.loc[bg["GEOID"].str[:2] == "09", "GEOID"].str[2:5])
    ok("M1 block groups are read per state; Connecticut's 2020 tract codes are remapped to "
       "2022 codes", len(bg) == sum(len(d) for d in bgs.values()) and ct_geoids == {"110"}
       and any("remapped" in r for r in remap), (ct_geoids, remap))

    lat, lon, w, starts, n, fb = MP.tract_points_multi(pts, bg)
    sums = np.add.reduceat(w, starts)
    g1 = pts["GEOID"].iloc[1]                                  # tract with a 0-pop group
    v1 = bg[(bg["GEOID"] == g1) & (bg["pop"] > 0)]
    i1 = 1
    ok("M2 each tract's weights are its block groups' 2020 populations, normalized; "
       "unpopulated block groups are dropped; order follows the tract file",
       np.allclose(sums, 1) and n[i1] == len(v1)
       and np.allclose(w[starts[i1]:starts[i1] + n[i1]], v1["pop"] / v1["pop"].sum())
       and len(n) == len(pts))
    fbi = np.flatnonzero(fb)
    ok("M3 a tract without block groups keeps its own point (weight 1)",
       len(fbi) == 3 and all(n[i] == 1 and lat[starts[i]] == pts["lat"].iloc[i]
                             and w[starts[i]] == 1 for i in fbi), fbi)

    sess = FakeMind()
    pooled = MP.embed_pooled(sess, lat, lon, w, starts, n, dtype=np.float32, chunk_tracts=7,
                             batch_size=5)
    E = sess.run(None, {B.INPUT_NAME: np.stack([lat, lon], 1).astype(np.float32)})[0]
    want = np.stack([(E[s:s + k] * w[s:s + k, None]).sum(0) for s, k in zip(starts, n)])
    ok("M4 the pooled embedding is the weighted mean of MIND over each tract's points "
       "(across chunk and batch boundaries)", np.allclose(pooled, want, atol=1e-5),
       np.abs(pooled - want).max())

    # M5: a full build into its own out-dir, with the stand-in session
    acs = tmp / "ACS"
    acs.mkdir()
    pts.to_csv(acs / "tract_points.csv", index=False)
    pts[["GEOID"]].to_parquet(acs / "acs_tracts_filtered.parquet", index=False)
    out = tmp / "bg_cache"
    real_load = B.load_session
    B.load_session = lambda d, r: (FakeMind(), False)
    try:
        wdir = tmp / "weights"; wdir.mkdir()
        for f in B.WEIGHT_FILES:
            (wdir / f).write_bytes(b"stand-in")
        MP.main(["--points-csv", str(acs / "tract_points.csv"), "--filtered",
                 str(acs / "acs_tracts_filtered.parquet"), "--raw-dir", str(tmp / "raw"),
                 "--weights-dir", str(wdir), "--out-dir", str(out), "--chunk-tracts", "16"])
        z = np.load(out / "mind_cache.npz")
        check = (out / "mind_cache_check.txt").read_text()
        good = (list(z["geoid"]) == list(pts["GEOID"]) and np.allclose(z["lat"], pts["lat"])
                and z["embedding"].shape == (len(pts), B.EMBED_DIM)
                and z["embedding"].dtype == np.float16
                and list(z["n_points"]) == list(n) and "FAIL" not in check
                and (out / "mind_cache_report.txt").exists())
        ok("M5 a full build writes a drop-in cache (same GEOIDs and tract points as "
           "tract_points.csv, N x 3072 float16, n_points) that passes check_mind_cache.py",
           good, check)
        try:
            MP.main(["--points-csv", str(acs / "tract_points.csv"), "--out-dir",
                     str(MP.SINGLE_POINT_OUT), "--raw-dir", str(tmp / "raw")])
            refused = False
        except SystemExit as e:
            refused = "single-point" in str(e)
        ok("M6 it refuses to write into the single-point cache's folder", refused)
    finally:
        B.load_session = real_load


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mp_test_"))
    try:
        tests(tmp)
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
