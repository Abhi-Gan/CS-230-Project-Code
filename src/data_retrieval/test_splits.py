#!/usr/bin/env python3
"""
test_splits.py -- offline tests for build_splits.py's per-fold roles (D14's fold buffer and
the MLP's early-stopping sets) and check_splits.py, on a synthetic map: 12 states of 12
PUMAs, each PUMA a 6 x 6 block of tracts (about the size of a real PUMA), plus a few
excluded tracts that still count as neighbors.

Checks that: the test buffer and the fold buffer leave no held-out or validation tract with
a training neighbor among its k nearest (of all tracts); the fold buffer is exactly the
other folds' tracts among the k nearest of a fold's tracts; the early-stopping sets are
whole PUMAs with their own buffer; roles agree with cv_fold; the held-out PUMAs don't
depend on k, and the roles change nothing else in the split; builds repeat exactly; and
check_splits.py reports all of it.

Run from anywhere (seconds): python src/data_retrieval/test_splits.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
RESULTS = []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail) != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2000:])


def synthetic(tmp: Path):
    rng = np.random.default_rng(0)
    rows = []
    for st in range(12):
        fips = f"{st + 1:02d}"
        for p in range(12):
            px, py = p % 4, p // 4
            for t in range(36):
                x = st * 24 + px * 6 + t % 6 + rng.uniform(-.3, .3)
                y = py * 6 + t // 6 + rng.uniform(-.3, .3)
                rows.append(dict(GEOID=f"{fips}{p:03d}{t:06d}", state_fips=fips,
                                 region=str(st // 3 + 1), puma_id=f"{fips}{p:05d}",
                                 lat=30 + y * 0.02, lon=-120 + x * 0.02))
    allt = pd.DataFrame(rows)
    allt.to_parquet(tmp / "all.parquet", index=False)
    allt.drop(allt.sample(40, random_state=1).index).to_parquet(tmp / "filtered.parquet", index=False)
    return allt


def build(tmp, out, *extra):
    r = subprocess.run([sys.executable, str(HERE / "build_splits.py"), "--filtered-parquet",
                        tmp / "filtered.parquet", "--all-parquet", tmp / "all.parquet",
                        "--out-dir", out, *map(str, extra)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    tmp = Path(tempfile.mkdtemp(prefix="splits_test_"))
    try:
        allt = synthetic(tmp)
        rc, log = build(tmp, tmp / "s8")
        ok("B1 build_splits.py runs with the default k (8) and reports per-fold roles",
           rc == 0 and "buffer_k=8" in log and "Per-fold roles" in log, log)
        sp = pd.read_parquet(tmp / "s8" / "splits.parquet")
        K, k = 5, 8
        fcols = [f"fold{f}" for f in range(K)]
        tr = (sp["split"] == "train").to_numpy()
        R = sp[fcols].to_numpy(dtype=object)
        ok("B2 roles: val exactly in a tract's own fold; out exactly outside the training pool; "
           "only the five role names",
           all(((R[:, f] == "val") == (tr & (sp["cv_fold"].to_numpy() == f))).all() for f in range(K))
           and ((R == "out").all(axis=1) == ~tr).all()
           and set(R.ravel()) <= {"val", "gap", "stop", "stop_gap", "fit", "out"})

        xyz = lambda d: np.column_stack([np.cos(np.radians(d.lat)) * np.cos(np.radians(d.lon)),  # noqa: E731
                                         np.cos(np.radians(d.lat)) * np.sin(np.radians(d.lon)),
                                         np.sin(np.radians(d.lat))])
        _, nn = cKDTree(xyz(allt)).query(xyz(allt), k=k + 1)
        nn = nn[:, 1:]
        s = sp.set_index("GEOID")
        g = allt["GEOID"]
        roles = {c: g.map(s[c]).fillna("out").to_numpy() for c in fcols}
        split = g.map(s["split"]).fillna("excluded").to_numpy()
        fold = g.map(s["cv_fold"]).fillna(-1).astype(int).to_numpy()
        ho = split == "held_out_puma"
        test_ok = not (split[nn[ho]] == "train").any()
        leak, stop_leak, exact, whole, share, ref = [], [], True, True, [], []
        for f, c in enumerate(fcols):
            r = roles[c]
            val = r == "val"
            ridge_fit = np.isin(r, ["fit", "stop", "stop_gap"])
            leak.append(int(ridge_fit[nn[val]].any(axis=1).sum()))
            ref.append(float((ridge_fit | (r == "gap"))[nn[val]].any(axis=1).mean()))
            near_val = np.zeros(len(r), bool); near_val[nn[val].ravel()] = True
            exact &= bool(((r == "gap") == (near_val & (split == "train") & (fold != f))).all())
            stop = r == "stop"
            stop_leak.append(int((r[nn[stop]] == "fit").any(axis=1).sum()))
            near_stop = np.zeros(len(r), bool); near_stop[nn[stop].ravel()] = True
            exact &= bool(((r == "stop_gap") == (near_stop & np.isin(r, ["stop_gap", "fit"]))).all())
            t = sp[tr]
            elig = t[t[c].isin(["stop", "stop_gap", "fit"])]
            whole &= bool(elig.groupby("puma_id")[c].apply(lambda x: (x == "stop").mean()).isin([0, 1]).all())
            share.append(float((t[c] == "stop").sum() / len(elig)))
        ok("B3 the test buffer: no held-out tract has a training tract among its 8 nearest", test_ok)
        ok(f"B4 the fold buffer: no validation tract has a tract ridge fits on among its 8 nearest "
           f"(without the buffer: {min(ref):.0%}-{max(ref):.0%} would), and the gap is exactly "
           "the other folds' tracts among the 8 nearest of the fold's tracts (and stop_gap exactly the "
           "eligible tracts among the 8 nearest of the early-stopping tracts)",
           leak == [0] * K and min(ref) > 0.2 and exact, (leak, ref))
        ok("B5 the early-stopping sets: whole PUMAs of the eligible tracts, about the asked share "
           "(0.08), and no early-stopping tract has a tract the MLP fits on among its 8 nearest",
           whole and stop_leak == [0] * K and all(0.08 <= x < 0.2 for x in share), (stop_leak, share))

        rc4, _ = build(tmp, tmp / "s4", "--buffer-k", "4")
        rc8b, _ = build(tmp, tmp / "s8b")
        rcf, _ = build(tmp, tmp / "s8f", "--inner-frac", "0.15")
        s4 = pd.read_parquet(tmp / "s4" / "splits.parquet")
        s8b = pd.read_parquet(tmp / "s8b" / "splits.parquet")
        s8f = pd.read_parquet(tmp / "s8f" / "splits.parquet")
        base_cols = ["GEOID", "state_fips", "region", "puma_id", "split", "cv_fold"]
        ok("B6 the held-out PUMAs don't depend on k; the same seed rebuilds the file exactly; a "
           "different early-stopping share changes only the per-fold roles",
           rc4 == rc8b == rcf == 0
           and set(s4.loc[s4["split"] == "held_out_puma", "GEOID"]) == set(sp.loc[sp["split"] == "held_out_puma", "GEOID"])
           and s8b.equals(sp) and s8f[base_cols].equals(sp[base_cols]) and not s8f.equals(sp))

        r = subprocess.run([sys.executable, str(HERE / "check_splits.py"), "--split",
                            tmp / "s8" / "splits.parquet", "--all-parquet", tmp / "all.parquet"],
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        ok("B7 check_splits.py reads k from the split report and confirms the buffers: 0 held-out "
           "and 0% validation leaks, 0 early-stopping leaks, whole PUMAs, roles agree",
           r.returncode == 0 and "buffer k = 8 (from split_report.txt)" in out
           and "among their 8 nearest: 0 of" in out and "per fold: 0%, 0%, 0%, 0%, 0%" in out
           and "0, 0, 0, 0, 0  [want 0]; stop sets are whole PUMAs: yes; roles agree with cv_fold: yes" in out,
           out)
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
