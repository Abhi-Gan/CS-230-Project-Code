#!/usr/bin/env python3
"""
test_modeling.py -- offline tests for data.py, ridge_cp.py and run_ridge_baseline.py.

The central tests compare every per-fold R^2, SSE and SST from ridge_cp.cross_validate
(computed from per-fold sums) against a direct solve on the actual rows, for every fold,
configuration, alpha and target, including the in-sample training-side scores
(include_train, on by default); pooled alpha selection and the jackknife are checked
against hand computation. The synthetic data has the awkward cases built in:
float16 inputs with large means and small spreads, a constant input dimension,
several missingness patterns, a target nearly absent from one fold, and a target
constant in one validation fold. The loader tests build a small repo layout with
synthetic tract, variable, cache and split files.

Run from anywhere (needs numpy, pandas, pyarrow, scipy; about a minute):
    python src/modeling/test_modeling.py
Prints PASS/FAIL per test and exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import ridge_cp as R  # noqa: E402

RESULTS, NAMES = [], []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond)); NAMES.append(name.split()[0])
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and detail != "":
        print("    " + str(detail).replace("\n", "\n    ")[-3000:])


# ---------------------------------------------------------------------------------------
# direct reference, written independently of ridge_cp's internals
# ---------------------------------------------------------------------------------------
EDGES_256 = (0, 64, 128, 256)


def scale_vector(w, gamma, edges):
    s = np.empty(w)
    for j in range(len(edges) - 1):
        a, b = edges[j], min(edges[j + 1], w)
        if a < w:
            s[a:b] = gamma ** (-j / 2)
    return s


def ridge_fit_path(Zt, yt, alphas):
    """Shared by direct_r2 and direct_train: ridge coefficients at every alpha, fit on
    (Zt, yt) with an unpenalized intercept (centered out). Returns zb, yb (the centering
    constants predictions are built around), Zc, yc (Zt, yt centered -- direct_train
    scores against these directly) and ws, the len(alphas) x w coefficient array."""
    zb, yb = Zt.mean(axis=0), yt.mean()
    Zc, yc = Zt - zb, yt - yb
    ZtZ, Zty = Zc.T @ Zc, Zc.T @ yc
    w = Zt.shape[1]
    ws = np.stack([np.linalg.solve(ZtZ + a * np.eye(w), Zty) for a in alphas])
    return zb, yb, Zc, yc, ws


def direct_r2(X, Y, rows, folds, configs, alphas, edges, exclude=None):
    """For each fold, configuration, alpha and target: standardize with the mean and
    population SD of all the fold's training rows (constant dimension: SD 1), scale the
    chunks, fit ridge with an intercept on the training rows where the target is
    observed, predict the validation rows where it is observed, R^2 around their mean."""
    K = int(folds.max()) + 1
    out = np.full((K, len(configs), len(alphas), Y.shape[1]), np.nan)
    sse_out = np.full_like(out, np.nan)
    sst_out = np.full((K, Y.shape[1]), np.nan)
    for f in range(K):
        keep = (folds != f) if exclude is None else ((folds != f) & ~exclude[f])
        tr, va = rows[keep], rows[folds == f]
        Xt = X[tr].astype(np.float64)
        mu, sd = Xt.mean(axis=0), Xt.std(axis=0)
        sd[sd == 0] = 1.0
        for c, (w, g) in enumerate(configs):
            s = scale_vector(w, g, edges)
            Ztr = (X[tr, :w].astype(np.float64) - mu[:w]) / sd[:w] * s
            Zva = (X[va, :w].astype(np.float64) - mu[:w]) / sd[:w] * s
            for v in range(Y.shape[1]):
                ot, ov = ~np.isnan(Y[tr, v]), ~np.isnan(Y[va, v])
                if ot.sum() < 2 or ov.sum() < 2:
                    continue
                yv = Y[va, v][ov]
                sst = ((yv - yv.mean()) ** 2).sum()
                constant = sst <= 1e-12 * (yv ** 2).sum()
                sst_out[f, v] = 0.0 if constant else sst
                zb, yb, _, _, ws = ridge_fit_path(Ztr[ot], Y[tr, v][ot], alphas)
                for k in range(len(alphas)):
                    pred = yb + (Zva[ov] - zb) @ ws[k]
                    sse = ((pred - yv) ** 2).sum()
                    sse_out[f, c, k, v] = sse
                    if not constant:
                        out[f, c, k, v] = 1 - sse / sst
    return out, sse_out, sst_out


def direct_train(X, Y, rows, folds, configs, alphas, edges, exclude=None):
    """The in-sample analog of direct_r2: each fold's ridge fit (same standardization,
    same training rows) scored on those same training rows instead of the validation
    rows -- what cross_validate's include_train should match."""
    K = int(folds.max()) + 1
    sse_out = np.full((K, len(configs), len(alphas), Y.shape[1]), np.nan)
    sst_out = np.full((K, Y.shape[1]), np.nan)
    for f in range(K):
        keep = (folds != f) if exclude is None else ((folds != f) & ~exclude[f])
        tr = rows[keep]
        Xt = X[tr].astype(np.float64)
        mu, sd = Xt.mean(axis=0), Xt.std(axis=0)
        sd[sd == 0] = 1.0
        for c, (w, g) in enumerate(configs):
            s = scale_vector(w, g, edges)
            Ztr = (X[tr, :w].astype(np.float64) - mu[:w]) / sd[:w] * s
            for v in range(Y.shape[1]):
                ot = ~np.isnan(Y[tr, v])
                if ot.sum() < 2:
                    continue
                yt = Y[tr, v][ot]
                _, yb, Zc, yc, ws = ridge_fit_path(Ztr[ot], yt, alphas)
                sst = (yc ** 2).sum()
                constant = sst <= 1e-12 * (yt ** 2).sum()
                sst_out[f, v] = 0.0 if constant else sst
                for k in range(len(alphas)):
                    pred = yb + Zc @ ws[k]
                    sse_out[f, c, k, v] = ((pred - yt) ** 2).sum()
    return sse_out, sst_out


def synthetic(n=900, d=256, V=10, seed=0):
    """Float16 inputs with uneven means and spreads plus one constant dimension; targets
    linear in the inputs plus noise, with missingness patterns and edge cases."""
    rng = np.random.default_rng(seed)
    means = rng.uniform(-3, 10, d)
    spreads = rng.uniform(0.05, 5, d)
    Xf = means + spreads * rng.standard_normal((n, d))
    Xf[:, 70] = 2.5                                        # constant dimension
    X = Xf.astype(np.float16)
    Z = (X.astype(np.float64) - X.astype(np.float64).mean(0)) / np.where(
        X.astype(np.float64).std(0) > 0, X.astype(np.float64).std(0), 1)
    B = rng.standard_normal((d, V)) * (rng.uniform(size=(d, V)) < 0.1)
    Y = Z @ B + 0.5 * rng.standard_normal((n, V)) + rng.uniform(-2, 11, V)
    folds_all = np.arange(n) % 4
    rng.shuffle(folds_all)
    pool = np.sort(rng.choice(n, size=int(0.9 * n), replace=False))  # rest: test tracts
    folds = folds_all[pool]
    if V >= 10:  # the edge cases need targets 4-9
        miss_a = rng.uniform(size=n) < 0.05                # targets 4 and 5 share this
        Y[miss_a, 4] = np.nan; Y[miss_a, 5] = np.nan
        Y[rng.uniform(size=n) < 0.10, 6] = np.nan          # target 6: its own pattern
        f0 = pool[folds == 0]
        Y[f0[: len(f0) // 2], 7] = np.nan                  # target 7: half of fold 0 missing
        Y[f0[1:], 8] = np.nan                              # target 8: one row left in fold 0
        f2 = pool[folds == 2]
        Y[f2, 9] = 4.0                                     # target 9: constant in fold 2
    return X, Y, pool, folds


# ---------------------------------------------------------------------------------------
# ridge_cp
# ---------------------------------------------------------------------------------------
def ridge_tests():
    X, Y, pool, folds = synthetic()
    configs = [(64, 1.0), (128, 1.0), (256, 1.0), (256, 10.0), (256, 1000.0)]
    cv = R.cross_validate(X, Y, pool, folds, configs, log=lambda *_: None)
    R2, n_val = cv["r2"], cv["n_val"]
    ref, ref_sse, ref_sst = direct_r2(X, Y, pool, folds, configs, R.ALPHAS, EDGES_256)
    same_nan = np.array_equal(np.isnan(R2), np.isnan(ref))
    both = np.isfinite(R2) & np.isfinite(ref)
    diff = float(np.abs(R2[both] - ref[both]).max()) if both.any() else float("nan")
    ok("R1 every CV R^2 equals a direct solve on the actual rows (5 configs x 21 alphas x "
       f"10 targets x 4 folds; max difference {diff:.1e})",
       same_nan and diff < 1e-8,
       f"same NaN pattern: {same_nan}; max diff {diff}; worst at "
       f"{np.unravel_index(np.nanargmax(np.where(both, np.abs(R2 - ref), np.nan)), R2.shape)}")
    both_s = np.isfinite(cv["sse"]) & np.isfinite(ref_sse)
    rel = float((np.abs(cv["sse"][both_s] - ref_sse[both_s]) / np.maximum(ref_sse[both_s], 1e-12)).max())
    sst_ok = np.array_equal(np.isnan(cv["sst"]), np.isnan(ref_sst)) and \
        np.allclose(cv["sst"][np.isfinite(ref_sst)], ref_sst[np.isfinite(ref_sst)], rtol=1e-9, atol=1e-9)
    ok(f"R1b per-fold SSE and SST equal the direct solve (SSE relative difference {rel:.1e}); "
       "a constant validation fold has SST 0 but keeps its SSE",
       np.array_equal(np.isnan(cv["sse"]), np.isnan(ref_sse)) and rel < 1e-7 and sst_ok
       and cv["sst"][2, 9] == 0.0 and np.isfinite(cv["sse"][2, :, :, 9]).all())
    # R1c: the fold buffer (D14): per-fold exclusions of other folds' rows, still exact
    rng_ex = np.random.default_rng(7)
    exclude = [(folds != f) & (rng_ex.uniform(size=len(pool)) < 0.15) for f in range(4)]
    cve = R.cross_validate(X, Y, pool, folds, configs, log=lambda *_: None, exclude=exclude)
    refe, _, _ = direct_r2(X, Y, pool, folds, configs, R.ALPHAS, EDGES_256, exclude=exclude)
    bothe = np.isfinite(cve["r2"]) & np.isfinite(refe)
    diffe = float(np.abs(cve["r2"][bothe] - refe[bothe]).max())
    moved = float(np.nanmax(np.abs(cve["r2"] - R2)))
    try:
        R.cross_validate(X, Y, pool, folds, configs[:1], log=lambda *_: None,
                         exclude=[folds == f for f in range(4)]); refused = False
    except ValueError:
        refused = True
    ok(f"R1c with per-fold exclusions (the fold buffer) every R^2 still equals a direct solve "
       f"without those rows (max difference {diffe:.1e}; the exclusions change R^2 by up to "
       f"{moved:.2f}); excluding a fold's own rows is refused",
       np.array_equal(np.isnan(cve["r2"]), np.isnan(refe)) and diffe < 1e-8 and moved > 1e-4
       and refused, diffe)
    # R1d: include_train (default True) -- each fold's fit scored in-sample, on its own
    # training rows, instead of held out; must match a direct solve too, with and
    # without the fold buffer exclusions
    cv_tr = R.cross_validate(X, Y, pool, folds, configs, log=lambda *_: None)
    assert "sse_train" in cv_tr, "include_train defaults to False"
    ref_sse_tr, ref_sst_tr = direct_train(X, Y, pool, folds, configs, R.ALPHAS, EDGES_256)
    both_tr = np.isfinite(cv_tr["sse_train"]) & np.isfinite(ref_sse_tr)
    rel_tr = float((np.abs(cv_tr["sse_train"][both_tr] - ref_sse_tr[both_tr])
                    / np.maximum(ref_sse_tr[both_tr], 1e-12)).max())
    sst_tr_ok = np.array_equal(np.isnan(cv_tr["sst_train"]), np.isnan(ref_sst_tr)) and \
        np.allclose(cv_tr["sst_train"][np.isfinite(ref_sst_tr)],
                    ref_sst_tr[np.isfinite(ref_sst_tr)], rtol=1e-9, atol=1e-9)
    cve_tr = R.cross_validate(X, Y, pool, folds, configs, log=lambda *_: None, exclude=exclude)
    ref_sse_tre, ref_sst_tre = direct_train(X, Y, pool, folds, configs, R.ALPHAS, EDGES_256,
                                            exclude=exclude)
    both_tre = np.isfinite(cve_tr["sse_train"]) & np.isfinite(ref_sse_tre)
    rel_tre = float((np.abs(cve_tr["sse_train"][both_tre] - ref_sse_tre[both_tre])
                     / np.maximum(ref_sse_tre[both_tre], 1e-12)).max())
    no_train = R.cross_validate(X, Y, pool, folds, configs, log=lambda *_: None,
                                include_train=False)
    ok(f"R1d include_train (on by default) matches a direct in-sample solve "
       f"(SSE relative difference {rel_tr:.1e}; with the fold buffer excluded, {rel_tre:.1e}); "
       "include_train=False omits it",
       np.array_equal(np.isnan(cv_tr["sse_train"]), np.isnan(ref_sse_tr)) and rel_tr < 1e-7
       and sst_tr_ok
       and np.array_equal(np.isnan(cve_tr["sse_train"]), np.isnan(ref_sse_tre)) and rel_tre < 1e-7
       and "sse_train" not in no_train and "sst_train" not in no_train
       and "n_train" not in no_train,
       (rel_tr, rel_tre))
    ok("R2 edge cases come out NaN where they must: one validation row (target 8, fold 0); "
       "constant validation target (target 9, fold 2)",
       np.isnan(R2[0, :, :, 8]).all() and np.isnan(R2[2, :, :, 9]).all()
       and np.isfinite(R2[1, :, :, 8]).all() and np.isfinite(R2[0, :, :, 9]).all())
    ok("R3 n_val counts the observed validation rows per fold and target",
       all(n_val[f, v] == int((~np.isnan(Y[pool[folds == f], v])).sum())
           for f in range(4) for v in range(10)))
    ok("R4 targets missing in the same rows share one pattern; others get their own",
       sorted(len(T) for T, _ in R.missingness_patterns(Y[pool])) == [1, 1, 1, 2, 5])  # 0-3 and 9; 4-5; 6; 7; 8

    ok("R5 chunk scaling: MIND's 7 chunks at full width get gamma^(-j/2)",
       np.allclose(R.chunk_scale(3072, 100.0)[[0, 63, 64, 127, 128, 2047, 2048, 3071]],
                   [1, 1, 0.1, 0.1, 0.01, 1e-5, 1e-6, 1e-6]))
    ok("R6 D6's 11 configurations; widths must be MIND widths",
       R.d6_configs(3072) == [(64, 1.0), (128, 1.0), (256, 1.0), (512, 1.0), (1024, 1.0),
                              (2048, 1.0), (3072, 1.0), (3072, 3.0), (3072, 10.0),
                              (3072, 100.0), (3072, 1000.0)]
       and len(R.ALPHAS) == 21 and np.isclose(R.ALPHAS[0], 1e-4) and np.isclose(R.ALPHAS[-1], 1e6))
    try:
        R.chunk_edges(100); bad = False
    except ValueError:
        bad = True
    ok("R7 a width that isn't one of MIND's nested widths is rejected", bad)

    # pooled selection on hand-made sums: 3 folds, 1 config, 2 alphas, 2 targets
    SST = np.array([[10.0, 100.0], [10.0, 100.0], [10.0, 0.001]])          # (K, V)
    SSE = np.zeros((3, 1, 2, 2))
    SSE[:, 0, :, 0] = [[5, 4], [6, 7], [5, 2]]                             # target 0
    SSE[:, 0, :, 1] = [[20, 25], [30, 40], [0.01, 0.5]]                    # target 1 (subway-like)
    sel = R.select(SSE, SST)
    # target 0: all folds a0 1-16/30, a1 1-13/30 -> a1. Held-out: f0 -> a1 (4), f1 -> a1 (7),
    # f2 -> tie -> first (a0, 5): 1 - 16/30. Target 1: a0 everywhere: 1 - 50.01/200.001.
    R2h = np.where(SST[:, None, None, :] > 0, 1 - SSE / SST[:, None, None, :], np.nan)
    old = R.mean_of_folds(R2h, sel["heldout_alpha_index"])
    ok("R8 pooled alpha selection: all-fold and held-out-fold values match hand computation",
       np.isclose(sel["r2_all_folds"][0, 0], 1 - 13 / 30) and sel["best_alpha_index"][0, 0] == 1
       and np.isclose(sel["r2_heldout_fold"][0, 0], 1 - 16 / 30)
       and list(sel["heldout_alpha_index"][:, 0, 0]) == [1, 1, 0]
       and np.isclose(sel["r2_heldout_fold"][0, 1], 1 - 50.01 / 200.001), sel)
    ok("R8c a near-zero-variance fold: the old mean of per-fold R^2 explodes (-2.5), pooled "
       "R^2 doesn't (0.75)", np.isclose(old[0, 1], np.mean([0.8, 0.7, -9.0]))
       and sel["r2_heldout_fold"][0, 1] > 0.74)
    thetas = []
    for g in range(3):
        keep = [f for f in range(3) if f != g]
        r = [1 - sum(sel["heldout_sse"][f, 0, v] for f in keep) / sum(SST[f, v] for f in keep)
             for v in range(2)]
        thetas.append(0.5 * r[0] + 0.5 * r[1])
    se_hand = np.sqrt(2 / 3 * np.sum((np.array(thetas) - np.mean(thetas)) ** 2))
    ok("R8d jackknife SE over folds matches hand computation",
       np.isclose(R.jackknife_se(sel["heldout_sse"][:, 0], sel["heldout_sst"][:, 0],
                                 np.array([0.5, 0.5])), se_hand))
    S2 = np.array([[10.0], [0.0], [10.0]])
    E2 = np.array([2.0, 3.0, 2.0]).reshape(3, 1, 1, 1)
    ok("R8e a fold where the target is constant still adds its errors (1 - 7/20)",
       np.isclose(R.select(E2, S2)["r2_heldout_fold"][0, 0], 1 - 7 / 20))
    ok("R9 weighted mean renormalizes over targets with a score",
       np.isclose(R.weighted_mean(np.array([0.5, np.nan, 0.1]), np.array([0.5, 0.3, 0.2])),
                  (0.25 + 0.02) / 0.7))

    # full width: all 7 chunks, one configuration, a few alphas
    Xb, Yb, poolb, foldsb = synthetic(n=500, d=3072, V=3, seed=5)
    poolb = poolb[:400]; foldsb = (np.arange(400) % 2)
    alphas = R.ALPHAS[[0, 10, 20]]
    R2b = R.cross_validate(Xb, Yb, poolb, foldsb, [(3072, 10.0)], alphas, log=lambda *_: None)["r2"]
    refb = direct_r2(Xb, Yb, poolb, foldsb, [(3072, 10.0)], alphas, R.MIND_EDGES)[0]
    bothb = np.isfinite(R2b) & np.isfinite(refb)
    diffb = float(np.abs(R2b[bothb] - refb[bothb]).max())
    ok(f"R10 full 3072-d input, gamma 10 over all 7 chunks, matches the direct solve "
       f"(max difference {diffb:.1e})",
       np.array_equal(np.isnan(R2b), np.isnan(refb)) and diffb < 1e-8, diffb)


# ---------------------------------------------------------------------------------------
# data.py
# ---------------------------------------------------------------------------------------
REGIONS = {"06": "West", "48": "South", "36": "Northeast", "17": "Midwest", "12": "South",
           "42": "Northeast", "39": "Midwest", "53": "West", "13": "South", "26": "Midwest",
           "04": "West", "25": "Northeast"}


def emb_of(geoids, d=256):
    """Deterministic embedding per GEOID, so alignment can be verified."""
    out = np.empty((len(geoids), d), dtype=np.float16)
    for i, g in enumerate(geoids):
        out[i] = np.random.default_rng(int(g) % (2 ** 32)).standard_normal(d).astype(np.float16)
    return out


class Repo:
    """A data/ layout with synthetic tract, variables, cache and report files."""

    def __init__(self, root: Path, n_per_state=None, d=256):
        self.root = root
        self.acs = root / "data" / "processed" / "ACS"; self.acs.mkdir(parents=True)
        self.mind = root / "data" / "processed" / "mind_embeddings"; self.mind.mkdir(parents=True)
        rng = np.random.default_rng(3)
        sizes = n_per_state or {"06": 90, "48": 70, "36": 50, "17": 45, "12": 40, "42": 35,
                                "39": 30, "53": 28, "13": 26, "26": 24, "04": 22, "25": 20}
        rows = []
        for st, k in sizes.items():
            for i in range(k):
                rows.append({"GEOID": f"{st}001{i:06d}", "state_fips": st,
                             "region": REGIONS[st], "division": "x",
                             "puma_id": f"{st}{i // 10:05d}", "lat": 35 + rng.uniform(),
                             "lon": -100 + rng.uniform()})
        tr = pd.DataFrame(rows)
        n = len(tr)
        tr["T1_002"] = rng.uniform(0.1, 0.5, n)            # composition table T1: 2 leaves
        tr["T1_003"] = 1 - tr["T1_002"]
        tr["T2_002"] = rng.uniform(0, 1, n)                # table T2: 1 leaf (rate)
        tr.loc[5:9, "T2_002"] = np.nan                     # missing in a few tracts
        tr["M_001"] = rng.uniform(20000, 90000, n)         # a median
        tr.loc[3, "M_001"] = 0.0                           # nonpositive -> NaN after log
        tr["pop_density"] = rng.uniform(10, 5000, n)
        self.tracts = tr
        tr.to_parquet(self.acs / "acs_tracts_filtered.parquet", index=False)
        pd.DataFrame([
            dict(variable_id="T1_001", table="T1", family="demographics", kind="count",
                 transform="none", is_target=False),
            dict(variable_id="T1_002", table="T1", family="demographics", kind="rate",
                 transform="rate", is_target=True),
            dict(variable_id="T1_003", table="T1", family="demographics", kind="rate",
                 transform="rate", is_target=True),
            dict(variable_id="T2_002", table="T2", family="housing", kind="rate",
                 transform="rate", is_target=True),
            dict(variable_id="M_001", table="M", family="economic", kind="median",
                 transform="log", is_target=True),
            dict(variable_id="pop_density", table="derived", family="housing", kind="derived",
                 transform="log", is_target=True),
        ]).to_csv(self.acs / "variables.csv", index=False)
        (self.acs / "BUILD_INFO.txt").write_text(
            "Built: x\nSettings ID: abc123 (acs_slice.py def)\nStates: all 49\n")
        order = np.random.default_rng(1).permutation(n)    # cache rows in a different order
        g = tr["GEOID"].to_numpy(dtype=str)[order]
        np.savez(self.mind / "mind_cache.npz", geoid=g, embedding=emb_of(g, d),
                 lat=tr["lat"].to_numpy()[order], lon=tr["lon"].to_numpy()[order])
        (self.mind / "mind_cache_check.txt").write_text("Result: PASS (0 failed, 0 warnings)\n")

    def paths(self):
        return dict(tracts_path=self.acs / "acs_tracts_filtered.parquet",
                    variables_path=self.acs / "variables.csv",
                    cache_path=self.mind / "mind_cache.npz")


def raises(fn, text):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn()
    except D.LoadError as e:
        return text in str(e)
    return False


def write_split(rp: "Repo", path: Path, n_folds=5, n_held_out=3, n_buffer=2,
                roles=True) -> Path:
    """A valid split file over rp's tracts (issue #34's format): a few held_out_puma, a
    few buffer, the rest train in n_folds folds; with roles, per-fold roles (D14) as
    build_splits.py writes them: per fold a few gap tracts, an early-stopping set with a
    couple of stop_gap tracts, the rest fit."""
    sp = rp.tracts[["GEOID"]].copy()
    sp["split"] = "train"
    sp.loc[sp.index[:n_held_out], "split"] = "held_out_puma"
    sp.loc[sp.index[n_held_out:n_held_out + n_buffer], "split"] = "buffer"
    sp["cv_fold"] = -1
    train_idx = sp.index[sp["split"] == "train"]
    sp.loc[train_idx, "cv_fold"] = np.arange(len(train_idx)) % n_folds
    if roles:
        tr = (sp["split"] == "train").to_numpy()
        for f in range(n_folds):
            r = np.where(tr, "fit", "out").astype(object)
            r[tr & (sp["cv_fold"] == f).to_numpy()] = "val"
            others = np.flatnonzero(tr & (sp["cv_fold"] != f).to_numpy())
            n_stop = max(4, len(others) // 12)
            r[others[:3]] = "gap"
            r[others[3:3 + n_stop]] = "stop"
            r[others[3 + n_stop:5 + n_stop]] = "stop_gap"
            sp[f"fold{f}"] = r
    sp.to_parquet(path, index=False)
    return path


def write_analysis(rp: "Repo", split_path: Path, pruned=("T2_002",), main_design="pruned",
                   out=None) -> Path:
    """A stand-in for analyze_targets.py's output for this split: targets.csv (prune,
    weight_reliability, in_evaluation_set) and target_analysis_info.json."""
    import hashlib
    out = out or rp.root / "data" / "processed" / "target_analysis"
    out.mkdir(parents=True, exist_ok=True)
    v = pd.read_csv(rp.acs / "variables.csv")
    ids = list(v.loc[v["is_target"].astype(str).str.lower() == "true", "variable_id"])
    pr = [i in set(pruned) for i in ids]
    pd.DataFrame({"variable_id": ids, "prune": pr,
                  "weight_reliability": [0.2 if x else 0.9 for x in pr],
                  "in_evaluation_set": [(not x) or main_design == "all" for x in pr]}
                 ).to_csv(out / "targets.csv", index=False)
    (out / "target_analysis_info.json").write_text(json.dumps(
        {"dry_run": False, "main_design": main_design,
         "sha256": {"split_file": hashlib.sha256(Path(split_path).read_bytes()).hexdigest()}}))
    return out


def data_tests(tmp: Path):
    rp = Repo(tmp / "repo")
    P = rp.paths()
    split_path = write_split(rp, tmp / "split.parquet")

    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        ds = D.load_dataset(split_path, **P)
    ok("L1 loads, and each tract's embedding is its own (cache rows joined by GEOID, not "
       "position)", np.array_equal(ds.X, emb_of(ds.tracts["GEOID"].to_numpy(dtype=str)))
       and len(ds.tracts) == len(rp.tracts) and not wlist, [str(w.message) for w in wlist])

    t = ds.targets.set_index("variable_id")
    j = {v: i for i, v in enumerate(ds.targets["variable_id"])}
    ok("L2 transforms: rates as is, medians and density logged, nonpositive -> NaN",
       np.allclose(ds.Y[:, j["T1_002"]], rp.tracts["T1_002"])
       and np.isnan(ds.Y[3, j["M_001"]]) and np.isclose(ds.Y[4, j["M_001"]], np.log(rp.tracts.loc[4, "M_001"]))
       and np.allclose(ds.Y[:, j["pop_density"]], np.log(rp.tracts["pop_density"]))
       and np.isnan(ds.Y[5:10, j["T2_002"]]).all())
    tab = D.load_dataset(split_path, **P, weights="table", hash_inputs=False)
    tt = tab.targets.set_index("variable_id")
    ok("L3 table weights (sensitivity check only): each table one unit, normalized (T1's two "
       "leaves share one)",
       np.isclose(tt["weight"].sum(), 1) and np.isclose(tt.loc["T1_002", "weight"], 0.125)
       and np.isclose(tt.loc["M_001", "weight"], 0.25) and np.isclose(tt.loc["pop_density", "weight"], 0.25)
       and "T1_001" not in tt.index)
    ok("L4 the default weights are D12's: uniform", np.allclose(t["weight"], 0.2))
    fam = D.load_dataset(split_path, **P, exclude_families=["housing"], hash_inputs=False)
    ok("L5 excluding a family drops its targets and renormalizes the weights",
       set(fam.targets["family"]) == {"demographics", "economic"} and fam.Y.shape[1] == 3
       and np.isclose(fam.targets["weight"].sum(), 1)
       and raises(lambda: D.load_dataset(split_path, **P, exclude_families=["nope"]),
                  "matches no target family"))

    ok("L6 train tracts all have a fold, held-out-PUMA/buffer tracts have none, and roles "
       "match the split file's split column",
       (ds.tracts.loc[ds.tracts["role"] == "train", "cv_fold"] >= 0).all()
       and (ds.tracts.loc[ds.tracts["role"] != "train", "cv_fold"] == -1).all()
       and set(ds.tracts.loc[ds.tracts["role"] == "heldout"].index) == set(range(3))
       and set(ds.tracts.loc[ds.tracts["role"] == "buffer"].index) == set(range(3, 5)))

    # split files: build_splits.py's format (issue #34): a 'split' column, values
    # train/held_out_puma/buffer
    base = pd.read_parquet(split_path)
    extra = pd.DataFrame({"GEOID": ["99999999999"], "split": ["train"], "cv_fold": [0]})
    pd.concat([base, extra]).to_parquet(tmp / "split_extra.parquet", index=False)
    dsf = D.load_dataset(tmp / "split_extra.parquet", **P)
    ok("L7 split file (build_splits.py's format): split values mapped to roles, folds joined "
       "by GEOID; tracts not in the tract file ignored",
       (dsf.tracts["role"].iloc[:3] == "heldout").all()
       and (dsf.tracts["role"].iloc[3:5] == "buffer").all()
       and len(dsf.tracts) == len(rp.tracts)
       and dsf.info["split"]["source"] == "file" and len(dsf.info["split"]["sha256"]) == 64)

    def bad_split(edit, name):
        s2 = base.copy()
        edit(s2)
        s2.to_parquet(tmp / f"{name}.parquet", index=False)
        return tmp / f"{name}.parquet"

    cases = [
        ("a filtered tract missing from the split",
         bad_split(lambda s: s.drop(s.index[10], inplace=True), "miss"), "have no role"),
        ("a train tract without a fold",
         bad_split(lambda s: s.loc.__setitem__((s.index[20], "cv_fold"), -1), "nofold"),
         "without a CV fold"),
        ("an unknown split value", bad_split(lambda s: s.loc.__setitem__((s.index[20], "split"), "val"), "role"),
         "aren't among"),
        ("the old 'role' column instead of 'split'",
         bad_split(lambda s: s.rename(columns={"split": "role"}, inplace=True), "oldfmt"),
         "lacks columns ['split']"),
    ]
    for label, path, text in cases:
        ok(f"L8 split file refused: {label}", raises(lambda: D.load_dataset(path, **P), text))

    # per-fold roles (D14): loaded, validated
    rows = ds.rows("train")
    Rr = ds.fold_roles(rows)
    fold_ok = all(((Rr[:, f] == "val") == (ds.tracts["cv_fold"].to_numpy()[rows] == f)).all()
                  for f in range(Rr.shape[1]))
    out_ok = (ds.tracts.loc[ds.tracts["role"] != "train", ds.fold_columns] == "out").all().all()
    ok("L9 per-fold roles load with the split: 'val' exactly in a tract's own fold, 'out' "
       "outside the training pool", ds.fold_columns == [f"fold{f}" for f in range(5)]
       and fold_ok and out_ok and ds.info["fold_roles"])
    rcases = [
        ("a tract 'val' outside its own fold",
         bad_split(lambda s: s.loc.__setitem__((s.index[20], "fold0" if s.loc[s.index[20], "cv_fold"] != 0
                                                else "fold1"), "val"), "valwrong"), "disagree with cv_fold"),
        ("a held-out tract with a role", bad_split(
            lambda s: s.loc.__setitem__((s.index[0], "fold0"), "fit"), "heldrole"), "outside the training pool"),
        ("an unknown role", bad_split(lambda s: s.loc.__setitem__((s.index[20], "fold3"), "buffer")
                                      if s.loc[s.index[20], "cv_fold"] != 3 else None, "badrole"),
         "unknown per-fold roles"),
        ("a fold with no early-stopping tracts", bad_split(
            lambda s: s.loc.__setitem__(s["fold2"] == "stop", "fold2") if False else
            s.__setitem__("fold2", s["fold2"].replace("stop", "fit")), "nostop"), "no early-stopping"),
    ]
    for label, path, text in rcases:
        ok(f"L9b split file refused: {label}", raises(lambda: D.load_dataset(path, **P), text))
    plain = write_split(rp, tmp / "split_noroles.parquet", roles=False)
    dsn = D.load_dataset(plain, **P, hash_inputs=False)
    try:
        dsn.fold_roles(dsn.rows("train")); refused_rows = False
    except D.LoadError as e:
        refused_rows = "rebuild it" in str(e)
    ok("L9c a split without roles still loads (the correlogram needs none), but asking it for "
       "per-fold rows is refused", refused_rows)

    # evaluation-only headline targets (D15): a headline subtotal that isn't a training target
    vv = pd.read_csv(P["variables_path"])
    vv["is_headline"] = vv["variable_id"].eq("T1_002")
    vv = pd.concat([vv, pd.DataFrame([dict(variable_id="T1_SUB", table="T1", family="demographics",
                                           kind="rate", transform="rate", is_target=False,
                                           is_headline=True)])], ignore_index=True)
    vv.to_csv(tmp / "variables_hl.csv", index=False)
    tt = rp.tracts.copy(); tt["T1_SUB"] = tt["T1_002"] * 0.5
    tt.to_parquet(tmp / "acs_tracts_filtered.parquet", index=False)
    (tmp / "BUILD_INFO.txt").write_text((rp.acs / "BUILD_INFO.txt").read_text())
    dse = D.load_dataset(split_path, tracts_path=tmp / "acs_tracts_filtered.parquet",
                         variables_path=tmp / "variables_hl.csv", cache_path=P["cache_path"],
                         hash_inputs=False)
    te = dse.targets.set_index("variable_id")
    ok("L10 a headline subtotal loads as an evaluation-only target: is_training False, weight 0, "
       "the training targets' weights still sum to 1; is_headline is carried",
       "T1_SUB" in te.index and not te.loc["T1_SUB", "is_training"]
       and te.loc["T1_SUB", "weight"] == 0 and np.isclose(te.loc[te["is_training"], "weight"].sum(), 1)
       and te.loc["T1_SUB", "is_headline"] and te.loc["T1_002", "is_headline"]
       and dse.info["n_eval_only_targets"] == 1 and dse.info["n_targets"] == 5
       and np.allclose(dse.Y[:, list(te.index).index("T1_SUB")], tt["T1_SUB"]))

    # read-side guards
    (rp.acs / "BUILD_INFO.txt").rename(rp.acs / "BUILD_INFO.bak")
    no_bi = raises(lambda: D.load_dataset(split_path, **P), "didn't finish")
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        D.load_dataset(split_path, **P, allow_incomplete_build=True, hash_inputs=False)
    (rp.acs / "BUILD_INFO.bak").rename(rp.acs / "BUILD_INFO.txt")
    (rp.acs / "BUILD_INFO.txt").write_text("States: SUBSET, 2 of 49\n")
    subset = raises(lambda: D.load_dataset(split_path, **P), "SUBSET")
    (rp.acs / "BUILD_INFO.txt").write_text("Settings ID: abc123 (x)\nStates: all 49\n")
    ok("L9 missing BUILD_INFO.txt or a SUBSET build is refused (override only warns)",
       no_bi and subset and any("didn't finish" in str(w.message) for w in wl))

    (rp.mind / "mind_cache_check.txt").write_text("Result: FAIL (1 failed)\n")
    failed = raises(lambda: D.load_dataset(split_path, **P), "says FAIL")
    (rp.mind / "mind_cache_check.txt").unlink()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        D.load_dataset(split_path, **P, hash_inputs=False)
    (rp.mind / "mind_cache_check.txt").write_text("Result: PASS\n")
    (rp.mind / "mind_cache_spotcheck.txt").write_text("Result: FAIL; rebuild it\n")
    spot = raises(lambda: D.load_dataset(split_path, **P), "says FAIL")
    (rp.mind / "mind_cache_spotcheck.txt").unlink()
    ok("L10 a failed cache check or spot check is refused; an unchecked cache warns",
       failed and spot and any("check_mind_cache.py" in str(w.message) for w in wl))

    z = dict(np.load(rp.mind / "mind_cache.npz"))
    keep = dict(z)
    z2 = {k: v[1:] for k, v in z.items()}
    np.savez(rp.mind / "mind_cache.npz", **z2)
    miss_emb = raises(lambda: D.load_dataset(split_path, **P), "no MIND embedding")
    z3 = dict(keep); z3["lat"] = z3["lat"].copy(); z3["lat"][0] += 0.01
    np.savez(rp.mind / "mind_cache.npz", **z3)
    stale = raises(lambda: D.load_dataset(split_path, **P), "stale cache")
    z4 = dict(keep); z4["embedding"] = z4["embedding"].copy(); z4["embedding"][0, 0] = np.nan
    np.savez(rp.mind / "mind_cache.npz", **z4)
    nan_emb = raises(lambda: D.load_dataset(split_path, **P), "NaN/inf")
    np.savez(rp.mind / "mind_cache.npz", **keep)
    ok("L11 a tract without an embedding, a stale cache, or NaN embeddings are refused",
       miss_emb and stale and nan_emb)
    digest = D.sha256_file(rp.mind / "mind_cache.npz")
    (rp.mind / "mind_cache_check.txt").write_text(f"INFO  file  sha256 {'0' * 64}\nResult: FAIL\n")
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        stale_ok = D.load_dataset(split_path, **P, hash_inputs=False)
    stale_warned = any("different cache file" in str(w.message) for w in wl) and \
        any("no current mind_cache_check.txt" in str(w.message) for w in wl)
    (rp.mind / "mind_cache_check.txt").write_text(f"INFO  file  sha256 {digest}\nResult: FAIL\n")
    current_fail = raises(lambda: D.load_dataset(split_path, **P), "says FAIL")
    (rp.mind / "mind_cache_check.txt").write_text(f"INFO  file  sha256 {digest}\nResult: PASS\n")
    with warnings.catch_warnings(record=True) as wl2:
        warnings.simplefilter("always")
        D.load_dataset(split_path, **P, hash_inputs=False)
    ok("L14 a report for another cache file is ignored with a warning; one for this file "
       "applies (FAIL refuses, PASS loads quietly)",
       stale_ok is not None and stale_warned and current_fail
       and stale_ok.info["cache_reports"]["mind_cache_check.txt"] == "STALE" and not wl2,
       [str(w.message) for w in wl2])

    ok("L13 provenance: settings ID from BUILD_INFO, input hashes, split description",
       ds.info["settings_id"] == "abc123 (acs_slice.py def)"
       and set(ds.info["sha256"]) == {"tracts", "variables", "cache"}
       and ds.info["split"]["source"] == "file")
    return rp


# ---------------------------------------------------------------------------------------
# run_ridge_baseline.py end to end
# ---------------------------------------------------------------------------------------
def _e2_inputs(rp, split_path, gaps=False):
    """The ridge runner's inputs for split_path, rebuilt independently: X, the scored
    targets (the evaluation set: T2_002 pruned), training rows and folds; or, with gaps,
    the per-fold gap masks."""
    P = rp.paths()
    ds = D.load_dataset(split_path, **P, allow_incomplete_build=True, hash_inputs=False)
    rows = ds.rows("train")
    if gaps:
        Rr = ds.fold_roles(rows)
        return [Rr[:, f] == "gap" for f in range(Rr.shape[1])]
    cols = [i for i, v in enumerate(ds.targets["variable_id"]) if v != "T2_002"]
    return ds.X, ds.Y[:, cols], rows, ds.tracts["cv_fold"].to_numpy()[rows]


def runner_tests(tmp: Path, rp: Repo):
    code = rp.root / "src" / "modeling"
    code.mkdir(parents=True)
    for f in ("data.py", "ridge_cp.py", "run_ridge_baseline.py", "run_common.py",
              "target_variants.py"):
        shutil.copy(HERE / f, code / f)
    split_path = write_split(rp, rp.root / "split.parquet")
    write_analysis(rp, split_path)                      # T2_002 pruned; main design pruned

    def run(*argv):
        r = subprocess.run([sys.executable, "run_ridge_baseline.py", "--split-file", str(split_path),
                           *map(str, argv)], cwd=code, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    runs = rp.root / "data" / "runs"
    rc, log = run("--dry-run")
    ok("E1 --dry-run prints the plan and an estimate and writes nothing",
       rc == 0 and "estimated CV time" in log and "Dry run: nothing written" in log
       and not runs.exists(), log)

    rc, log = run("--widths", "64,128,256", "--gammas", "1,10")
    arts = sorted(runs.glob("*/artifacts")) if runs.exists() else []
    good = rc == 0 and len(arts) == 1
    if good:
        a = arts[0]
        info = json.loads((a / "run_info.json").read_text())
        sc = np.load(a / "scores.npz", allow_pickle=False)
        summ = pd.read_csv(a / "summary.csv")
        sel = R.select(sc["SSE"], sc["SST"])
        recomputed = [R.weighted_mean(sel["r2_heldout_fold"][c], sc["weights"])
                      for c in range(len(sc["configs"]))]
        good = (("-ridge-split-" in a.parent.name) and info["data"]["split"]["source"] == "file"
                and f"Split file: {split_path}" in (a / "report.txt").read_text()
                and [tuple(x) for x in sc["configs"]] == [(64, 1), (128, 1), (256, 1), (256, 10)]
                and np.allclose(summ["r2_heldout_fold_selection"], recomputed)
                and {"se_jackknife", "r2_mean_of_per_fold_r2"} <= set(summ.columns)
                and info["data"]["settings_id"].startswith("abc123")
                and len(pd.read_csv(a / "per_target.csv")) == 4
                and "T2_002" not in set(pd.read_csv(a / "per_target.csv")["variable_id"])
                and info["fold_buffer"] is True and "fold buffer drops" in log)
    ok("E2 a run writes labeled artifacts whose tables recompute from scores.npz; it scores "
       "only the evaluation set (the pruned target is absent) and uses the fold buffer",
       good, log)

    rc, log = run("--widths", "256", "--gammas", "1", "--cv", "random")
    ok("E3 --cv random runs over the same training pool",
       rc == 0 and len(list(runs.glob("*-ridge-random-*"))) == 1, log)
    rc, log = run("--widths", "256", "--cv", "split-nobuffer")
    nb = sorted(runs.glob("*-ridge-split-nobuffer-*/artifacts"))
    differs = False
    if rc == 0 and len(nb) == 1 and arts:
        s_buf, s_nob = np.load(arts[0] / "scores.npz"), np.load(nb[0] / "scores.npz")
        c_buf = [tuple(x) for x in s_buf["configs"]].index((256, 1))
        direct = R.cross_validate(*_e2_inputs(rp, split_path), [(256, 1.0)], log=lambda *_: None,
                                  exclude=_e2_inputs(rp, split_path, gaps=True))
        differs = (not np.allclose(s_buf["SSE"][:, c_buf], s_nob["SSE"][:, 0], equal_nan=True)
                   and np.allclose(s_buf["SSE"][:, c_buf], direct["sse"][:, 0], equal_nan=True,
                                   rtol=1e-9))
    ok("E3b --cv split-nobuffer runs the same folds without the fold buffer, labelled a "
       "comparison; the default run's errors equal a direct fit that leaves the gap tracts out, "
       "and differ from the no-buffer run's",
       rc == 0 and len(nb) == 1 and differs
       and json.loads((nb[0] / "run_info.json").read_text())["fold_buffer"] is False
       and "NO fold buffer" in (nb[0] / "report.txt").read_text(), log)
    old = write_split(rp, rp.root / "split_old.parquet", roles=False)
    write_analysis(rp, old, out=rp.root / "ta_old")
    rc1, log1 = run("--widths", "256", "--split-file", old, "--target-analysis", rp.root / "ta_old")
    rc2, log2 = run("--widths", "256", "--target-analysis", rp.root / "no_analysis")
    rc3, log3 = run("--widths", "256", "--target-analysis", rp.root / "no_analysis", "--all-targets")
    dev = sorted(runs.glob("*-ridge-split-*/artifacts"))
    ok("E3c refused: a split without per-fold roles (cv split), and a missing target analysis; "
       "--all-targets scores all 5 training targets and says it's a development run",
       rc1 != 0 and "no per-fold roles" in log1 and rc2 != 0 and "no target analysis" in log2
       and rc3 == 0 and "DEVELOPMENT" in log3
       and any(len(pd.read_csv(a / "per_target.csv")) == 5 for a in dev), log1 + log2 + log3)

    rc, log = run("--widths", "100")
    ok("E4 a width that isn't a MIND width stops the run", rc != 0 and "nested widths" in log, log)


def direct_oof(X, Y, rows, folds, config, alpha_index, alphas, edges):
    """Out-of-fold predictions by a direct solve per fold and target (as direct_r2)."""
    K = int(folds.max()) + 1
    w, g = config
    P = np.full((len(rows), Y.shape[1]), np.nan)
    for f in range(K):
        trp, vap = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        tr, va = rows[trp], rows[vap]
        Xt = X[tr].astype(np.float64)
        mu, sd = Xt.mean(axis=0), Xt.std(axis=0)
        sd[sd == 0] = 1.0
        s = scale_vector(w, g, edges)
        Ztr = (X[tr, :w].astype(np.float64) - mu[:w]) / sd[:w] * s
        Zva = (X[va, :w].astype(np.float64) - mu[:w]) / sd[:w] * s
        for v in range(Y.shape[1]):
            ot, ov = ~np.isnan(Y[tr, v]), ~np.isnan(Y[va, v])
            if ot.sum() < 2 or alpha_index[f, v] < 0:
                continue
            Zt, yt = Ztr[ot], Y[tr, v][ot]
            zb, yb = Zt.mean(axis=0), yt.mean()
            Zc = Zt - zb
            wv = np.linalg.solve(Zc.T @ Zc + alphas[alpha_index[f, v]] * np.eye(w), Zc.T @ (yt - yb))
            P[vap[ov], v] = yb + (Zva[ov] - zb) @ wv
    return P


def oof_tests():
    X, Y, pool, folds = synthetic()
    K = int(folds.max()) + 1
    rng = np.random.default_rng(5)
    alpha_index = rng.integers(0, len(R.ALPHAS), size=(K, Y.shape[1]))
    alpha_index[1, 3] = -1
    worst, nan_same = 0.0, True
    for cfg in ((128, 1.0), (256, 10.0)):
        P = R.oof_predictions(X, Y, pool, folds, cfg, alpha_index, log=lambda *a: None)
        Q = direct_oof(X, Y, pool, folds, cfg, alpha_index, R.ALPHAS, EDGES_256)
        nan_same &= bool((np.isnan(P) == np.isnan(Q)).all())
        m = np.isfinite(Q)
        worst = max(worst, float(np.max(np.abs(P[m] - Q[m]) / (1 + np.abs(Q[m])))))
    ok(f"O1 out-of-fold predictions equal a direct solve per fold and target, two configs, "
       f"mixed alphas (max relative difference {worst:.1e}); NaN exactly where the target is "
       "missing or alpha is -1", nan_same and worst < 1e-6, worst)

    # the held-out-fold selection's SSE equals the SSE of these predictions
    cfg = [(256, 1.0)]
    cv = R.cross_validate(X, Y, pool, folds, cfg, log=lambda *a: None)
    sel = R.select(cv["sse"], cv["sst"])
    ai = sel["heldout_alpha_index"][:, 0, :]
    P = R.oof_predictions(X, Y, pool, folds, cfg[0], ai, log=lambda *a: None)
    res = Y[pool] - P
    sse = np.array([[np.nansum(res[folds == f, v] ** 2) for v in range(Y.shape[1])]
                    for f in range(K)])
    want = sel["heldout_sse"][:, 0, :]
    m = np.isfinite(want)
    ok("O2 the residuals' per-fold SSE equals cross_validate's at the held-out-fold alphas",
       np.allclose(sse[m], want[m], rtol=1e-6, atol=1e-8), np.max(np.abs(sse[m] - want[m])))


def correlogram_tests():
    import correlogram as CG
    rng = np.random.default_rng(2)
    n = 300
    lat, lon = 30 + rng.uniform(size=n), -90 + rng.uniform(size=n)
    lat[7], lon[7] = lat[6], lon[6]                       # two tracts share a point
    lat[11] = np.nan                                      # a tract without a point
    ids = np.array([f"g{i:04d}" for i in range(n)])
    q = ids[[0, 6, 7, 50]]
    nb, km = CG.neighbor_ranks(ids, lat, lon, q, 8)
    xyz = CG.unit_xyz(np.nan_to_num(lat, nan=0), lon)
    good = True
    for r, i in enumerate([0, 6, 7, 50]):
        dd = np.linalg.norm(xyz - xyz[i], axis=1)
        dd[i] = np.inf; dd[11] = np.inf
        want = np.sort(dd)[:8]
        good &= np.allclose(np.sort(np.linalg.norm(xyz[nb[r]] - xyz[i], axis=1)), want)
        good &= i not in nb[r] and 11 not in nb[r]
    good &= 7 in nb[1] and 6 in nb[2]                     # the shared point is rank 1
    hav = 2 * 6371.0088 * np.arcsin(np.sqrt(
        np.sin(np.radians(lat[nb[0, 0]] - lat[0]) / 2) ** 2 + np.cos(np.radians(lat[0]))
        * np.cos(np.radians(lat[nb[0, 0]])) * np.sin(np.radians(lon[nb[0, 0]] - lon[0]) / 2) ** 2))
    ok("C1 neighbor ranks: the k nearest of all located tracts, self excluded by id (a shared "
       "point stays a neighbor), tracts without a point skipped; distances in km",
       good and abs(km[0, 0] - hav) < 1e-6 * max(hav, 1))

    res = rng.standard_normal((n, 3))
    res[rng.uniform(size=n) < 0.2, 1] = np.nan
    nbr = rng.integers(0, n, size=(n, 4))
    nbr[rng.uniform(size=(n, 4)) < 0.3] = -1
    rho, cnt = CG.residual_correlogram(res, nbr)
    good = True
    for j in range(4):
        for v in range(3):
            h = nbr[:, j] >= 0
            a, b = res[h, v], res[nbr[h, j], v]
            m = np.isfinite(a) & np.isfinite(b)
            good &= np.isclose(rho[j, v], np.corrcoef(a[m], b[m])[0, 1]) and cnt[j, v] == m.sum()
    wv = np.array([0.5, 0.3, 0.2])
    rr = rho.copy(); rr[0, 1] = np.nan
    cw = CG.weighted_curve(rr, wv)
    ok("C2 per-rank correlations equal np.corrcoef over the observed pairs; the weighted "
       "curve renormalizes over finite values",
       good and np.isclose(cw[0], (0.5 * rr[0, 0] + 0.2 * rr[0, 2]) / 0.7)
       and np.isclose(cw[1], wv @ rho[1]))

    ok("C3 choose_k: the first rank below the cutoff (NaN never counts); None if no rank is",
       CG.choose_k(np.array([0.5, np.nan, 0.12, 0.08, 0.2]), 0.1) == 4
       and CG.choose_k(np.array([0.5, 0.3]), 0.1) is None
       and CG.max_after(np.array([0.5, 0.08, 0.2]), 2) == 0.2)

    # a field with a known correlogram: a moving average of window 8 along a line, so
    # neighbors at distance d (ranks 2d-1, 2d) correlate 1 - d/8; 0.125 at d = 7, 0 at d = 8
    m = 40000
    e = np.random.default_rng(9).standard_normal(m + 8)
    field = np.convolve(e, np.ones(8), mode="valid")[:m]
    ids = np.array([f"t{i:05d}" for i in range(m)])
    nb, _ = CG.neighbor_ranks(ids, np.zeros(m), np.arange(m) * 1e-3, ids, 20)
    rho, _ = CG.residual_correlogram(field[:, None], nb)
    curve = CG.weighted_curve(rho, np.ones(1))
    ks = {c: CG.choose_k(curve, c) for c in (0.05, 0.1, 0.2)}
    ok(f"C4 a field with known correlation 1 - d/8: k = 15 at cutoff 0.1 and 0.05 (d = 8), "
       f"13 at 0.2 (d = 7); got {ks}", ks == {0.05: 15, 0.1: 15, 0.2: 13},
       np.round(curve, 3))


def correlogram_runner_tests(tmp: Path, rp: Repo):
    code = rp.root / "src" / "modeling"
    for f in ("correlogram.py", "buffer_correlogram.py"):
        shutil.copy(HERE / f, code / f)
    extra = pd.DataFrame({"GEOID": ["99001000001", "99001000002"], "lat": [35.5, 35.2],
                          "lon": [-99.5, -99.1]})               # excluded tracts still count
    pd.concat([rp.tracts[["GEOID", "lat", "lon"]], extra]).to_parquet(
        rp.acs / "acs_tracts_all.parquet", index=False)
    runs = rp.root / "data" / "runs"
    before = set(runs.glob("*-buffer-k-*")) if runs.exists() else set()

    def run(*argv):
        r = subprocess.run([sys.executable, "buffer_correlogram.py", *map(str, argv)], cwd=code,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    split_path = write_split(rp, rp.root / "split_cg.parquet")
    sp_cg = pd.read_parquet(split_path)
    rc, log = run("--dry-run", "--kmax", "20", "--split-file", split_path)
    ok("E6 buffer_correlogram --dry-run prints the plan and writes nothing",
       rc == 0 and "Dry run: nothing written" in log
       and set(runs.glob("*-buffer-k-*")) == before, log)

    rc, log = run("--pool", "all", "--widths", "128,256", "--kmax", "20")
    new = sorted(set(runs.glob("*-buffer-k-all-*")) - before)
    good = rc == 0 and len(new) == 1
    if good:
        a = new[0] / "artifacts"
        cg = pd.read_csv(a / "correlogram.csv")
        rz = np.load(a / "oof_residuals.npz")
        cz = np.load(a / "correlogram.npz")
        info = json.loads((a / "run_info.json").read_text())
        n_train = len(rp.tracts)                          # --pool all: every tract
        rep = (a / "report.txt").read_text()
        good = (len(cg) == 20 and list(cg["rank"]) == list(range(1, 21))
                and rz["residuals"].shape == (n_train, 5) and len(rz["geoid"]) == n_train
                and np.allclose(cg["rho_weighted"], cz["curve"], equal_nan=True, rtol=1e-5)
                and "Cutoff 0.1:" in rep and "Cutoff 0.05:" in rep and "Cutoff 0.2:" in rep
                and "held-out PUMAs INCLUDED" in rep and "NOT for choosing k" in rep
                and "Not the decision run" in rep and "build_splits.py --buffer-k" not in rep
                and info["chosen_config"] in ([128, 1.0], [256, 1.0])
                and (cg["share_neighbors_in_pool"] <= 1).all()
                and (cg["share_neighbors_in_pool"] < 1).any())     # the 2 excluded tracts
    ok("E7 --pool all writes a correlogram over ranks 1..kmax, residuals for every filtered "
       "tract, k at each cutoff, and says it's not for choosing k", good, log)

    n_split_train = int((sp_cg["split"] == "train").sum())
    rc, log = run("--pool", "train", "--split-file", split_path, "--widths", "256", "--kmax", "20")
    new = sorted(set(runs.glob("*-buffer-k-train-*")) - before)
    good = rc == 0 and len(new) == 1
    if good:
        rz = np.load(new[0] / "artifacts" / "oof_residuals.npz")
        good = (len(rz["geoid"]) == n_split_train < len(rp.tracts)
                and "Pool: training tracts of" in (new[0] / "artifacts" / "report.txt").read_text())
    ok("E9 --pool train: the pool is that split's training tracts only", good, log)

    rc, log = run("--split-file", split_path, "--widths", "256", "--kmax", "20")
    new = sorted(set(runs.glob("*-buffer-k-outside-*")) - before)
    good = rc == 0 and len(new) == 1
    if good:
        a = new[0] / "artifacts"
        rz = np.load(a / "oof_residuals.npz")
        rep = (a / "report.txt").read_text()
        info = json.loads((a / "run_info.json").read_text())
        want = set(sp_cg.loc[sp_cg["split"] != "held_out_puma", "GEOID"])
        held = set(sp_cg.loc[sp_cg["split"] == "held_out_puma", "GEOID"])
        good = (set(rz["geoid"]) == want and not (set(rz["geoid"]) & held)
                and "outside the held-out PUMAs" in rep and "uniform weights (D12)" in rep
                and info["data"]["split"]["pool"] == "outside-held-out"
                and info["data"]["split"]["split_sha256"] == D.sha256_file(split_path)
                and ("build_splits.py --buffer-k" in rep or "none within" in rep))
    ok("E10 the default pool, the one for choosing k: every tract outside the held-out PUMAs "
       "(training + buffer), none held out, uniform weights, split recorded", good, log)
    rc, log = run("--split-file", rp.root / "no_such_split.parquet", "--widths", "256",
                  "--kmax", "20")
    ok("E11 without a split file the default pool refuses to run (it can't tell test tracts "
       "apart)", rc != 0 and "no split file" in log, log)

    (rp.acs / "acs_tracts_all.parquet").unlink()
    rc, log = run("--split-file", split_path, "--widths", "256", "--kmax", "20")
    ok("E8 without the all-tracts file it stops (neighbor ranks must count every tract)",
       rc != 0 and "all-tracts" in log, log)


def config_tests():
    import run_ridge_baseline as M
    c = M.build_configs
    ok("M1 --widths are truncation configs, --gammas penalty configs, nothing else added",
       len(c(3072, None, None)) == 11 and c(3072, [256], None) == [(256, 1.0)]
       and c(3072, None, [1.0, 10.0]) == [(3072, 1.0), (3072, 10.0)]
       and c(3072, [3072], [1.0, 10.0]) == [(3072, 1.0), (3072, 10.0)])
    exits = []
    for args in (([100], None), ([4096], None), (None, [0.0]), (None, [-3.0])):
        try:
            c(3072, *args); exits.append(False)
        except SystemExit:
            exits.append(True)
    ok("M2 a width that isn't a MIND width, wider than the cache, or a gamma <= 0 is refused",
       all(exits), exits)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="modeling_test_"))
    try:
        ridge_tests()
        oof_tests()
        correlogram_tests()
        config_tests()
        rp = data_tests(tmp)
        runner_tests(tmp, rp)
        correlogram_runner_tests(tmp, rp)
    except Exception:
        RESULTS.append(False)
        print(f"FAIL crashed after {NAMES[-1] if NAMES else 'setup'}:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
