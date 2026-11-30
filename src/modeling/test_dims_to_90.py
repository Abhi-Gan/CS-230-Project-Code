#!/usr/bin/env python3
"""
test_dims_to_90.py -- offline tests for dims_to_90.py (no TensorFlow; a few seconds).

The statistic against hand cases (ties, best R^2 <= 0, unscored widths), the partial
Spearman removing a shared driver, #20's control on known numbers, and dims_to_90.py end to
end on synthetic run folders whose R^2 curves have a known 90% point: the per-variable
values recompute, two near-identical seeds pass the tau bar while noisy ones don't, the
smoothness correlation has the planted sign, and every refusal fires.

Run from anywhere: python src/modeling/test_dims_to_90.py   Exits 1 if any test fails.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dims_to_90 as DT  # noqa: E402

RESULTS = []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail):
        print("    " + str(detail)[-2000:])


def refuses(fn, needle):
    try:
        fn()
    except SystemExit as e:
        return needle in str(e.code), str(e.code)
    return False, "did not exit"


# ---- synthetic repo -------------------------------------------------------------------

V, NT, K, D = 60, 15, 5, 128
WIDTHS = np.arange(1, D + 1)


def planted(seed_noise=0.0, rng_seed=0):
    """Per-variable Moran's I, reliability and an R^2(m) curve whose 90% point falls at
    m* = 2^k with k decreasing in Moran's I (smooth -> few dims). seed_noise jitters k."""
    rng = np.random.default_rng(42)
    moran = np.sort(rng.uniform(0.2, 0.9, V))[::-1].copy()
    rng.shuffle(moran)
    rel = np.clip(0.3 + 0.6 * rng.uniform(size=V), 0, 1)
    k = np.clip(np.round(6 * (1 - moran) / 0.8), 0, 6)     # m* <= 64 < D
    noise = np.random.default_rng(rng_seed).normal(0, seed_noise, V)
    k = np.clip(np.round(k + noise), 0, 6)
    mstar = 2.0 ** k
    best = 0.2 + 0.5 * rng.uniform(size=V)
    # R^2(m) = best * min(1, 0.9 * m / m*) for m < m*, then rising to best at D
    r2 = np.empty((D, V))
    for v in range(V):
        m = WIDTHS.astype(float)
        lo = 0.89 * best[v] * m / mstar[v]
        hi = best[v] * (0.901 + 0.099 * (m - mstar[v]) / max(D - mstar[v], 1))
        r2[:, v] = np.where(m < mstar[v], np.minimum(lo, 0.89 * best[v]), hi)
    return moran, rel, mstar, r2


def write_run(d: Path, r2, seed=0, settings_extra=None, probe_widths="all", holdout=None,
              sha="AAA", cache="C1", variant="pruned"):
    d.mkdir(parents=True)
    a = d / "artifacts"
    a.mkdir()
    SST = np.full((K, V), 10.0)
    SSE = np.repeat(((1 - r2) * 10.0)[None, :, None, :], K, axis=0)   # (K, nW, 1, V)
    ids = np.array([f"T{v // 4:02d}_{v:03d}" for v in range(V)])
    np.savez(a / "scores.npz", SSE=SSE, SST=SST, widths=WIDTHS, alphas=np.array([1.0]),
             target_ids=ids, eval_only=np.zeros(V, bool), headline=np.zeros(V, bool),
             weights=np.ones(V), folds=np.arange(200) % K, run_folds=np.arange(K))
    settings = {"lr": 1e-3, "dropout": 0.3, "seed": seed, "holdout_family": holdout}
    settings.update(settings_extra or {})
    (a / "run_info.json").write_text(json.dumps({
        "settings": settings, "probe_widths": probe_widths, "train_targets": variant,
        "data": {"sha256": {"cache": cache}},
        "target_analysis": {"dir": "x", "targets_csv_sha256": sha}}))
    return d, ids


def write_analysis(d: Path, ids, moran, rel, split_file: Path):
    d.mkdir(parents=True)
    fam = np.where(np.arange(V) < 20, "demographics", np.where(np.arange(V) < 40, "economic", "housing"))
    pd.DataFrame({"variable_id": ids, "table": [i.split("_")[0] for i in ids], "family": fam,
                  "morans_i": moran, "reliability": rel, "prune": False,
                  "in_evaluation_set": True}).to_csv(d / "targets.csv", index=False)
    sha = hashlib.sha256(split_file.read_bytes()).hexdigest()
    (d / "target_analysis_info.json").write_text(json.dumps(
        {"sha256": {"split_file": sha}, "dry_run": False, "main_design": "pruned"}))
    return hashlib.sha256((d / "targets.csv").read_bytes()).hexdigest()


# ---- tests ----------------------------------------------------------------------------

def unit_tests():
    w = np.array([1, 2, 4, 8])
    r2 = np.array([[0.1, -0.2, np.nan, 0.5],
                   [0.5, -0.1, 0.3, 0.5],
                   [0.89, -0.05, np.nan, 0.5],
                   [1.0, -0.3, 0.2, 0.4]])
    d, b = DT.dims_to_frac(r2, w)
    ok("U1 dims_to_frac: first width at 90% of the max; best<=0 and gaps handled",
       np.array_equal(d[[0, 2, 3]], [8, 2, 1]) and np.isnan(d[1])
       and np.allclose(b[[0, 2, 3]], [1.0, 0.3, 0.5]), (d, b))
    r2b = np.array([[0.9], [1.0]])
    ok("U2 exactly 90% counts as reached", DT.dims_to_frac(r2b, [1, 2])[0][0] == 1)
    try:
        DT.dims_to_frac(r2b, [2, 1]); bad = False
    except DT.DimsError:
        bad = True
    ok("U3 unsorted widths refused", bad)

    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x, y = z + 0.3 * rng.normal(size=500), z + 0.3 * rng.normal(size=500)
    ok("U4 partial Spearman removes a shared driver",
       DT.spearman(x, y) > 0.8 and abs(DT.partial_spearman(x, y, z)) < 0.15,
       (DT.spearman(x, y), DT.partial_spearman(x, y, z)))

    L = np.array([[1.0, 2.0, 3.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0, 6.0]])
    m = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ac = DT.autocorr_control(L + np.array([[0.1], [-0.1]]), m)
    X = np.column_stack([np.ones(5), m])
    res = L[0] - X @ np.linalg.lstsq(X, L[0], rcond=None)[0]
    ok("U5 #20 control: residual SD and seed-to-seed SD by hand",
       np.isclose(ac["residual_sd"], np.sqrt((res ** 2).sum() / 3))
       and np.isclose(ac["seed_sd"], np.sqrt(2 * 5 * 0.01 / 5)), ac)

    tables = np.repeat(np.arange(10), 5)
    lo, hi = DT.table_bootstrap(lambda ix: float(np.mean(ix < 25)), tables, 500)
    ok("U6 table bootstrap resamples whole tables (interval brackets 0.5)", lo < 0.5 < hi, (lo, hi))


def e2e_tests(tmp: Path):
    split = tmp / "splits.parquet"
    split.write_bytes(b"split v1")
    moran, rel, mstar, r2 = planted()
    r0, ids = write_run(tmp / "s0", r2, seed=0)
    ta = tmp / "analysis"
    sha = write_analysis(ta, ids, moran, rel, split)
    for p in ("s0",):
        info = json.loads((tmp / p / "artifacts" / "run_info.json").read_text())
        info["target_analysis"]["targets_csv_sha256"] = sha
        (tmp / p / "artifacts" / "run_info.json").write_text(json.dumps(info))
    _, _, _, r2_1 = planted(seed_noise=0.25, rng_seed=1)
    r1, _ = write_run(tmp / "s1", r2_1, seed=1, sha=sha)
    base = ["--split-file", str(split), "--target-analysis", str(ta), "--n-boot", "200"]

    out = tmp / "out"
    s = DT.main(base + ["--run", str(r0), "--run", str(r1), "--out-dir", str(out)])
    per = pd.read_csv(out / "per_target.csv")
    ok("E1 dims-to-90% recomputes the planted m* for every variable",
       np.array_equal(per["dims90_seed0"].to_numpy(), mstar), per["dims90_seed0"].head())
    ok("E2 outputs written", all((out / f).exists() for f in
                                 ("per_target.csv", "report.txt", "summary.json", "dims_vs_moran.svg")))
    st = s["seed_stability"][0]
    ok("E3 near-identical seeds: tau above the bar", st["tau"] >= 0.6 and st["meets_bar"], st)
    ok("E4 planted smoothness relation: Spearman strongly negative with an interval below 0",
       s["smoothness"]["spearman"] < -0.8 and s["smoothness"]["ci"][1] < 0, s["smoothness"])
    ok("E5 #20 control computed with two runs", np.isfinite(s["autocorrelation_control"]["ratio"]),
       s["autocorrelation_control"])

    _, _, _, r2_n = planted(seed_noise=4.0, rng_seed=7)
    rn, _ = write_run(tmp / "noisy", r2_n, seed=2, sha=sha)
    s2 = DT.main(base + ["--run", str(r0), "--run", str(rn), "--out-dir", str(tmp / "out2")])
    ok("E6 noisy seed: tau below the bar and reported as not meeting it",
       s2["seed_stability"][0]["tau"] < 0.6 and not s2["seed_stability"][0]["meets_bar"]
       and "does NOT meet" in (tmp / "out2" / "report.txt").read_text(), s2["seed_stability"])
    s3 = DT.main(base + ["--run", str(r0), "--out-dir", str(tmp / "out3")])
    ok("E7 one run: stability skipped, smoothness still reported",
       s3["seed_stability"] == [] and np.isfinite(s3["smoothness"]["spearman"]))

    rs, _ = write_run(tmp / "same", r2_1, seed=0, sha=sha)
    rd, _ = write_run(tmp / "diff", r2_1, seed=1, settings_extra={"dropout": 0.1}, sha=sha)
    rh, _ = write_run(tmp / "hold", r2_1, seed=1, holdout="housing", sha=sha)
    rl, _ = write_run(tmp / "ladder", r2_1, seed=1, probe_widths="ladder", sha=sha)
    ro, _ = write_run(tmp / "otherta", r2_1, seed=1, sha="BBB")
    rc, _ = write_run(tmp / "othercache", r2_1, seed=1, sha=sha, cache="C2")
    rv, _ = write_run(tmp / "othervar", r2_1, seed=1, sha=sha, variant="reliability")
    split2 = tmp / "splits2.parquet"
    split2.write_bytes(b"split v2")
    cases = [
        ("R1 two runs with the same seed", ["--run", str(r0), "--run", str(rs)], "share a seed"),
        ("R2 runs differing in more than the seed", ["--run", str(r0), "--run", str(rd)], "dropout"),
        ("R3 a held-out-family run", ["--run", str(rh)], "all-families"),
        ("R4 a ladder-only run", ["--run", str(rl)], "ladder widths only"),
        ("R5 a run trained with another target analysis", ["--run", str(ro)], "different target analysis"),
        ("R8 runs on different input caches", ["--run", str(r0), "--run", str(rc)], "different input caches"),
        ("R9 runs of different target variants", ["--run", str(r0), "--run", str(rv)], "target variants"),
    ]
    for name, extra, needle in cases:
        good, msg = refuses(lambda: DT.main(base + extra + ["--out-dir", str(tmp / "x")]), needle)
        ok(name + " refused", good, msg)
    good, msg = refuses(lambda: DT.main(["--split-file", str(split2), "--target-analysis", str(ta),
                                         "--run", str(r0), "--out-dir", str(tmp / "x")]),
                        "different split file")
    ok("R6 an analysis computed on another split refused", good, msg)
    s4 = DT.main(base + ["--run", str(rl), "--allow-ladder", "--out-dir", str(tmp / "out4")])
    ok("R7 --allow-ladder accepts it with a warning",
       "WARNING" in (tmp / "out4" / "report.txt").read_text() and s4["n_targets"] == V)


def main():
    for fn in (unit_tests,):
        try:
            fn()
        except Exception:
            ok(fn.__name__ + " crashed", False, traceback.format_exc())
    with tempfile.TemporaryDirectory() as t:
        try:
            e2e_tests(Path(t))
        except Exception:
            ok("e2e_tests crashed", False, traceback.format_exc())
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
