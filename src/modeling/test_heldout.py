#!/usr/bin/env python3
"""
test_heldout.py -- offline tests for the held-out-PUMA evaluation (D9, #49) that need no
TensorFlow: ridge_cp.fit_predict (against oof_predictions and a direct solve, and that it
never reads the prediction rows' targets), the R^2 convention, the PUMA-block bootstrap
(against a reference loop), the verdict rule, every CV-side selection (on hand-made run
artifacts) and the refusals before any data is loaded. The end-to-end runs (real CV
runs on a synthetic repo, --check and --final, the held-out labels' non-influence on
everything chosen or trained) are in test_mlp.py.

Run from anywhere (a few seconds): python src/modeling/test_heldout.py
Exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heldout_eval as H  # noqa: E402
import ridge_cp as R  # noqa: E402

RESULTS = []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail) != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2500:])


def raises(fn, exc, text):
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


def direct_ridge(X, y, alpha, scale):
    """Closed form for one target: standardize with the fit rows' population SD, scale,
    center, penalize the slope only."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd * scale
    xb, yb = Xs.mean(0), y.mean()
    A = (Xs - xb).T @ (Xs - xb) + alpha * np.eye(X.shape[1])
    beta = np.linalg.solve(A, (Xs - xb).T @ (y - yb))
    return lambda Xn: yb + ((Xn - mu) / sd * scale - xb) @ beta


def fit_predict_tests():
    rng = np.random.default_rng(0)
    n, d, V = 400, 6, 3
    X = rng.standard_normal((n, d)) * [1, 2, 3, 0.5, 1, 4] + 3
    Y = X @ rng.standard_normal((d, V)) + rng.standard_normal((n, V))
    Y[rng.uniform(size=n) < 0.2, 1] = np.nan            # a second missingness pattern
    fit, pred = np.arange(300), np.arange(300, 400)
    ai = np.array([5, 9, 12])
    P = R.fit_predict(X, Y, fit, pred, (d, 1.0), ai, plain=True)
    want = np.column_stack([direct_ridge(X[fit][np.isfinite(Y[fit, v])], Y[fit, v][np.isfinite(Y[fit, v])],
                                         R.ALPHAS[ai[v]], 1.0)(X[pred]) for v in range(V)])
    # the direct solve standardizes over each target's own observed rows; fit_predict (like
    # cross_validate) standardizes over all fit rows -> equal for the fully observed targets
    ok("F1 fit_predict equals a direct ridge solve for fully observed targets (alpha per "
       "target, unpenalized intercept)", np.allclose(P[:, [0, 2]], want[:, [0, 2]], atol=1e-8),
       np.abs(P[:, [0, 2]] - want[:, [0, 2]]).max())

    rows = np.arange(n)
    folds = np.where(rows < 300, 1, 0)                   # fold 0: the prediction rows
    # oof_predictions needs a MIND width, so compare on a MIND-shaped input
    Xm = rng.standard_normal((n, 128)) + 1
    Ym = Xm[:, :8] @ rng.standard_normal((8, V)) + rng.standard_normal((n, V))
    Ym[rng.uniform(size=n) < 0.15, 2] = np.nan
    for gamma in (1.0, 10.0):
        Pm = R.fit_predict(Xm, Ym, fit, pred, (128, gamma), ai)
        oof = R.oof_predictions(Xm, Ym, rows, folds, (128, gamma), np.vstack([ai, -np.ones(V, int)]),
                                log=lambda *a: None)
        obs = np.isfinite(Ym[pred])
        good = np.allclose(Pm[obs], oof[pred][obs], atol=1e-7)
        ok(f"F2 fit_predict equals oof_predictions' fit on the same rows (chunk penalty gamma "
           f"{gamma:g}, a missing-target pattern)", good, np.nanmax(np.abs(Pm[obs] - oof[pred][obs])))
    Yp = Y.copy()
    Yp[pred] = rng.standard_normal((len(pred), V)) * 1e6
    Yp[pred[:20]] = np.nan
    ok("F3 fit_predict never reads the prediction rows' targets (garbage or NaN there: same "
       "predictions, for every prediction row)",
       np.array_equal(R.fit_predict(X, Yp, fit, pred, (d, 1.0), ai, plain=True), P, equal_nan=True))
    ok("F4 fit_predict refuses overlapping rows, a wrong alpha shape and plain gamma != 1; "
       "alpha -1 leaves a target NaN",
       raises(lambda: R.fit_predict(X, Y, fit, fit[:5], (d, 1.0), ai, plain=True), ValueError, "overlap")
       and raises(lambda: R.fit_predict(X, Y, fit, pred, (d, 1.0), ai[:2], plain=True), ValueError, "(V,)")
       and raises(lambda: R.fit_predict(X, Y, fit, pred, (d, 3.0), ai, plain=True), ValueError, "gamma 1")
       and np.isnan(R.fit_predict(X, Y, fit, pred, (d, 1.0), np.array([5, -1, 12]), plain=True)[:, 1]).all())


def scoring_tests():
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((50, 3)) + [0, 5, -2]
    P = Y + rng.standard_normal((50, 3)) * [0.5, 1.0, 2.0]
    Y[:5, 1] = np.nan
    P[7, 2] = np.nan
    r2, sse, sst, nn = H.target_r2(P, Y)
    want = []
    for v in range(3):
        m = np.isfinite(Y[:, v]) & np.isfinite(P[:, v])
        want.append(1 - ((Y[m, v] - P[m, v]) ** 2).sum() / ((Y[m, v] - Y[m, v].mean()) ** 2).sum())
    ok("S1 held-out R^2 per target: SST around the scored rows' own mean, over rows with a "
       "value and a prediction (hand computation)", np.allclose(r2, want) and list(nn) == [50, 45, 49])
    groups = np.repeat(np.arange(10), 5)
    s = H.block_sums(P, Y, groups)
    tot = H.r2_from_sums(s["n"].sum(0), s["sy"].sum(0), s["syy"].sum(0), s["sse"].sum(0))
    ok("S2 per-PUMA sums reproduce the same R^2 when every PUMA is counted once",
       np.allclose(tot, r2, atol=1e-10), (tot, r2))
    # bootstrap against a reference loop: resample PUMAs, rebuild the rows, recompute
    hl = np.array([True, True, False])
    sums = {"a": s, "b": H.block_sums(P * 0.9 + 0.1, Y, groups)}
    B = 40
    got = H.bootstrap(sums, hl, B, seed=4)
    rng2 = np.random.default_rng(4)
    draws = rng2.integers(0, 10, size=(B, 10))
    ref = {"a": [], "b": []}
    for b in range(B):
        rows = np.concatenate([np.flatnonzero(groups == g) for g in draws[b]])
        for key, PP in (("a", P), ("b", P * 0.9 + 0.1)):
            rr, *_ = H.target_r2(PP[rows], Y[rows])
            ref[key].append(np.nanmean(rr[hl]))
    ok("S3 PUMA-block bootstrap equals a reference loop that resamples whole PUMAs and "
       "rescoring them; the same draws for every method (paired)",
       np.allclose(got["a"], ref["a"]) and np.allclose(got["b"], ref["b"]),
       np.abs(np.array(got["a"]) - ref["a"]).max())
    regs = ["Midwest", "Northeast", "South", "West"]
    v = lambda diff, ours, base: H.verdict(np.asarray(diff, float), ours, base, regs)  # noqa: E731
    up = np.linspace(0.01, 0.05, 101)
    ours4 = dict(zip(regs, [0.5] * 4))
    ok("S4 verdict: beats only if the 95% interval lies above zero AND >= 3 of 4 regions "
       "favor ours; a lower bound below or exactly at zero, 2 wins, or a missing region "
       "(counts against) all fail",
       v(up, ours4, dict(zip(regs, [0.4] * 4)))["beats"]
       and v(up, ours4, dict(zip(regs, [0.4, 0.4, 0.4, 0.6])))["beats"]
       and not v(up, ours4, dict(zip(regs, [0.4, 0.4, 0.6, 0.6])))["beats"]
       and not v(np.linspace(-0.002, 0.05, 101), ours4, dict(zip(regs, [0.4] * 4)))["beats"]
       and not v(np.concatenate([np.zeros(10), up]), ours4, dict(zip(regs, [0.4] * 4)))["beats"]
       and not v(up, {g: 0.5 for g in regs[:2]}, dict(zip(regs, [0.4] * 4)))["beats"]
       and v(up, ours4, dict(zip(regs, [0.4] * 4)))["region_wins"] == 4)


# ---------------------------------------------------------------------------------------
# hand-made CV runs: K = 3 folds, 4 targets (T0..T2 training, T3 an evaluation-only
# headline subtotal); headline: T0, T1, T3
IDS = ["T0", "T1", "T2", "T3"]
EO = np.array([False, False, False, True])
HL = np.array([True, True, False, True])
K, ALPHAS = 3, np.array([0.1, 1.0, 10.0])
PROV = {"split": {"path": "s", "sha256": "split-sha"}, "tracts": "t", "variables": "v",
        "cache": "c", "weights": "uniform",
        "sha256": {"tracts": "tr-sha", "variables": "va-sha", "cache": "cache-sha"}}


def scores(root, name, nC, r2grid, **extra):
    """SSE from a target R^2 grid r2grid[c, a, v] (same in every fold), SST = 10."""
    a = root / name / "artifacts"; a.mkdir(parents=True)
    SST = np.full((K, len(IDS)), 10.0)
    SSE = np.broadcast_to((1 - np.asarray(r2grid))[None] * 10.0, (K, nC, len(ALPHAS), len(IDS))).copy()
    np.savez(a / "scores.npz", SSE=SSE, SST=SST, alphas=ALPHAS, target_ids=np.array(IDS),
             eval_only=EO, headline=HL, weights=np.where(EO, 0.0, 1 / 3), folds=np.arange(30) % K,
             **extra)
    return a


def info(a, cache="cache-sha", settings=None, **kw):
    prov = json.loads(json.dumps(PROV)); prov["sha256"]["cache"] = cache
    d = {"fold_buffer": True, "data": prov, "target_analysis": {"targets_csv_sha256": "ta"},
         "report_weights": "uniform", "command": ["x"], **kw}
    if settings is not None:
        d["settings"] = settings
    (a / "run_info.json").write_text(json.dumps(d))


def make_runs(root, mlp_ladder_r2=None, holdout=None, ridge_cache="cache-sha", folds_shift=False):
    widths = [1, 2, 4, 8]
    # MLP: per width, R^2 grid over alphas; the best alpha differs by target
    lad = mlp_ladder_r2 or [0.1, 0.3, 0.5, 0.5]
    g = np.zeros((len(widths), len(ALPHAS), len(IDS)))
    for i, base in enumerate(lad):
        g[i] = base
        g[i, 2, 0] += 0.05          # T0 prefers alpha 10
        g[i, 0, 1] += 0.05          # T1 prefers alpha 0.1
    a = scores(root, "mlp", len(widths), g, widths=np.array(widths),
               loss_weights=np.where(EO, 0.0, 1.0))
    s = {"width": 10, "gamma": 1.0, "hidden": [8], "dim": 8, "ladder": [1, 2, 4, 8], "seed": 0,
         "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-2, "batch_size": 8, "max_epochs": 50,
         "patience": 5, "full_info": False}
    if holdout:
        s["holdout_family"] = holdout
    info(a, settings=s, n_targets_in_loss=3, train_targets="pruned")
    pd.DataFrame({"variable_id": IDS, "family": ["demographics", "economic", "housing", "demographics"],
                  "table": ["A", "B", "C", "A"]}).to_csv(a / "per_target.csv", index=False)
    log = []
    for f, best in enumerate([12, 30, 21]):
        for e in range(1, 36):
            log.append({"fold": f, "epoch": e, "train_loss": 1.0, "inner_loss": abs(e - best) + 1.0})
    pd.DataFrame(log).to_csv(a / "training_log.csv", index=False)
    # ridge on the same input: one configuration
    b = scores(root, "ri", 1, np.full((1, len(ALPHAS), len(IDS)), 0.3), config=np.array([10, 1.0]))
    info(b, cache=ridge_cache)
    # chunked ridge on MIND: widths 4 and 8 (full); gammas 1 and 10 at full width
    gm = np.zeros((3, len(ALPHAS), len(IDS)))
    gm[0], gm[1], gm[2] = 0.2, 0.25, 0.27                 # (4,1), (8,1), (8,10): gamma 10 wins
    c = scores(root, "rm", 3, gm, configs=np.array([[4, 1.0], [8, 1.0], [8, 10.0]]))
    info(c, cache="mind-sha")
    # IDW: k values 4, 8, 16; T2 prefers 16
    gk = np.full((1, 3, len(IDS)), 0.2); gk[0, 1] = 0.25; gk[0, 2, 2] = 0.3
    dd = scores(root, "idw", 1, gk, k_values=np.array([4, 8, 16]), power=1.0)
    if folds_shift:
        z = dict(np.load(dd / "scores.npz")); z["folds"] = (np.arange(30) + 1) % K
        np.savez(dd / "scores.npz", **z)
    info(dd, cache="mind-sha")
    return {k: root / n for k, n in (("mlp", "mlp"), ("ri", "ri"), ("rm", "rm"), ("idw", "idw"))}


def run_main(argv):
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            H.main([str(x) for x in argv])
        return 0, ""
    except SystemExit as e:       # sys.exit(message) or argparse's error (message on stderr)
        return 1, f"{e.code} {err.getvalue()}"


def selection_tests(tmp: Path):
    p = make_runs(tmp / "a")
    runs = {"mlp": H.load_run(p["mlp"], "mlp"), "ridge_input": H.load_run(p["ri"], "ridge_input"),
            "ridge_mind": H.load_run(p["rm"], "ridge_mind"), "idw": H.load_run(p["idw"], "idw")}
    H.check_runs(runs)
    s = H.select_all(runs)
    ok("L1 CV-side selections from the runs' own scores: our m = the smallest ladder width "
       "with the best CV primary metric (a tie at 4 and 8 -> 4); the probes' alpha per "
       "target at it (all-fold choice: T0 10, T1 0.1); epochs = the median of the folds' "
       "best epochs (12, 21, 30 -> 21); MIND: the best full-width gamma (10, not the "
       "narrower config); IDW: k per target (T2 16, the rest 8)",
       s["ours"]["m"] == 4 and list(s["ours"]["alpha_index"][:2]) == [2, 0]
       and s["ours"]["epochs"] == 21 and s["ours"]["best_epochs"] == [12, 21, 30]
       and s["ridge_mind"]["config"] == (8, 10.0) and list(s["idw"]["k"]) == [8, 8, 16, 8]
       and np.isclose(s["ours"]["cv_primary"], (0.55 + 0.55 + 0.5) / 3),
       {k: (v["m"] if k == "ours" else v.get("config")) for k, v in s.items()})

    q = make_runs(tmp / "b")
    cases = [
        ("no mode (neither --check nor --final)", [], "pass --check"),
        ("a held-out-family MLP run", ["--check"], "holds out family", dict(holdout="economic")),
        ("ridge on another cache", ["--check"], "isn't on the MLP's input cache", dict(ridge_cache="x")),
        ("different CV folds", ["--check"], "different CV folds", dict(folds_shift=True)),
    ]
    res = []
    for i, c in enumerate(cases):
        rp = make_runs(tmp / f"c{i}", **(c[3] if len(c) > 3 else {}))
        argv = c[1] + ["--mlp", rp["mlp"], "--ridge-input", rp["ri"], "--ridge-mind", rp["rm"],
                       "--idw", rp["idw"], "--out-root", tmp / "out"]
        rc, msg = run_main(argv)
        res.append((c[0], rc != 0 and c[2] in msg, msg))
    rc, msg = run_main(["--check", "--mlp", q["ri"], "--ridge-input", q["ri"], "--ridge-mind", q["rm"],
                        "--idw", q["idw"]])
    res.append(("a ridge run given as --mlp", rc != 0 and "not the mlp run" in msg, msg))
    prev = tmp / "out2" / "20260101-000000-heldout-eval-aaaaaa" / "artifacts"
    prev.mkdir(parents=True); (prev / "report.txt").write_text("x")
    rc, msg = run_main(["--final", "--mlp", q["mlp"], "--ridge-input", q["ri"], "--ridge-mind", q["rm"],
                        "--idw", q["idw"], "--out-root", tmp / "out2"])
    res.append(("a second --final without --rerun-reason", rc != 0 and "D9 runs it once" in msg, msg))
    ok("L2 refuses: " + "; ".join(r[0] for r in res), all(r[1] for r in res),
       "\n".join(f"{r[0]}: {r[2]}" for r in res if not r[1]))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="heldout_test_"))
    try:
        fit_predict_tests()
        scoring_tests()
        selection_tests(tmp)
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
