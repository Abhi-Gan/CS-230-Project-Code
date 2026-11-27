#!/usr/bin/env python3
"""
test_transfer.py -- offline tests for the held-out-family analysis (D17) that need no
TensorFlow: target_variants.holdout_weights, and transfer_report.py's rule for the
comparison width, its reading rule, its Spearman statistics, every number it reports
(against a hand computation on hand-made run artifacts) and every refusal. The end-to-end
runs (run_mlp.py --holdout-family on a synthetic repo, the invariance of the embedding to
the held-out family's values, transfer_report.py on real runs) are in test_mlp.py.

Run from anywhere (a few seconds): python src/modeling/test_transfer.py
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
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import target_variants as TV  # noqa: E402
import transfer_report as T  # noqa: E402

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


# ---------------------------------------------------------------------------------------
def unit_tests():
    u = np.array([1.0, 1.0, 0.0, 1.0, 0.5, 0.0])
    fam = np.array(["dem", "dem", "dem", "econ", "hous", "hous"])
    w, held = TV.holdout_weights(u, fam, "dem")
    ok("T1 holdout_weights zeroes exactly the family's targets and leaves every other weight "
       "(a fractional one included) as it was; the input isn't modified",
       list(w) == [0, 0, 0, 1, 0.5, 0] and list(held) == [True, True, True, False, False, False]
       and w.dtype == np.float32 and list(u) == [1, 1, 0, 1, 0.5, 0], (w, held))
    ok("T1b holdout_weights refuses an unknown family, a family with no positive weight (it "
       "would change nothing), and a result with no positive weight left",
       raises(lambda: TV.holdout_weights(u, fam, "transport"), TV.VariantError, "matches no loaded")
       and raises(lambda: TV.holdout_weights(np.array([1, 1, 0.0]), np.array(["a", "a", "b"]), "b"),
                  TV.VariantError, "would change nothing")
       and raises(lambda: TV.holdout_weights(np.array([1, 1, 0.0]), np.array(["a", "a", "b"]), "a"),
                  TV.VariantError, "leaves no target"))

    lad = [1, 2, 4, 8, 16, 32, 64, 128]
    ok("T2 comparison width: the widest ladder prefix no wider than every rotation's training-"
       "target count (pruned design 71/118/111 -> 64; the smallest count rules: 3 and 200 -> "
       "2; a count equal to a ladder width keeps it; 200 -> 128); refuses a count below the "
       "ladder",
       T.comparison_width(lad, {"dem": 71, "econ": 118, "hous": 111}) == 64
       and T.comparison_width(lad, {"a": 3, "b": 200}) == 2
       and T.comparison_width(lad, {"a": 64}) == 64 and T.comparison_width(lad, {"a": 200}) == 128
       and T.comparison_width(lad, {"a": 1}) == 1
       and raises(lambda: T.comparison_width([2, 4], {"a": 1}), T.TransferError, "no ladder width"))

    ok("T3 reading rule (D17): > +1 paired SE beats ridge, < -1 SE falls short, within +-1 SE "
       "(boundary included) matches, no SE undetermined",
       T.reading(0.011, 0.01) == "beats ridge" and T.reading(-0.011, 0.01) == "falls short of ridge"
       and T.reading(0.01, 0.01) == "matches ridge" and T.reading(-0.01, 0.01) == "matches ridge"
       and T.reading(0.0, 0.0) == "matches ridge"
       and T.reading(0.5, float("nan")).startswith("undetermined"))

    rng = np.random.default_rng(0)
    n = 300
    A = rng.standard_normal((n, 4)); B = rng.standard_normal((n, 3))
    A[:, 1] = np.round(A[:, 0] + 0.5 * rng.standard_normal(n))       # ties
    B[:, 0] = A[:, 0] ** 3 + 0.1 * rng.standard_normal(n)              # monotone in A0
    A[rng.uniform(size=n) < 0.2, 2] = np.nan                           # three missing patterns
    B[rng.uniform(size=n) < 0.3, 1] = np.nan
    A[:50, 3] = np.nan
    B[:, 2] = 1.0                                                      # constant
    got = T.spearman_matrix(A, B)
    want = np.full((4, 3), np.nan)
    for i in range(4):
        for j in range(2):
            m = np.isfinite(A[:, i]) & np.isfinite(B[:, j])
            want[i, j] = spearmanr(A[m, i], B[m, j]).statistic
    ok("T4 spearman_matrix: every pair over exactly the rows both observe, ranks recomputed "
       "there (ties averaged), equal to scipy pair by pair; NaN against a constant column",
       np.allclose(got[:, :2], want[:, :2], atol=1e-12) and np.isnan(got[:, 2]).all()
       and got[0, 0] > 0.9, np.abs(got[:, :2] - want[:, :2]).max())

    x = np.arange(30.0); y = x + rng.standard_normal(30)
    tables = np.repeat([f"T{k}" for k in range(10)], 3)
    r1 = T.table_bootstrap(x, y, tables, 500, seed=3)
    r2 = T.table_bootstrap(x, y, tables, 500, seed=3)
    one = T.table_bootstrap(x, y, np.repeat("T0", 30), 500, seed=3)
    few = T.table_bootstrap(x[:2], y[:2], tables[:2], 500, seed=3)
    # the procedure itself, written out: draw whole tables with replacement, pool their cells
    rng_ = np.random.default_rng(3)
    uniq = np.unique(tables)
    ref = [spearmanr(x[i], y[i]).statistic for i in
           (np.concatenate([np.flatnonzero(tables == t) for t in rng_.choice(uniq, size=len(uniq))])
            for _ in range(500))]
    ok("T5 table bootstrap: the point estimate is scipy's Spearman; reproducible by seed; the "
       "interval is exactly the 2.5/97.5 percentiles of resampling whole tables (a reference "
       "loop); a strong relation's interval lies in (0.5, 1]; one table gives no interval; "
       "fewer than 3 targets give no estimate",
       np.isclose(r1[0], spearmanr(x, y).statistic) and r1 == r2 and 0.5 < r1[1] <= r1[0] <= r1[2] <= 1
       and np.allclose(r1[1:3], np.percentile(ref, [2.5, 97.5])) and r1[3] == 500
       and np.isnan(one[1]) and one[3] == 0 and np.isnan(few[0]), (r1, one, few))


# ---------------------------------------------------------------------------------------
# hand-made run artifacts: K = 3 folds, probe widths 1, 2, 4, one alpha (so the held-out
# selection is the identity and every number has a closed form), 5 targets:
#   A_1, A_2 (family A), B_1 (family B), C_1 (family C), A_SUB (family A, evaluation-only)
# --all trains A_1, A_2, B_1, C_1 (4 targets); --holdout A zeroes A_1, A_2 (2 left).
IDS = ["A_1", "A_2", "B_1", "C_1", "A_SUB"]
FAM = ["A", "A", "B", "C", "A"]
EO = np.array([False, False, False, False, True])
K, WIDTHS = 3, np.array([1, 2, 4])
SETTINGS = {"width": 10, "gamma": 1.0, "hidden": [8], "dim": 4, "ladder": [1, 2, 4],
            "dropout": 0.1, "lr": 0.001, "seed": 0, "full_info": False}
PROV = {"split": {"path": "x", "sha256": "split-sha"}, "tracts": "t", "variables": "v",
        "cache": "c", "weights": "uniform",
        "sha256": {"tracts": "tr-sha", "variables": "va-sha", "cache": "cache-sha"}}


def sse_sst(seed):
    rng = np.random.default_rng(seed)
    SST = rng.uniform(5, 10, (K, len(IDS)))
    frac = rng.uniform(0.3, 0.95, (K, len(WIDTHS), 1, len(IDS)))
    return SST[:, None, None, :] * frac, SST


def write_mlp(root: Path, name, seed, holdout=None, settings=None, lw=None, n_loss=None,
              partial=False, n_zeroed=None, prov=None):
    a = root / name / "artifacts"; a.mkdir(parents=True)
    SSE, SST = sse_sst(seed)
    s = dict(settings or SETTINGS)
    if holdout:
        s["holdout_family"] = holdout
    if lw is None:
        lw = np.array([0.0 if (holdout and f == holdout) or e else 1.0 for f, e in zip(FAM, EO)])
    np.savez(a / "scores.npz", SSE=SSE, SST=SST, widths=WIDTHS, alphas=np.array([1.0]),
             target_ids=np.array(IDS), eval_only=EO, headline=np.array([False, False, True, False, True]),
             weights=np.where(EO, 0.0, 0.25), loss_weights=lw, folds=np.arange(30) % K,
             run_folds=np.arange(K - 1 if partial else K))
    zeroed = sum(1 for f, e in zip(FAM, EO) if holdout and f == holdout and not e)
    info = {"settings": s, "train_targets": "pruned", "report_weights": "uniform",
            "n_targets_in_loss": n_loss if n_loss is not None else 4 - zeroed,
            "holdout_family": holdout,
            "holdout": ({"family": holdout, "n_zeroed": zeroed if n_zeroed is None else n_zeroed}
                        if holdout else None),
            "target_analysis": {"targets_csv_sha256": "ta-sha"}, "data": prov or PROV,
            "command": ["run_mlp.py"]}
    (a / "run_info.json").write_text(json.dumps(info))
    pd.DataFrame({"variable_id": IDS, "table": ["TA", "TA", "TB", "TC", "TA"], "family": FAM}
                 ).to_csv(a / "per_target.csv", index=False)
    return a.parent


def write_ridge(root: Path, name, seed, config=(10, 1.0), cache="cache-sha", fold_buffer=True,
                configs=None):
    a = root / name / "artifacts"; a.mkdir(parents=True)
    SSE, SST = sse_sst(seed)
    extra = {"configs": np.array(configs)} if configs else {"config": np.array(config)}
    if configs:
        SSE = np.repeat(SSE[:, :1], len(configs), axis=1)
    else:
        SSE = SSE[:, :1]
    np.savez(a / "scores.npz", SSE=SSE, SST=SST, alphas=np.array([1.0]), target_ids=np.array(IDS),
             eval_only=EO, headline=np.array([False, False, True, False, True]),
             weights=np.where(EO, 0.0, 0.25), folds=np.arange(30) % K, **extra)
    prov = json.loads(json.dumps(PROV)); prov["sha256"]["cache"] = cache
    (a / "run_info.json").write_text(json.dumps({"fold_buffer": fold_buffer, "data": prov,
                                                 "target_analysis": {"targets_csv_sha256": "ta-sha"}}))
    return a.parent


def pooled(sse, sst):   # (K, V) -> per-target pooled R^2
    return 1 - sse.sum(0) / sst.sum(0)


def jack(per_fold_fn):  # jackknife SE of a statistic of the kept folds
    th = np.array([per_fold_fn(np.arange(K) != g) for g in range(K)])
    return np.sqrt((K - 1) / K * ((th - th.mean()) ** 2).sum())


def run_main(argv):
    try:
        with contextlib.redirect_stdout(io.StringIO()):     # the report; read from its file
            T.main([str(x) for x in argv])
        return 0, ""
    except SystemExit as e:
        return 1, str(e.code)


def artifact_tests(tmp: Path):
    al = write_mlp(tmp, "all", seed=1)
    hA = write_mlp(tmp, "hoA", seed=2, holdout="A")
    hB = write_mlp(tmp, "hoB", seed=3, holdout="B")
    rg = write_ridge(tmp, "ridge", seed=4)
    out = tmp / "out"
    rc, msg = run_main(["--all", al, "--holdout", hA, "--holdout", hB, "--ridge", rg,
                        "--no-correlation", "--out-root", out])
    arts = sorted(out.glob("*-transfer-*/artifacts"))
    good = rc == 0 and len(arts) == 1
    detail = msg
    if good:
        a = arts[0]
        S = pd.read_csv(a / "transfer_summary.csv").set_index("family")
        Cv = pd.read_csv(a / "transfer_curves.csv")
        P = pd.read_csv(a / "transfer_per_target.csv").set_index("variable_id")
        info = json.loads((a / "run_info.json").read_text())
        rep = (a / "report.txt").read_text()
        # hand computation. m*: rotations train 2 (A out) and 3 (B out) targets -> m* = 2
        sA, tA = sse_sst(2); s0, t0 = sse_sst(1); sR, tR = sse_sst(4)
        i2 = 1                                           # width 2
        cols = [0, 1]                                    # A_1, A_2 (not the subtotal)
        ho = lambda k: pooled(sA[k][:, i2, 0], tA[k])[cols].mean()   # noqa: E731
        alv = lambda k: pooled(s0[k][:, i2, 0], t0[k])[cols].mean()  # noqa: E731
        rgv = lambda k: pooled(sR[k][:, 0, 0], tR[k])[cols].mean()   # noqa: E731
        allk = np.ones(K, bool)
        want = {"r2_heldout": ho(allk), "r2_all_families": alv(allk), "r2_ridge": rgv(allk),
                "heldout_minus_ridge": ho(allk) - rgv(allk),
                "paired_se_vs_ridge": jack(lambda k: ho(k) - rgv(k)),
                "heldout_minus_all": ho(allk) - alv(allk),
                "paired_se_vs_all": jack(lambda k: ho(k) - alv(k)), "se_heldout": jack(ho)}
        got = {k: S.loc["A", k] for k in want}
        trained = [2, 3]                                 # B_1, C_1 still trained when A is out
        tho = pooled(sA[allk][:, i2, 0], tA)[trained].mean()
        tal = pooled(s0[allk][:, i2, 0], t0)[trained].mean()
        curve4 = Cv[(Cv.family == "A") & (Cv.m == 4)].iloc[0]
        good = (info["m_star"] == 2 and int(S.loc["A", "m_star"]) == 2
                and all(np.isclose(got[k], want[k], atol=1e-12) for k in want)
                and np.isclose(S.loc["A", "retained"], ho(allk) / alv(allk))
                and S.loc["A", "reading"] == T.reading(want["heldout_minus_ridge"],
                                                       want["paired_se_vs_ridge"])
                and np.isclose(S.loc["A", "trained_families_heldout_run"], tho)
                and np.isclose(S.loc["A", "trained_families_all_run"], tal)
                and np.isclose(curve4["heldout"], pooled(sA[:, 2, 0], tA)[cols].mean())
                and set(P.index) == {"A_1", "A_2", "B_1"} and P.loc["A_1", "family"] == "A"
                and np.isclose(P.loc["A_2", "r2_heldout"], pooled(sA[:, i2, 0], tA)[1])
                and np.isclose(P.loc["B_1", "r2_ridge"], pooled(sR[:, 0, 0], tR)[2])
                and "A_SUB" in rep and "evaluation-only subtotal" in rep
                and "PROVISIONAL" in rep and info["provisional"] == ["C"]
                and (a / "transfer.svg").read_text().startswith("<svg"))
        detail = {k: (got[k], want[k]) for k in want}
    ok("A1 every reported number equals a hand computation on hand-made artifacts: means and "
       "jackknife SEs, paired differences and their SEs, retention, the reading, the trained "
       "families' cost, a curve point and per-target R^2; m* = 2 from rotations training 2 and "
       "3 targets; the evaluation-only subtotal listed as a headline only; PROVISIONAL with "
       "family C missing", good, detail)

    def refused(name, text, **kw):
        base = dict(all=al, holdout=[hA, hB], ridge=rg)
        base.update(kw)
        argv = ["--all", base["all"], "--ridge", base["ridge"], "--no-correlation",
                "--out-root", tmp / "out_refused"]
        for h in base["holdout"]:
            argv += ["--holdout", h]
        rc_, msg_ = run_main(argv)
        return rc_ != 0 and text in msg_, msg_

    cases = [
        ("--all holds a family out", "it must train every family", dict(all=hA, holdout=[hB])),
        ("a rotation without --holdout-family", "holds no family out", dict(holdout=[al])),
        ("the same family twice", "more than one --holdout",
         dict(holdout=[hA, write_mlp(tmp, "hoA2", seed=5, holdout="A")])),
        ("different settings", "differs from --all",
         dict(holdout=[write_mlp(tmp, "hoLR", seed=2, holdout="A", settings=dict(SETTINGS, lr=0.01))])),
        ("loss weights changed outside the family", "differ from --all's outside family A",
         dict(holdout=[write_mlp(tmp, "hoLW", seed=2, holdout="A",
                                 lw=np.array([0, 0, 0.5, 1, 0.0]))])),
        ("a held-out target still trained", "nonzero loss weight",
         dict(holdout=[write_mlp(tmp, "hoNZ", seed=2, holdout="A", lw=np.array([1, 0, 1, 1, 0.0]))])),
        ("a training-target count that doesn't add up", "the rotation zeroed",
         dict(holdout=[write_mlp(tmp, "hoNL", seed=2, holdout="A", n_loss=3)])),
        ("a partial rotation", "partial run", dict(holdout=[write_mlp(tmp, "hoP", seed=2, holdout="A",
                                                                      partial=True)])),
        ("ridge on another input cache", "input cache",
         dict(ridge=write_ridge(tmp, "rgC", seed=4, cache="other-sha"))),
        ("ridge at another input width", "no configuration at the MLP's input",
         dict(ridge=write_ridge(tmp, "rgW", seed=4, config=(8, 1.0)))),
        ("ridge without the fold buffer", "fold_buffer is off",
         dict(ridge=write_ridge(tmp, "rgB", seed=4, fold_buffer=False))),
        ("an MLP run given as ridge", "not a ridge run", dict(ridge=al)),
        ("a ridge run given as a rotation", "is a ridge run", dict(holdout=[rg])),
    ]
    res = [(c, *refused(c, t, **kw)) for c, t, kw in cases]
    ok("A2 refuses: " + "; ".join(c for c, _, _ in res), all(r for _, r, _ in res),
       "\n".join(f"{c}: {m}" for c, r, m in res if not r))

    rc, msg = run_main(["--all", al, "--holdout", hA, "--ridge",
                        write_ridge(tmp, "rgMulti", seed=4, configs=[(4, 1.0), (10, 1.0), (10, 3.0)]),
                        "--no-correlation", "--out-root", tmp / "out_multi"])
    arts = sorted((tmp / "out_multi").glob("*/artifacts"))
    ok("A3 a chunked-ridge run (several configurations) is read at the MLP's width and gamma "
       "(w10 g1 of w4 g1, w10 g1, w10 g3)", rc == 0 and len(arts) == 1
       and json.loads((arts[0] / "run_info.json").read_text())["ridge_config"] == [10, 1.0], msg)


def data_path_tests(tmp: Path):
    a, b = tmp / "a.txt", tmp / "b.txt"
    b.write_text("x")
    ok("T6 first_existing: the first recorded path that exists here, skipping missing and "
       "empty ones; the default when none does",
       T.first_existing([None, "", str(a), str(b)], tmp / "d") == b
       and T.first_existing([str(a), None], tmp / "d") == tmp / "d")

    # --all recorded another machine's paths; the rotation recorded local files that exist
    # but aren't valid data (no BUILD_INFO.txt next to the tract file): the step must refuse
    # cleanly, naming the rotation's files (the ones it preferred), not crash
    loc = tmp / "local"; loc.mkdir()
    for f in ("split.parquet", "tracts.parquet", "variables.csv", "cache.npz"):
        (loc / f).write_text("")
    far = json.loads(json.dumps(PROV))
    far.update(tracts="/Users/someone/else/tracts.parquet", variables="/Users/someone/v.csv",
               cache="/Users/someone/c.npz", split={"path": "/Users/someone/s.parquet",
                                                    "sha256": "split-sha"})
    near = json.loads(json.dumps(PROV))
    near.update(tracts=str(loc / "tracts.parquet"), variables=str(loc / "variables.csv"),
                cache=str(loc / "cache.npz"), split={"path": str(loc / "split.parquet"),
                                                     "sha256": "split-sha"})
    al = write_mlp(tmp, "all_far", seed=1, prov=far)
    hA = write_mlp(tmp, "hoA_near", seed=2, holdout="A", prov=near)
    rg = write_ridge(tmp, "ridge_p", seed=4)
    rc, msg = run_main(["--all", al, "--holdout", hA, "--ridge", rg, "--out-root", tmp / "o"])
    ok("A4 the per-variable step reads the files the rotations recorded (they exist here; "
       "--all's are another machine's) and refuses unloadable data with a clear message "
       "instead of a traceback",
       rc != 0 and "couldn't load the data" in msg and str(loc / "tracts.parquet") in msg
       and "/Users/someone" not in msg and "--no-correlation" in msg, msg)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="transfer_test_"))
    try:
        unit_tests()
        artifact_tests(tmp)
        data_path_tests(tmp)
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
