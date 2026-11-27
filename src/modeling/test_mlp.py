#!/usr/bin/env python3
"""
test_mlp.py -- offline tests for mlp.py and run_mlp.py (needs TensorFlow, as in
requirements.txt).

Checks the loss against a hand computation, that each head sees only its prefix, the
per-fold input and target transforms, the explicit fitting and early-stopping rows,
that training never reads a row it shouldn't (those rows are NaN, so any use would
poison the loss), that a target with loss weight 0 has no influence on the embedding (the
pruned variant), that the model learns a known signal, and run_mlp.py end to end on a
small synthetic repo (dry run, full run, partial run, outputs that recompute, the inner
set made of whole PUMAs, the training-target variants and their refusals,
compare_runs.py on two real runs), the full-information model (D3) and its scoring, and
run_mlp.py --full-info plus ceiling_check.py end to end, and the held-out-family rotations
(D17: run_mlp.py --holdout-family, the embedding's invariance to the held-out family's
values, transfer_report.py on real runs, and the other tools' refusals to mix them).

Run from anywhere (four or five minutes on a laptop CPU): python src/modeling/test_mlp.py
Exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mlp as M  # noqa: E402
import ridge_cp as R  # noqa: E402
import run_mlp as RM  # noqa: E402
import ceiling_check as CC  # noqa: E402
import capacity_sweep as CS  # noqa: E402
import reliability_ceiling as RC  # noqa: E402

RESULTS, NAMES = [], []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond)); NAMES.append(name.split()[0])
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail) != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2500:])


def signal_data(n=2400, d=256, V=6, n_pumas=12, seed=0):
    """Inputs with a learnable signal: targets are smooth functions of a few inputs."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float16)
    x = X.astype(np.float64)
    Y = np.column_stack([np.tanh(x[:, 0] + 0.5 * x[:, 1]), x[:, 2] - x[:, 3], x[:, 4] ** 2,
                         np.sin(x[:, 5]), x[:, 0] * x[:, 6], x[:, 7]])[:, :V]
    Y = Y + 0.1 * rng.standard_normal(Y.shape)
    Y[rng.uniform(size=n) < 0.05, 1] = np.nan                 # a missing pattern
    pumas = np.array([f"{s:02d}" for s in rng.integers(1, n_pumas + 1, n)])
    return X, Y, pumas


def fit_stop(rows, pumas, frac=0.15):
    """A stand-in for the split file's fit / stop roles: whole PUMAs (the first few, in
    order) until about frac of the rows are early-stopping rows."""
    uniq = np.unique(pumas[rows])
    chosen, n = [], 0
    for q in uniq[:-1]:
        chosen.append(q); n += int((pumas[rows] == q).sum())
        if n >= frac * len(rows):
            break
    stop = np.isin(pumas[rows], chosen)
    return rows[~stop], rows[stop]


def unit_tests():
    import tensorflow as tf
    rng = np.random.default_rng(1)
    preds = [rng.standard_normal((5, 3)).astype(np.float32) for _ in range(2)]
    y = rng.standard_normal((5, 3)).astype(np.float32)
    mask = (rng.uniform(size=(5, 3)) > 0.3).astype(np.float32)
    u = np.array([0.5, 0.3, 0.2], np.float32)
    got = float(M.matryoshka_loss([tf.constant(p) for p in preds], tf.constant(y * mask),
                                  tf.constant(mask), tf.constant(u)).numpy())
    wm = mask * u
    want = sum(((wm * (p - y * mask) ** 2).sum() / wm.sum()) for p in preds)
    ok("U1 loss = sum over heads of masked, weighted MSE (hand computation)",
       np.isclose(got, want, rtol=1e-5), (got, want))

    model = M.MatryoshkaMLP(n_targets=4, hidden=(16,), dim=8, ladder=(1, 2, 4, 8), dropout=0.0)
    model(np.zeros((1, 10), np.float32))
    shapes = [tuple(h.kernel.shape) for h in model.heads]
    x = rng.standard_normal((3, 10)).astype(np.float32)
    z, outs = model(x)
    z = z.numpy()
    z_mod = z.copy(); z_mod[:, 2:] += 100.0                  # change dims beyond m = 2
    head2 = model.heads[1]
    ok("U2 head m reads only the first m embedding dims (kernel shapes and a perturbation)",
       shapes == [(1, 4), (2, 4), (4, 4), (8, 4)]
       and np.allclose(head2(z[:, :2]).numpy(), head2(z_mod[:, :2]).numpy())
       and np.allclose(outs[1].numpy(), head2(z[:, :2]).numpy(), atol=1e-5))

    X = rng.standard_normal((50, 128)).astype(np.float16)
    X[:, 5] = 2.0
    rows = np.arange(30)
    mu, mult = M.input_transform(X, rows, 128, 10.0, R.chunk_scale)
    xr = X[rows].astype(np.float64)
    sd = xr.std(0); sd[5] = 1.0
    ok("U3 input transform: training rows only, constant input SD 1, chunk j x gamma^(-j/2)",
       np.allclose(mu, xr.mean(0), atol=1e-6)
       and np.allclose(mult, R.chunk_scale(128, 10.0) / sd, rtol=1e-5)
       and np.isclose(mult[100] / (1 / sd[100]), 10 ** -0.5))  # chunk 1 = dims 64-127

    Yt = rng.standard_normal((40, 3)); Yt[:5, 0] = np.nan; Yt[:, 2] = 7.0
    m_, s_ = M.target_transform(Yt, np.arange(40))
    ok("U4 target transform ignores missing values; a constant target gets SD 1",
       np.isclose(m_[0], np.nanmean(Yt[:, 0])) and np.isclose(s_[0], np.nanstd(Yt[:, 0]))
       and s_[2] == 1.0)

    # (the early-stopping split now lives in the split file: build_splits.py, tested by
    # src/data_retrieval/test_splits.py)

    print("U6b ... synthetic signal: training a small model on 4 folds (~1 min)", flush=True)
    Xs, Ys, pumas = signal_data()
    uniq = np.unique(pumas)
    fold_of_puma = {s: i % 4 for i, s in enumerate(uniq)}
    folds = np.array([fold_of_puma[s] for s in pumas])
    rows = np.arange(len(Xs))
    u = np.ones(Ys.shape[1]) / Ys.shape[1]
    kw = dict(width=256, gamma=1.0, scale_fn=R.chunk_scale, hidden=(64,), dim=8,
              ladder=(1, 2, 4, 8), dropout=0.0, lr=3e-3, weight_decay=1e-4, batch_size=128,
              max_epochs=40, patience=6, seed=0, log=lambda *_: None)
    Xpoison = Xs.copy()
    tr0 = rows[folds != 0]
    Xpoison[folds == 0] = np.nan                         # validation fold: must never be read
    fit0, stop0 = fit_stop(tr0, pumas)
    model, trf, hist = M.train_fold(Xpoison, Ys, u, fit0, stop0, **kw)
    losses = [h["train_loss"] for h in hist] + [h["inner_loss"] for h in hist]
    ok("U7 training never reads rows outside its fitting and early-stopping rows (the others "
       "are NaN; losses stay finite)",
       all(np.isfinite(losses)) and trf["n_fit"] == len(fit0) and trf["n_stop"] == len(stop0))
    ok("U8 early stopping on the given rows: their loss falls, the best epoch is restored",
       hist[-1]["epoch"] >= trf["best_epoch"] and trf["best_inner_loss"] < hist[0]["inner_loss"])
    refusals = []
    for f_, s_ in ((fit0, stop0[:0]), (fit0, np.concatenate([stop0, fit0[:3]]))):
        try:
            M.train_fold(Xs, Ys, u, f_, s_, **dict(kw, max_epochs=1)); refusals.append(False)
        except ValueError:
            refusals.append(True)
    ok("U8b train_fold refuses an empty early-stopping set, and fitting rows that are also "
       "early-stopping rows", all(refusals), refusals)

    # U9: a regime where an MLP clearly beats a linear model (64 inputs, enough rows per
    # input): the nonlinear targets (x4^2, x0*x6) are learnable only by the MLP. With 256
    # inputs and ~1,500 rows the MLP overfits instead (checked while writing this test).
    X9, Y9, pumas9 = signal_data(d=64)
    f9 = np.array([fold_of_puma[s] for s in pumas9])
    kw9 = dict(kw, width=64, hidden=(128,), lr=1e-3, max_epochs=120, patience=15)
    SSE = np.full((4, 4, len(R.ALPHAS), Y9.shape[1]), np.nan); SST = np.full((4, Y9.shape[1]), np.nan)
    for f in range(4):
        tr = rows[f9 != f]
        mdl, t_, _ = M.train_fold(X9, Y9, u, *fit_stop(tr, pumas9), **kw9)
        Z = M.embed(mdl, X9, rows, t_)
        cv = R.cross_validate(Z, Y9, rows, f9, [(1, 1.0), (2, 1.0), (4, 1.0), (8, 1.0)],
                              plain=True, only_fold=f, log=lambda *_: None)
        SSE[f], SST[f] = cv["sse"][f], cv["sst"][f]
    sel = R.select(SSE, SST)
    r2_8 = sel["r2_heldout_fold"][3]
    lin = R.cross_validate(X9, Y9, rows, f9, [(64, 1.0)], log=lambda *_: None)
    lin8 = R.select(lin["sse"], lin["sst"])["r2_heldout_fold"][0]
    ok(f"U9 the model learns a known signal, nonlinear parts included: probe R^2 at m=8 "
       f"{R.weighted_mean(r2_8, u):.2f}; x4^2 {r2_8[2]:.2f} and x0*x6 {r2_8[4]:.2f} (> 0.5; "
       f"ridge on the inputs: {lin8[2]:.2f}, {lin8[4]:.2f}); m=8 beats m=1",
       r2_8[2] > 0.5 and r2_8[4] > 0.5 and lin8[2] < 0.1 and lin8[4] < 0.1
       and R.weighted_mean(r2_8, u) > R.weighted_mean(sel["r2_heldout_fold"][0], u))
    # U11: a target with loss weight 0 (the pruned variant) must not shape the embedding:
    # replacing its values with noise leaves every embedding coordinate unchanged.
    u0 = np.ones(Ys.shape[1]); u0[2] = 0.0
    Yn = Ys.copy(); Yn[:, 2] = np.random.default_rng(5).standard_normal(len(Yn)) * 50
    kw11 = dict(kw, max_epochs=4, patience=10)
    m_a, t_a, _ = M.train_fold(Xs, Ys, u0, fit0, stop0, **kw11)
    m_b, t_b, _ = M.train_fold(Xs, Yn, u0, fit0, stop0, **kw11)
    m_c, t_c, _ = M.train_fold(Xs, Yn, np.ones(Ys.shape[1]), fit0, stop0, **kw11)
    za, zb, zc = (M.embed(m, Xs, rows, t) for m, t in ((m_a, t_a), (m_b, t_b), (m_c, t_c)))
    ok("U11 a target with loss weight 0 has no influence: noise in it leaves the embedding "
       "unchanged (and with weight 1 the same noise does change it)",
       np.allclose(za, zb, atol=1e-6) and not np.allclose(za, zc, atol=1e-3),
       (np.abs(za - zb).max(), np.abs(za - zc).max()))

    # U12-U14: the full-information model (D3), its predictions and their scoring
    P = rng.standard_normal((6, 3)); Yh = rng.standard_normal((6, 3))
    Yh[0, 0] = np.nan; Yh[:, 1] = 4.0; Yh[1:, 2] = np.nan
    sse, sst, n = M.score_predictions(P, Yh)
    o = np.isfinite(Yh[:, 0])
    ok("U12 score_predictions: SSE and SST over the observed rows (SST around their own "
       "mean), SST 0 for a constant target, NaN with < 2 observed rows",
       np.isclose(sse[0], ((P[o, 0] - Yh[o, 0]) ** 2).sum())
       and np.isclose(sst[0], ((Yh[o, 0] - Yh[o, 0].mean()) ** 2).sum())
       and sst[1] == 0 and np.isnan(sse[2]) and np.isnan(sst[2]) and list(n) == [5, 6, 1])

    fm = M.FullInfoMLP(n_targets=4, hidden=(16, 8), dropout=0.0)
    h, outs = fm(np.zeros((2, 10), np.float32))
    ok("U13 the full-information model has no bottleneck: one head on the last hidden layer "
       "predicting every target",
       len(outs) == 1 and tuple(fm.head.kernel.shape) == (8, 4) and h.shape == (2, 8)
       and not hasattr(fm, "embed"))

    f0 = f9 == 0
    fit9, stop9 = fit_stop(rows[~f0], pumas9)
    mdl, t_, _ = M.train_fold(X9, Y9, u, fit9, stop9, **dict(kw9, full_info=True))
    Pv = M.predict(mdl, X9, rows[f0], t_)
    xin = (X9[rows[f0], :64].astype(np.float32) - t_["mu_x"]) * t_["mult"]
    raw = mdl(xin)[1][0].numpy()
    sse9, sst9, _ = M.score_predictions(Pv, Y9[f0])
    r2f = 1 - sse9 / sst9
    ok(f"U14 the full-information MLP learns the known signal (validation fold 0: x4^2 "
       f"{r2f[2]:.2f}, x0*x6 {r2f[4]:.2f}; ridge, all folds: {lin8[2]:.2f}, {lin8[4]:.2f}); "
       "predict() maps "
       "back to target units",
       t_["full_info"] and r2f[2] > 0.5 and r2f[4] > 0.5
       and np.allclose(Pv, raw * t_["sd_y"] + t_["mu_y"], atol=1e-4))

    c1, b1, e1 = CS.select_1se([0.10, 0.12, 0.125, 0.124], [0.01, 0.01, 0.004, 0.01],
                               [100, 200, 300, 400])
    c2, b2, _ = CS.select_1se([0.10, 0.12, 0.125, 0.124], [0.01, 0.01, 0.006, 0.01],
                              [100, 200, 300, 400])
    c3, _, _ = CS.select_1se([0.12, 0.125, 0.121], [0.01, 0.006, 0.01], [300, 400, 300])
    ok("U15 the 1-SE rule: fewest parameters among those within the best's SE of the best "
       "(ties on size go to the higher metric)",
       (c1, b1, list(e1)) == (2, 2, [False, False, True, True]) and (c2, b2) == (1, 2) and c3 == 2,
       (c1, b1, list(e1), c2, c3))

    mk = lambda m, s, **kw: dict(metric=m, se=s, n_params=1, **kw)  # noqa: E731
    dro = [mk(0.120, 0.004, dropout=0.0), mk(0.125, 0.004, dropout=0.1),
           mk(0.122, 0.004, dropout=0.3), mk(0.110, 0.004, dropout=0.5)]
    lrs = [mk(0.120, 0.01, lr=3e-4), mk(0.125, 0.01, lr=1e-3), mk(0.124, 0.01, lr=3e-3)]
    inp = [mk(0.110, 0.003, width=64, gamma=1.0), mk(0.123, 0.003, width=512, gamma=1.0),
           mk(0.125, 0.003, width=3072, gamma=1.0), mk(0.128, 0.004, width=3072, gamma=3.0),
           mk(0.126, 0.004, width=3072, gamma=10.0), mk(0.120, 0.004, width=3072, gamma=100.0)]
    cd, _, _ = CS.select(dro, "dropout")
    cl, _, _ = CS.select(lrs, "lr")
    ci, bi, gi = CS.select(inp, "input")
    ok("U16 the other rules: the most dropout within 1 SE (0.3); the best learning rate "
       "(1e-3, though 3e-3 is within 1 SE); D6's input rule (truncation winner w512, penalty "
       "winner gamma 10, the higher of the two: gamma 10)",
       cd == 2 and cl == 1 and [g["winner"] for g in gi] == [1, 4] and ci == 4 and bi == 3,
       (cd, cl, ci, bi, [g["winner"] for g in gi]))

    # U17: the reliability ceiling on synthetic tracts with known noise: true values
    # mu ~ N(0, 1), SEs from 0.3 to 1.2 (so E[SE^2] = 0.63), y = mu + noise. The ceiling
    # should be Var(mu) / Var(y) = 1 / 1.63 and the oracle's (predicting mu) pooled R^2
    # the same; dropping 30% of the SEs (imputed) barely moves it; 60% gives no ceiling.
    rng = np.random.default_rng(7)
    n, K = 60000, 5
    mu = rng.normal(size=(n, 2))
    se = rng.uniform(0.3, 1.2, size=(n, 2))
    y = mu + rng.normal(size=(n, 2)) * se
    folds = rng.integers(0, K, n)
    fn = RC.fold_noise(y, se, folds, K)
    c, cov = RC.ceilings(fn)
    sse = np.stack([((y - mu)[folds == f] ** 2).sum(0) for f in range(K)])
    oracle = CC.pooled(sse, fn["sst"], np.ones(K, bool))
    se2 = se.copy()
    se2[rng.uniform(size=n) < 0.3, 0] = np.nan
    se2[rng.uniform(size=n) < 0.6, 1] = np.nan
    c2, cov2 = RC.ceilings(RC.fold_noise(y, se2, folds, K))
    ok("U17 reliability ceiling: matches Var(mu)/Var(y) and the oracle's pooled R^2 on known "
       "noise; missing SEs are imputed (30% missing: same ceiling), and under half coverage "
       "gives none",
       np.allclose(c, 1 / 1.63, atol=0.01) and np.allclose(c, oracle, atol=0.01)
       and abs(c2[0] - c[0]) < 0.01 and np.isnan(c2[1]) and np.isclose(cov2[0], 0.7, atol=0.01),
       (c, oracle, c2, cov2))

    ok("U10 d6_auc is the curve's average height over log2 m (hand computation)",
       np.isclose(RM.d6_auc([1, 2, 4, 8], [0.1, 0.2, 0.4, 0.4], (1, 2, 4, 8)),
                  ((0.1 + 0.2) / 2 + (0.2 + 0.4) / 2 + (0.4 + 0.4) / 2) / 3))


def runner_tests(tmp: Path):
    import test_modeling as TM
    rp = TM.Repo(tmp / "repo")
    code = rp.root / "src" / "modeling"
    code.mkdir(parents=True)
    for f in ("data.py", "ridge_cp.py", "run_ridge_baseline.py", "mlp.py", "run_mlp.py",
              "run_common.py", "target_variants.py", "compare_runs.py", "ceiling_check.py", "compare_inputs.py",
              "capacity_sweep.py", "run_tuning_sweep.py", "reliability_ceiling.py"):
        shutil.copy(HERE / f, code / f)
    # a headline subtotal that isn't a training target: scored, never trained on (D15)
    v = pd.read_csv(rp.acs / "variables.csv")
    v["is_headline"] = v["variable_id"].eq("M_001")
    v = pd.concat([v, pd.DataFrame([dict(variable_id="T1_SUB", table="T1", family="demographics",
                                         kind="rate", transform="rate", is_target=False,
                                         is_headline=True)])], ignore_index=True)
    v.to_csv(rp.acs / "variables.csv", index=False)
    t = pd.read_parquet(rp.acs / "acs_tracts_filtered.parquet")
    t["T1_SUB"] = t["T1_002"] * 0.5
    t.to_parquet(rp.acs / "acs_tracts_filtered.parquet", index=False)
    split_path = TM.write_split(rp, rp.root / "split.parquet")
    ta = TM.write_analysis(rp, split_path)              # T2_002 pruned; main design pruned
    runs = rp.root / "data" / "runs"
    base = ["--split-file", str(split_path), "--width", "256", "--hidden", "32", "--dim", "8",
            "--max-epochs", "3", "--patience", "2", "--batch-size", "64", "--probe-widths", "all"]

    def run(*extra):
        r = subprocess.run([sys.executable, "run_mlp.py", *base, *map(str, extra)], cwd=code,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    rc, log = run("--dry-run")
    ok("E1 --dry-run times training and writes nothing",
       rc == 0 and "per epoch here" in log and "nothing written" in log and not runs.exists(), log)

    rc, log = run()
    arts = sorted(runs.glob("*-mlp-split-w256g1-pruned-*/artifacts")) if runs.exists() else []
    good = rc == 0 and len(arts) == 1
    if good:
        a = arts[0]
        sc = np.load(a / "scores.npz")
        sel = R.select(sc["SSE"], sc["SST"])
        summ = pd.read_csv(a / "summary.csv")
        info = json.loads((a / "run_info.json").read_text())
        ck = sorted(p.name for p in (a.parent / "checkpoints").iterdir())
        good = (list(summ["m"]) == list(range(1, 9))
                and np.allclose(summ["r2_heldout_fold_selection"],
                                [R.weighted_mean(sel["r2_heldout_fold"][i], sc["weights"])
                                 for i in range(8)], equal_nan=True)
                and "D6 metric" in (a / "report.txt").read_text()
                and info["data"]["split"]["source"] == "file" and not info["partial"]
                and len(ck) == 2 * len(info["folds_run"])
                and len(pd.read_csv(a / "training_log.csv")) >= len(info["folds_run"]))
    ok("E2 a full run (the main design by default) writes artifacts and checkpoints; summary "
       "recomputes from scores.npz", good, log)
    if good:
        tid = list(sc["target_ids"])
        eo = dict(zip(tid, sc["eval_only"]))
        lw = dict(zip(tid, sc["loss_weights"]))
        ok("E2b main design = pruned (from the analysis): the pruned target is neither trained "
           "nor scored; the headline subtotal is scored, never trained (loss weight 0); report "
           "weights are uniform over the scored training targets and 0 for the subtotal",
           info["train_targets"] == "pruned" and info["train_targets_requested"] == "main"
           and "T2_002" not in tid and set(tid) == {"T1_002", "T1_003", "M_001", "pop_density", "T1_SUB"}
           and eo["T1_SUB"] and lw["T1_SUB"] == 0 and all(lw[x] == 1 for x in tid if not eo[x])
           and info["n_targets_in_loss"] == 4
           and np.allclose(sc["weights"][~sc["eval_only"]], 0.25) and sc["weights"][tid.index("T1_SUB")] == 0
           and "headline" in (a / "report.txt").read_text(), (tid, info["train_targets"]))
        sp = pd.read_parquet(split_path)
        roles_ok = True
        for fi in info["folds"]:
            c = sp[f"fold{fi['fold']}"]
            roles_ok &= (fi["n_fit"] == int((c == "fit").sum()) and fi["n_stop"] == int((c == "stop").sum())
                         and fi["n_gap"] == int((c == "gap").sum()))
        ok("E2c each fold fits on exactly the split file's 'fit' tracts and stops early on its "
           "'stop' tracts; 'gap' tracts are counted, never used", roles_ok, info["folds"])

    rc, log = run("--folds", "0")
    part = sorted(runs.glob("*-mlp-split-w256g1-pruned-*/artifacts"))
    newest = [a for a in part if a not in arts]
    ok("E3 a partial run (--folds 0) says PARTIAL and reports all-fold selection",
       rc == 0 and len(newest) == 1 and "[PARTIAL]" in (newest[0] / "report.txt").read_text(), log)

    rc, log = run("--train-targets", "all")
    al = sorted(runs.glob("*-mlp-split-w256g1-all-*/artifacts"))
    good = rc == 0 and len(al) == 1
    if good:
        sa, ia = np.load(al[0] / "scores.npz"), json.loads((al[0] / "run_info.json").read_text())
        good = (list(sa["target_ids"]) == list(sc["target_ids"]) and ia["n_targets_in_loss"] == 5
                and ia["train_targets"] == "all")
    ok("E5 --train-targets all trains on all 5 training targets (the pruned one too) but is "
       "scored on the same evaluation set as the main design", good, log)

    other = rp.root / "other_split.parquet"
    TM.write_split(rp, other, n_held_out=4)
    rc, log = run("--split-file", other)  # last flag wins
    ok("E6 a run is refused when the target analysis was computed on another split",
       rc != 0 and "different split" in log, log)
    old = TM.write_split(rp, rp.root / "split_old.parquet", roles=False)
    TM.write_analysis(rp, old, out=rp.root / "ta_old")
    rc, log = run("--split-file", old, "--target-analysis", rp.root / "ta_old")
    ok("E6b a split without per-fold roles is refused (rebuild it)",
       rc != 0 and "no per-fold roles" in log, log)

    main_run = arts[0].parent if arts else rp.root   # E2's run (the main design)
    rcc = subprocess.run([sys.executable, str(code / "compare_runs.py"), "--main", main_run,
                          "--variant", al[0].parent if al else main_run,
                          "--targets-csv", ta / "targets.csv", "--headline", rp.root / "none.csv"],
                         capture_output=True, text=True)
    ok("E7 compare_runs.py reads two real run_mlp.py runs (main = pruned vs all) and applies "
       "the decision rule on the 4 kept training targets", rcc.returncode == 0
       and "DECISION (decision set" in rcc.stdout and "decision (4)" in rcc.stdout,
       rcc.stdout + rcc.stderr)

    # E8-E9: --full-info and ceiling_check.py
    rc, log = run("--full-info")
    fa = sorted(runs.glob("*-mlpfull-split-w256g1-pruned-*/artifacts"))
    good = rc == 0 and len(fa) == 1
    if good:
        sf = np.load(fa[0] / "scores.npz")
        sl = R.select(sf["SSE"], sf["SST"])
        sm = pd.read_csv(fa[0] / "summary.csv")
        inf = json.loads((fa[0] / "run_info.json").read_text())
        good = (sf["SSE"].shape[1:3] == (1, 1) and bool(sf["full_info"])
                and np.isclose(sm["r2"][0], R.weighted_mean(sl["r2_heldout_fold"][0], sf["weights"]))
                and list(sf["target_ids"]) == list(sc["target_ids"])
                and np.array_equal(sf["folds"], sc["folds"]) and inf["model"] == "full_info"
                and "Full-information MLP" in (fa[0] / "report.txt").read_text()
                and len(list((fa[0].parent / "checkpoints").iterdir())) == 2 * len(inf["folds_run"]))
    ok("E8 --full-info writes a run with the same targets and folds as the Matryoshka run; "
       "summary recomputes from scores.npz", good, log)

    def ridge(*extra):
        r = subprocess.run([sys.executable, "run_ridge_baseline.py", "--split-file", str(split_path),
                            "--widths", "256", "--gammas", "1", *map(str, extra)], cwd=code,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    before = set(runs.glob("*-ridge-*"))
    rr, rlog = ridge()
    rdir = sorted(set(runs.glob("*-ridge-split-*")) - before)
    rr2, rlog2 = ridge("--cv", "random")
    rrand = sorted(set(runs.glob("*-ridge-random-*")) - before)

    def check(*extra):
        r = subprocess.run([sys.executable, str(code / "ceiling_check.py"), *map(str, extra)],
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    good = rr == 0 and len(rdir) == 1 and len(fa) == 1 and bool(arts)
    if good:
        rc, out = check("--ridge", rdir[0], "--full-info", fa[0].parent, "--matryoshka",
                        arts[0].parent)
        good = (rc == 0 and "Paired differences" in out and "full-info MLP - ridge" in out
                and "Matryoshka probe (m = 8)" in out)
        rcs, outs = check("--ridge", fa[0].parent, "--full-info", rdir[0])
        rcr, outr = check("--ridge", rrand[0] if rrand else rdir[0], "--full-info", fa[0].parent)
        good = good and rcs != 0 and "is a ridge run" in outs and rcr != 0 and "--cv split" in outr
        out += outs + outr
    else:
        out = rlog + rlog2
    ok("E9 ceiling_check.py compares ridge, full-info and Matryoshka on the same folds, and "
       "refuses swapped run kinds and a ridge run on random folds", good, out)
    if good:
        K = sf["SSE"].shape[0]
        a = (sl["heldout_sse"][:, 0], sl["heldout_sst"][:, 0])
        d, se, *_ = CC.paired(a, a, np.where(sf["eval_only"], 0.0, sf["weights"]))
        ok("E9b a run compared with itself: difference 0, paired SE 0", d == 0 and se == 0 and K > 1,
           (d, se))

    # E10: compare_inputs.py (D10's switch gate: two runs that differ only in their input)
    if rdir and arts:
        r1 = subprocess.run([sys.executable, str(code / "compare_inputs.py"), "--a", rdir[0],
                             "--b", rdir[0]], capture_output=True, text=True)
        r2 = subprocess.run([sys.executable, str(code / "compare_inputs.py"), "--a", arts[0].parent,
                             "--b", arts[0].parent], capture_output=True, text=True)
        r3 = subprocess.run([sys.executable, str(code / "compare_inputs.py"), "--a", rdir[0],
                             "--b", fa[0].parent if fa else arts[0].parent],
                            capture_output=True, text=True)
        good = (r1.returncode == 0 and "+0.0000" in r1.stdout and "does not pass" in r1.stdout
                and r2.returncode == 0 and "m 8" in r2.stdout and "m 3 " not in r2.stdout
                and r3.returncode != 0 and "compare like with like" in r3.stderr)
        ok("E10 compare_inputs.py: a run against itself gives b - a = 0 and the gate does not "
           "pass (ridge and Matryoshka, ladder widths only); a ridge run against an MLP run is "
           "refused", good, r1.stdout + r1.stderr + r2.stdout + r2.stderr + r3.stderr)
        one = rp.root / "ridge_one" / "artifacts"
        one.mkdir(parents=True)
        shutil.copy(Path(rdir[0]) / "artifacts" / "run_info.json", one / "run_info.json")
        z = dict(np.load(Path(rdir[0]) / "artifacts" / "scores.npz"))
        for k in ("SSE", "R2"):
            z[k] = z[k][:, [0]]
        z["configs"] = z["configs"][[0]]
        np.savez(one / "scores.npz", **z)
        r4 = subprocess.run([sys.executable, str(code / "compare_inputs.py"), "--a", rdir[0],
                             "--b", one.parent], capture_output=True, text=True)
        lab = f"w{int(z['configs'][0][0])} g{z['configs'][0][1]:g}"
        worse = rp.root / "ridge_worse" / "artifacts"
        worse.mkdir(parents=True)
        shutil.copy(Path(rdir[0]) / "artifacts" / "run_info.json", worse / "run_info.json")
        zw = dict(np.load(Path(rdir[0]) / "artifacts" / "scores.npz"))
        zw["SSE"] = zw["SSE"] * 1.2                      # b fits worse on every target
        np.savez(worse / "scores.npz", **zw)
        r5 = subprocess.run([sys.executable, str(code / "compare_inputs.py"), "--a", rdir[0],
                             "--b", worse.parent], capture_output=True, text=True)
        row = [ln.split() for ln in r5.stdout.splitlines() if ln.strip().startswith(lab)]
        good5 = (r5.returncode == 0 and len(row) == 1 and float(row[0][2]) > float(row[0][3])
                 and float(row[0][4]) < 0 and "b is better on 0 of" in r5.stdout
                 and "does not pass" in r5.stdout)
        ok("E10c compare_inputs.py puts each run in its own column: a run with 20% more "
           "error as b scores lower under b, b - a < 0, better on 0 targets", good5,
           r5.stdout + r5.stderr)
        ok("E10b compare_inputs.py compares only the configurations both runs scored (a "
           "one-configuration copy of a ridge run: one row, difference 0)",
           r4.returncode == 0 and r4.stdout.count("+0.0000") >= 2 and f"At {lab}" in r4.stdout,
           r4.stdout + r4.stderr)

    # E11: capacity_sweep.py on three architectures (E2's run is hidden 32)
    before = set(runs.glob("*-mlp-split-*"))
    for h in ("16", "16,16"):
        run("--hidden", h)
    new = sorted(set(runs.glob("*-mlp-split-*")) - before)
    sweep = [str(arts[0].parent)] + [str(d) for d in new] if arts else []
    so = rp.root / "sweep_out"
    r6 = subprocess.run([sys.executable, str(code / "capacity_sweep.py"), *sweep, "--out-dir", so],
                        capture_output=True, text=True)
    good = r6.returncode == 0 and len(new) == 2
    if good:
        cs = pd.read_csv(so / "capacity_sweep.csv")
        infos = {json.loads((Path(r) / "artifacts" / "run_info.json").read_text())["run_id"]:
                 json.loads((Path(r) / "artifacts" / "run_info.json").read_text()) for r in sweep}
        logged = {",".join(map(str, i["settings"]["hidden"])): (i["d6_auc"], i["n_params"])
                  for i in infos.values()}
        best = cs["metric"].idxmax()
        thr = cs.loc[best, "metric"] - cs.loc[best, "se"]
        elig = cs[cs["metric"] >= thr]
        good = (len(cs) == 3 and int(cs["selected"].sum()) == 1
                and all(np.isclose(r.metric, logged[str(r.hidden)][0]) and
                        r.n_params == logged[str(r.hidden)][1] for r in cs.itertuples())
                and cs.loc[cs["selected"], "n_params"].iloc[0] == elig["n_params"].min()
                and (cs["se"] > 0).all() and list(cs["n_params"]) == sorted(cs["n_params"])
                and (so / "capacity_sweep.svg").read_text().startswith("<svg")
                and "1-SE rule" in (so / "report.txt").read_text())
    ok("E11 capacity_sweep.py: three architectures; the D6 metric and parameter counts match "
       "each run's run_info; the selection is the smallest within 1 SE of the best; CSV, SVG "
       "and report written", good, r6.stdout + r6.stderr)
    before = set(runs.glob("*-mlp-split-*"))
    run("--hidden", "8", "--lr", "0.01")
    odd = sorted(set(runs.glob("*-mlp-split-*")) - before)
    r7 = subprocess.run([sys.executable, str(code / "capacity_sweep.py"), *sweep, *map(str, odd),
                         "--out-dir", rp.root / "sweep_bad"], capture_output=True, text=True)
    r8 = subprocess.run([sys.executable, str(code / "capacity_sweep.py"), sweep[0] if sweep else "",
                         sweep[0] if sweep else "", "--out-dir", rp.root / "sweep_dup"],
                        capture_output=True, text=True)
    ok("E11b capacity_sweep.py refuses a run that differs in more than its hidden layers "
       "(here lr), and the same architecture twice",
       r7.returncode != 0 and "['lr']" in r7.stderr and r8.returncode != 0
       and "same hidden layers" in r8.stderr, r7.stderr + r8.stderr)

    # E12: run_tuning_sweep.py chains two stages and reuses runs whose settings match
    if arts:
        before = set(runs.glob("*-mlp-split-*"))
        small = ["--width", "256", "--hidden", "32", "--dim", "8", "--max-epochs", "3",
                 "--patience", "2", "--batch-size", "64", "--probe-widths", "all"]
        r9 = subprocess.run([sys.executable, str(code / "run_tuning_sweep.py"), "--split-file",
                             str(split_path), "--stages", "lr,input", "--values", "lr=0.001,0.01",
                             "--values", "input=64:1,256:1,256:3", "--reuse",
                             str(arts[0].parent), *small], capture_output=True, text=True)
        new = sorted(set(runs.glob("*-mlp-split-*")) - before)
        tdirs = sorted(runs.glob("*-tuning-sweep"))
        good = r9.returncode == 0 and len(new) == 3 and len(tdirs) == 1
        if good:
            t = tdirs[0]
            s_lr = json.loads((t / "lr" / "selected.json").read_text())
            s_in = json.loads((t / "input" / "selected.json").read_text())
            lr_csv = pd.read_csv(t / "lr" / "lr_sweep.csv")
            in_csv = pd.read_csv(t / "input" / "input_sweep.csv")
            lr_best = float(lr_csv.loc[lr_csv["metric"].idxmax(), "lr"])
            infos = [json.loads((d / "artifacts" / "run_info.json").read_text())["settings"]
                     for d in new]
            summ = (t / "summary.txt").read_text()
            good = (len(lr_csv) == 2 and str(arts[0].parent) in set(lr_csv["run"])
                    and s_lr["settings"]["lr"] == lr_best
                    and len(in_csv) == 3 and set(in_csv["family"]) == {"truncation", "penalty"}
                    and sorted((i["lr"], i["width"], i["gamma"]) for i in infos)
                    == sorted([(0.01, 256, 1.0), (lr_best, 64, 1.0), (lr_best, 256, 3.0)])
                    and " ".join(s_lr["args"] + s_in["args"]) in summ
                    and (t / "input" / "input_sweep.svg").read_text().startswith("<svg"))
        ok("E12 run_tuning_sweep.py: the lr stage reuses the matching E2 run (trains 1), its "
           "best is fixed for the input stage, which reuses the lr winner at 256:1 (trains 2); "
           "tables, plots and summary written", good, r9.stdout[-3000:] + r9.stderr[-3000:])

    # E13: reliability_ceiling.py against the E2 run, with SE columns added to the tracts:
    # T1_002 SE 0.05 everywhere, T1_003 the same but missing in 30% (imputed), M_001 10% of
    # the value (0.1 on the log scale), the subtotal mostly missing (no ceiling),
    # pop_density none (no ceiling)
    if arts:
        tp = rp.acs / "acs_tracts_filtered.parquet"
        orig = pd.read_parquet(tp)
        t = orig.copy()
        rng = np.random.default_rng(5)
        t["T1_002_se"] = 0.05
        t["T1_003_se"] = np.where(rng.uniform(size=len(t)) < 0.3, np.nan, 0.05)
        t["M_001_se"] = 0.1 * t["M_001"]
        t["T1_SUB_se"] = np.where(rng.uniform(size=len(t)) < 0.7, np.nan, 0.01)
        t.to_parquet(tp, index=False)
        out = rp.root / "ceiling"
        r10 = subprocess.run([sys.executable, str(code / "reliability_ceiling.py"), "--split-file",
                              str(split_path), "--run", str(arts[0].parent), "--out-dir", str(out)],
                             cwd=code, capture_output=True, text=True)
        good = r10.returncode == 0
        if good:
            per = pd.read_csv(out / "per_target.csv").set_index("variable_id")
            sp = pd.read_parquet(split_path).set_index("GEOID")
            tt = t.assign(fold=t["GEOID"].map(sp["cv_fold"]), split=t["GEOID"].map(sp["split"]))
            tt = tt[tt["split"] == "train"]

            def hand(col, se2, log=False):
                noise = sst = 0.0
                for _, g in tt.groupby("fold"):
                    yy = g[col].astype(float)
                    yy = np.log(yy.where(yy > 0)) if log else yy
                    yy = yy.dropna()
                    sst += ((yy - yy.mean()) ** 2).sum()
                    noise += len(yy) * se2
                return 1 - noise / sst
            rep = (out / "report.txt").read_text()
            good = (np.isclose(per.loc["T1_002", "ceiling"], hand("T1_002", 0.0025))
                    and np.isclose(per.loc["T1_003", "ceiling"], hand("T1_003", 0.0025))
                    and np.isclose(per.loc["M_001", "ceiling"], hand("M_001", 0.01, log=True))
                    and np.isnan(per.loc["pop_density", "ceiling"])
                    and np.isnan(per.loc["T1_SUB", "ceiling"])
                    and "Weighted mean ceiling" in rep and "no ceiling: pop_density" in rep
                    and (out / "ceiling_vs_r2.svg").read_text().startswith("<svg")
                    and json.loads((out / "summary.json").read_text())["n_with_ceiling"] == 3)
        bad_split = TM.write_split(rp, rp.root / "split4.parquet", n_folds=4)
        r11 = subprocess.run([sys.executable, str(code / "reliability_ceiling.py"), "--split-file",
                              str(bad_split), "--run", str(arts[0].parent), "--out-dir",
                              str(rp.root / "ceiling_bad")], cwd=code, capture_output=True, text=True)
        orig.to_parquet(tp, index=False)
        ok("E13 reliability_ceiling.py: per-target ceilings match a hand computation (constant "
           "SE, imputed SEs, a logged median's SE / value); targets without SEs get none; the "
           "run's SST check passes; a run on other folds is refused",
           good and r11.returncode != 0 and "folds differ" in r11.stderr,
           r10.stdout[-3000:] + r10.stderr[-3000:] + r11.stderr[-1500:])

    rc, log = run("--width", "100")
    rc2, log2 = run("--dim", "12")
    ok("E4 a non-MIND input width or an off-ladder embedding width is refused",
       rc != 0 and "nested widths" in log and rc2 != 0 and "ladder width" in log2, log + log2)


def holdout_tests(tmp: Path):
    """H1-H6: run_mlp.py --holdout-family and transfer_report.py end to end (D17), on the
    kind of input the project now uses (a flat cache with a manifest kind, --input-kind raw),
    in a repo of their own so their runs never meet runner_tests' run globs."""
    import h5py
    import test_modeling as TM
    from scipy.stats import spearmanr
    rp = TM.Repo(tmp / "repo_ho")
    code = rp.root / "src" / "modeling"
    code.mkdir(parents=True)
    for f in ("data.py", "ridge_cp.py", "run_ridge_baseline.py", "mlp.py", "run_mlp.py",
              "run_common.py", "target_variants.py", "compare_runs.py", "ceiling_check.py",
              "compare_inputs.py", "capacity_sweep.py", "transfer_report.py", "predict_tracts.py",
              "run_poi_baseline.py"):
        shutil.copy(HERE / f, code / f)
    v = pd.read_csv(rp.acs / "variables.csv")          # a headline subtotal, as in runner_tests
    v["is_headline"] = v["variable_id"].eq("M_001")
    v = pd.concat([v, pd.DataFrame([dict(variable_id="T1_SUB", table="T1", family="demographics",
                                         kind="rate", transform="rate", is_target=False,
                                         is_headline=True)])], ignore_index=True)
    v.to_csv(rp.acs / "variables.csv", index=False)
    t = pd.read_parquet(rp.acs / "acs_tracts_filtered.parquet")
    t["T1_SUB"] = t["T1_002"] * 0.5
    t.to_parquet(rp.acs / "acs_tracts_filtered.parquet", index=False)
    split_path = TM.write_split(rp, rp.root / "split.parquet")
    ta = TM.write_analysis(rp, split_path)              # T2_002 pruned; 4 training targets
    src = np.load(rp.mind / "mind_cache.npz")
    flat = rp.root / "data" / "processed" / "flat"; flat.mkdir(parents=True)
    cache = flat / "flat_cache.npz"
    np.savez(cache, geoid=src["geoid"], embedding=src["embedding"], lat=src["lat"], lon=src["lon"],
             manifest=json.dumps({"kind": "flat_test"}))
    # the same tracts with demographics' values (both leaves and the subtotal) permuted
    shuf = rp.root / "data" / "processed" / "ACS_shuffled"; shuf.mkdir(parents=True)
    ts = t.copy()
    perm = np.random.default_rng(11).permutation(len(ts))
    for c in ("T1_002", "T1_003", "T1_SUB"):
        ts[c] = ts[c].to_numpy()[perm]
    ts.to_parquet(shuf / "acs_tracts_filtered.parquet", index=False)
    shutil.copy(rp.acs / "BUILD_INFO.txt", shuf / "BUILD_INFO.txt")
    runs = rp.root / "runs_ho"
    base = ["--split-file", str(split_path), "--input-kind", "raw", "--cache", str(cache),
            "--hidden", "32", "--dim", "8", "--max-epochs", "3", "--patience", "2",
            "--batch-size", "64", "--probe-widths", "ladder", "--out-root", str(runs)]

    def run(script, *extra):
        args = (base if script == "run_mlp.py" else []) + list(map(str, extra))
        r = subprocess.run([sys.executable, script, *args], cwd=code, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def new_run(script, *extra):
        before = set(runs.iterdir()) if runs.exists() else set()
        rc, log = run(script, *extra)
        made = sorted(set(runs.iterdir()) - before) if runs.exists() else []
        return rc, log, (made[0] if rc == 0 and len(made) == 1 else None)

    def weights(run_dir):
        out = []
        for f in sorted((run_dir / "checkpoints").glob("fold*.weights.h5")):
            with h5py.File(f, "r") as h:
                h.visititems(lambda n, o: out.append(np.array(o)) if isinstance(o, h5py.Dataset)
                             else None)
        return out

    def max_dw(a, b):
        wa, wb = weights(a), weights(b)
        if len(wa) != len(wb) or not wa:
            return float("inf")
        return max(float(np.abs(x - y).max()) for x, y in zip(wa, wb))

    rc0, log0, all_dir = new_run("run_mlp.py")
    ho, logs = {}, log0
    for fam in ("demographics", "economic", "housing"):
        rc, log, d = new_run("run_mlp.py", "--holdout-family", fam)
        ho[fam] = d
        logs += log
    good = all_dir is not None and all(ho.values())
    if good:
        a = ho["demographics"] / "artifacts"
        info = json.loads((a / "run_info.json").read_text())
        info0 = json.loads((all_dir / "artifacts" / "run_info.json").read_text())
        sc = np.load(a / "scores.npz")
        sel = R.select(sc["SSE"], sc["SST"])
        tid = list(sc["target_ids"])
        lw = dict(zip(tid, sc["loss_weights"]))
        r2 = dict(zip(tid, sel["r2_heldout_fold"][-1]))
        rep = (a / "report.txt").read_text()
        good = ("-heldout-demographics-" in ho["demographics"].name
                and info["holdout_family"] == "demographics"
                and info["settings"]["holdout_family"] == "demographics"
                and "holdout_family" not in info0["settings"] and info0["holdout_family"] is None
                and info["holdout"]["n_zeroed"] == 2
                and sorted(info["holdout"]["zeroed_ids"]) == ["T1_002", "T1_003"]
                and info["n_targets_in_loss"] == info0["n_targets_in_loss"] - 2 == 2
                and lw["T1_002"] == lw["T1_003"] == lw["T1_SUB"] == 0
                and lw["M_001"] == lw["pop_density"] == 1
                and np.isfinite(r2["T1_002"]) and np.isfinite(r2["T1_003"])
                and set(tid) == set(np.load(all_dir / "artifacts" / "scores.npz")["target_ids"])
                and "HELD OUT" in rep and "Held-out family demographics" in rep
                and json.loads((ho["housing"] / "artifacts" / "run_info.json").read_text())
                ["holdout"]["zeroed_ids"] == ["pop_density"])     # T2_002 was already pruned
    ok("H1 --holdout-family: the family's targets get loss weight 0 (the rest unchanged), stay "
       "scored with the same evaluation set, and the run records it (settings, run id, zeroed "
       "targets, training-target count; an already-pruned target isn't counted as held out); "
       "an all-families run's settings carry no holdout key", good, logs[-3000:])

    rc1, log1, ho_shuf = new_run("run_mlp.py", "--holdout-family", "demographics",
                                 "--tracts", shuf / "acs_tracts_filtered.parquet")
    rc2, log2, all_shuf = new_run("run_mlp.py", "--tracts", shuf / "acs_tracts_filtered.parquet")
    good = all(x is not None for x in (ho_shuf, all_shuf, all_dir, ho["demographics"]))
    detail = log1[-1500:] + log2[-1500:]
    if good:
        d_ho = max_dw(ho["demographics"], ho_shuf)
        d_all = max_dw(all_dir, all_shuf)
        s_a, s_b = (np.load(d / "artifacts" / "scores.npz") for d in (ho["demographics"], ho_shuf))
        fam_of = dict(zip(v["variable_id"], v["family"]))
        dem = np.array([fam_of[x] == "demographics" for x in s_a["target_ids"]])
        # the losses per epoch, early-stopping loss included: identical means the held-out
        # family can't move the stopping decision either, even where the best epoch happens
        # to be the same (with 3 epochs it usually is)
        lg = [pd.read_csv(d / "artifacts" / "training_log.csv")[["fold", "epoch", "train_loss",
                                                                  "inner_loss"]]
              for d in (ho["demographics"], ho_shuf, all_dir, all_shuf)]
        good = (d_ho == 0.0 and d_all > 1e-4 and lg[0].equals(lg[1]) and not lg[2].equals(lg[3])
                and np.array_equal(s_a["SSE"][..., ~dem], s_b["SSE"][..., ~dem], equal_nan=True)
                and not np.allclose(s_a["SSE"][..., dem], s_b["SSE"][..., dem], equal_nan=True))
        detail = (d_ho, d_all, lg[0].compare(lg[1]) if lg[0].shape == lg[1].shape else "shapes")
    ok("H2 the held-out family can't shape the embedding: permuting its values leaves every "
       "trained weight bit-identical (all folds), every epoch's training and early-stopping "
       "loss identical, and every other target's scores unchanged, while the same permutation "
       "changes the all-families model and its losses (the test can tell)", good, detail)

    def settings(*extra):   # stdout only: TensorFlow logs to stderr
        r = subprocess.run([sys.executable, "run_mlp.py", *base, *map(str, extra), "--print-settings"],
                           cwd=code, capture_output=True, text=True)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    s0, s1 = settings(), settings("--holdout-family", "economic")
    r_fi = run("run_mlp.py", "--holdout-family", "economic", "--full-info")
    r_ex = run("run_mlp.py", "--holdout-family", "economic", "--exclude-family", "economic")
    r_un = run("run_mlp.py", "--holdout-family", "transport")
    ok("H3 --print-settings carries holdout_family only when given (so the tuning sweep can't "
       "reuse a held-out run for an all-families plan, and older runs still match); refuses "
       "--full-info, the same family excluded, and an unknown family",
       s0 is not None and "holdout_family" not in s0 and s1 == dict(s0, holdout_family="economic")
       and r_fi[0] != 0 and "full-information" in r_fi[1]
       and r_ex[0] != 0 and "nothing would measure transfer" in r_ex[1]
       and r_un[0] != 0 and "matches no loaded target family" in r_un[1],
       (s0, s1, r_fi[1][-300:], r_ex[1][-300:], r_un[1][-300:]))

    rcr, logr, ridge_dir = new_run("run_poi_baseline.py", "--split-file", split_path, "--cache",
                                   cache, "--out-root", runs)
    good = ridge_dir is not None and all(ho.values()) and all_dir is not None
    detail = logr[-2000:]
    if good:
        tro = rp.root / "transfer_out"
        r = subprocess.run([sys.executable, "transfer_report.py", "--all", all_dir,
                            *sum((["--holdout", ho[f]] for f in ho), []), "--ridge", ridge_dir,
                            "--out-root", tro, "--n-boot", "200"],
                           cwd=code, capture_output=True, text=True)
        arts = sorted(tro.glob("*-transfer-*/artifacts"))
        good = r.returncode == 0 and len(arts) == 1
        detail = r.stdout[-2000:] + r.stderr[-2000:]
    if good:
        S = pd.read_csv(arts[0] / "transfer_summary.csv").set_index("family")
        P = pd.read_csv(arts[0] / "transfer_per_target.csv").set_index("variable_id")
        info = json.loads((arts[0] / "run_info.json").read_text())
        # the held-out run's own scores at m* = 2 (rotations train 2, 3 and 3 targets)
        sc = np.load(ho["demographics"] / "artifacts" / "scores.npz")
        sel = R.select(sc["SSE"], sc["SST"])
        ids = list(sc["target_ids"])
        i2 = list(sc["widths"]).index(2)
        want = np.mean([sel["r2_heldout_fold"][i2][ids.index(x)] for x in ("T1_002", "T1_003")])
        # max |rho| from first principles: the training tracts of the split, raw columns
        # (Spearman is unchanged by the log transform; log(<= 0) is missing, as in data.py)
        sp = pd.read_parquet(split_path)
        tt = t.merge(sp[["GEOID", "split"]], on="GEOID")
        tt = tt[tt["split"] == "train"]
        tr_cols = {"M_001": np.log(tt["M_001"].where(tt["M_001"] > 0)),
                   "pop_density": np.log(tt["pop_density"].where(tt["pop_density"] > 0))}
        rhos = {}
        for c, y in tr_cols.items():
            m = y.notna() & tt["T1_002"].notna()
            rhos[c] = abs(spearmanr(tt["T1_002"][m], y[m]).statistic)
        best = max(rhos, key=rhos.get)
        good = (info["m_star"] == 2 and set(S.index) == {"demographics", "economic", "housing"}
                and not info["provisional"]
                and np.isclose(S.loc["demographics", "r2_heldout"], want, atol=1e-12)
                and np.isclose(P.loc["T1_002", "max_abs_rho_training"], rhos[best], atol=1e-12)
                and P.loc["T1_002", "argmax_training_target"] == best
                and "T1_SUB" not in P.index and "Per variable" in (arts[0] / "report.txt").read_text())
        detail = (S.loc["demographics", "r2_heldout"], want, P.loc["T1_002"].to_dict(), rhos)
    ok("H4 transfer_report.py on real runs: three rotations and ridge on the same flat cache; "
       "m* = 2; the held-out R^2 equals the rotation's own scores at m*; max |rho| (and which "
       "training target attains it) equals a first-principles Spearman on the split's training "
       "tracts; the evaluation-only subtotal isn't a per-variable row", good, detail)

    rc_cr, out_cr = run("compare_runs.py", "--main", all_dir, "--variant", ho["demographics"],
                        "--targets-csv", ta / "targets.csv", "--headline", rp.root / "none.csv")
    rc_ci, out_ci = run("compare_inputs.py", "--a", all_dir, "--b", ho["demographics"])
    rc_cs, out_cs = run("capacity_sweep.py", all_dir, ho["demographics"], "--out-dir",
                        rp.root / "sweep_ho")
    ok("H5 the other tools refuse to mix a held-out run with an all-families one: "
       "compare_runs.py (D12's decision set would include transfer), compare_inputs.py and "
       "capacity_sweep.py (they differ in training targets, not only in what's compared)",
       rc_cr != 0 and "held-out-family run" in out_cr and rc_ci != 0 and "holds out family" in out_ci
       and rc_cs != 0 and "holds out family" in out_cs,
       out_cr[-400:] + out_ci[-400:] + out_cs[-400:])

    rc_t, out_t = run("transfer_report.py", "--all", all_dir, "--holdout", ho["demographics"],
                      "--holdout", ho_shuf if ho_shuf else ho["demographics"], "--ridge",
                      ridge_dir if ridge_dir else all_dir, "--no-correlation", "--out-root",
                      rp.root / "transfer_refused")
    ok("H6 transfer_report.py refuses a rotation run on other data than --all (here the "
       "permuted tract file: a different SHA-256)", rc_t != 0 and "tract file" in out_t, out_t[-600:])

    # H7: the real situation -- --all made on a teammate's machine (its recorded absolute
    # paths don't exist here), rotations made locally: the report must still load the data,
    # through the rotations' paths, and give the same per-variable numbers as H4
    good, detail = all_dir is not None and ridge_dir is not None and all(ho.values()), ""
    if good:
        moved = rp.root / "runs_elsewhere" / all_dir.name
        shutil.copytree(all_dir, moved)
        ip = moved / "artifacts" / "run_info.json"
        inf = json.loads(ip.read_text())
        for k in ("tracts", "variables", "cache"):
            inf["data"][k] = "/Users/someone/project/" + Path(inf["data"][k]).name
        inf["data"]["split"]["path"] = "/Users/someone/project/split.parquet"
        ip.write_text(json.dumps(inf))
        tro2 = rp.root / "transfer_out_elsewhere"
        r = subprocess.run([sys.executable, "transfer_report.py", "--all", moved,
                            *sum((["--holdout", ho[f]] for f in ho), []), "--ridge", ridge_dir,
                            "--out-root", tro2, "--n-boot", "200"],
                           cwd=code, capture_output=True, text=True)
        a2 = sorted(tro2.glob("*-transfer-*/artifacts"))
        a1 = sorted((rp.root / "transfer_out").glob("*-transfer-*/artifacts"))
        good = r.returncode == 0 and len(a2) == 1 and len(a1) == 1
        detail = r.stdout[-1500:] + r.stderr[-1500:]
        if good:
            p1 = pd.read_csv(a1[0] / "transfer_per_target.csv")
            p2 = pd.read_csv(a2[0] / "transfer_per_target.csv")
            used = json.loads((a2[0] / "run_info.json").read_text())["correlation_data"]
            # resolve before comparing: on macOS the temp folder is /var/..., a symlink to
            # /private/var/..., and run_mlp.py records its default paths resolved
            checks = {"same per-variable numbers as H4": p1.equals(p2),
                      "no other-machine path used": "/Users/someone" not in json.dumps(used),
                      "the rotations' tract file used": Path(used["tracts"]).resolve()
                      == (rp.acs / "acs_tracts_filtered.parquet").resolve()}
            good = all(checks.values())
            detail = {"failed": [k for k, v in checks.items() if not v], "paths used": used}
    ok("H7 an --all run from another machine (its recorded paths don't exist here) works: the "
       "correlation step reads the files the local rotations recorded, and every per-variable "
       "number matches H4's", good, detail)


def heldout_eval_tests(tmp: Path):
    """X1-X6: the held-out-PUMA evaluation (D9, #49) end to end on a synthetic repo whose
    held-out set is whole PUMAs in every region: real CV runs of our model and the three
    baselines, heldout_eval.py --check and --final, and the proof that no held-out target
    reaches anything before scoring."""
    import h5py
    import heldout_eval as H
    import test_modeling as TM

    def raises(fn, exc, text):
        try:
            fn()
        except exc as e:
            return text in str(e)
        return False
    rp = TM.Repo(tmp / "repo_x")
    v = pd.read_csv(rp.acs / "variables.csv")       # headline variables, one per family
    v["is_headline"] = v["variable_id"].isin(["T1_002", "M_001", "pop_density"])
    v.to_csv(rp.acs / "variables.csv", index=False)
    code = rp.root / "src" / "modeling"
    code.mkdir(parents=True)
    for f in ("data.py", "ridge_cp.py", "run_ridge_baseline.py", "mlp.py", "run_mlp.py",
              "run_common.py", "target_variants.py", "ceiling_check.py", "transfer_report.py",
              "run_poi_baseline.py", "run_coordinate_baseline.py", "heldout_eval.py"):
        shutil.copy(HERE / f, code / f)
    # the split: every fifth PUMA held out (all four regions), a few buffer tracts, 5 folds
    sp = rp.tracts[["GEOID", "puma_id"]].copy()
    pumas = sorted(sp["puma_id"].unique())
    sp["split"] = np.where(sp["puma_id"].isin(set(pumas[::5])), "held_out_puma", "train")
    tr0 = np.flatnonzero(sp["split"].to_numpy() == "train")
    sp.loc[sp.index[tr0[::23]], "split"] = "buffer"
    sp["cv_fold"] = -1
    tri = sp.index[sp["split"] == "train"]
    sp.loc[tri, "cv_fold"] = np.arange(len(tri)) % 5
    tr = (sp["split"] == "train").to_numpy()
    for f in range(5):
        r = np.where(tr, "fit", "out").astype(object)
        r[tr & (sp["cv_fold"] == f).to_numpy()] = "val"
        others = np.flatnonzero(tr & (sp["cv_fold"] != f).to_numpy())
        n_stop = max(4, len(others) // 12)
        r[others[:3]], r[others[3:3 + n_stop]], r[others[3 + n_stop:5 + n_stop]] = "gap", "stop", "stop_gap"
        sp[f"fold{f}"] = r
    split_path = rp.root / "split_x.parquet"
    sp.drop(columns="puma_id").to_parquet(split_path, index=False)
    TM.write_analysis(rp, split_path)
    src = np.load(rp.mind / "mind_cache.npz")
    flat = rp.root / "data" / "processed" / "flat"; flat.mkdir(parents=True)
    cache = flat / "flat_cache.npz"
    np.savez(cache, geoid=src["geoid"], embedding=src["embedding"], lat=src["lat"], lon=src["lon"],
             manifest=json.dumps({"kind": "flat_test"}))
    runs_dir = rp.root / "runs_x"

    def run(script, *extra):
        r = subprocess.run([sys.executable, script, *map(str, extra)], cwd=code,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def made(log):
        hits = [l.split("Artifacts:", 1)[1].strip() for l in log.splitlines() if l.startswith("Artifacts:")]
        return Path(hits[-1]).parent if hits else None
    S = ["--split-file", split_path, "--out-root", runs_dir]
    logs, cv = {}, {}
    for key, script, extra in (
            ("mlp", "run_mlp.py", ["--input-kind", "raw", "--cache", cache, "--hidden", "32",
                                   "--dim", "8", "--max-epochs", "4", "--patience", "2",
                                   "--batch-size", "64", "--probe-widths", "ladder"]),
            ("ri", "run_poi_baseline.py", ["--cache", cache]),
            ("rm", "run_ridge_baseline.py", ["--widths", "128", "--gammas", "1,10"]),
            ("idw", "run_coordinate_baseline.py", ["--k-values", "4,8"])):
        rc, logs[key] = run(script, *S, *extra)
        cv[key] = made(logs[key]) if rc == 0 else None
    A = ["--mlp", cv["mlp"], "--ridge-input", cv["ri"], "--ridge-mind", cv["rm"], "--idw", cv["idw"]]
    good = all(cv.values())
    rc_c, out_c = run("heldout_eval.py", "--check", *A, "--out-root", runs_dir) if good else (1, "")
    ok("X1 --check on real CV runs of all four methods: passes, prints the plan (m, epochs, "
       "MIND gamma, IDW k, held-out tracts/PUMAs by region), reads no held-out target, writes "
       "nothing", good and rc_c == 0 and "No held-out target was read" in out_c
       and "our model: m =" in out_c and "by region:" in out_c
       and not list(runs_dir.glob("*-heldout-eval-*")),
       "\n".join(f"{k}: {v[-800:]}" for k, v in logs.items() if cv.get(k) is None) + out_c[-1500:])

    rc_f, out_f = run("heldout_eval.py", "--final", *A, "--out-root", runs_dir) if good else (1, "")
    ev = made(out_f) if rc_f == 0 else None
    good = ev is not None
    detail = out_f[-2500:]
    if good:
        a = ev / "artifacts"
        summ = pd.read_csv(a / "summary.csv").set_index("method")
        comp = pd.read_csv(a / "comparisons.csv")
        pr = np.load(a / "predictions.npz")
        info = json.loads((a / "run_info.json").read_text())
        rep = (a / "report.txt").read_text()
        hl = np.load(cv["mlp"] / "artifacts" / "scores.npz")["headline"].astype(bool)
        recomputed = {m: H.headline_mean(H.target_r2(pr[m].astype(float), pr["truth"].astype(float))[0], hl)
                      for m in H.METHODS}
        log_cv = pd.read_csv(cv["mlp"] / "artifacts" / "training_log.csv")
        best = sorted(int(g.loc[g["inner_loss"].idxmin(), "epoch"]) for _, g in log_cv.groupby("fold"))
        flog = pd.read_csv(a / "final_training_log.csv")
        good = (set(summ.index) == set(H.METHODS) and len(comp) == 3
                and all(np.isclose(summ.loc[m, "heldout_primary"], recomputed[m], atol=1e-5) for m in H.METHODS)
                and info["selections"]["ours"]["epochs"] == best[len(best) // 2] == len(flog)
                and flog["inner_loss"].isna().all()
                and "Criterion (iv):" in rep and "regions won" in rep
                and (a / "checkpoints" / "final.weights.h5").exists()
                and "git_commit" in info and "git_uncommitted_changes" in info and "code: commit" in rep
                and pd.read_csv(a / "regions.csv")["region"].tolist() == list(H.CENSUS_REGIONS))
        detail = (summ.to_dict(), recomputed, info["selections"]["ours"]["epochs"], best, len(flog))
    ok("X2 --final: every method refit and scored once; the report's numbers recompute from "
       "the saved predictions and truth; our model trained exactly the median CV best epoch "
       "(no early stopping); all four regions reported; a verdict per baseline", good, detail)

    # X3: no held-out target reaches anything before scoring: every method's held-out
    # predictions are bit-identical whatever the held-out targets are (in memory: the
    # files must keep their hashes), and equal to the --final run's
    good, detail = ev is not None, ""
    if good:
        runs = {"mlp": H.load_run(cv["mlp"], "mlp"), "ridge_input": H.load_run(cv["ri"], "ridge_input"),
                "ridge_mind": H.load_run(cv["rm"], "ridge_mind"), "idw": H.load_run(cv["idw"], "idw")}
        H.check_runs(runs)
        sel = H.select_all(runs)
        ds, dsm, pos, trn, hld, kind, _ = H.load_data(runs)

        def preds(tag):
            P, _ = H.refit_ours(ds, pos, trn, hld, runs, sel, kind, tmp / f"ck_{tag}")
            return {"ours": P,
                    "ridge_input": R.fit_predict(ds.X, ds.Y[:, pos], trn, hld, sel["ridge_input"]["config"],
                                                 sel["ridge_input"]["alpha_index"], alphas=runs["ridge_input"]["alphas"], plain=True),
                    "ridge_mind": R.fit_predict(dsm.X, ds.Y[:, pos], trn, hld, sel["ridge_mind"]["config"],
                                                sel["ridge_mind"]["alpha_index"], alphas=runs["ridge_mind"]["alphas"]),
                    "idw": H.predict_idw(ds, pos, trn, hld, sel)[0]}
        P1 = preds("a")
        rng = np.random.default_rng(3)
        ds.Y[hld] = rng.standard_normal(ds.Y[hld].shape) * 1e6
        ds.Y[hld[::3]] = np.nan
        P2 = preds("b")
        same = {m: np.array_equal(P1[m], P2[m], equal_nan=True) for m in H.METHODS}

        def w(p):
            with h5py.File(p, "r") as f:
                out = []
                f.visititems(lambda n, o: out.append(np.array(o)) if isinstance(o, h5py.Dataset) else None)
                return out
        wa, wb = w(tmp / "ck_a" / "final.weights.h5"), w(tmp / "ck_b" / "final.weights.h5")
        same_w = len(wa) == len(wb) and all(np.array_equal(x, y) for x, y in zip(wa, wb))
        pr = np.load(ev / "artifacts" / "predictions.npz")
        match = all(np.allclose(P1[m], pr[m].astype(float), atol=1e-4, equal_nan=True) for m in H.METHODS)
        good = all(same.values()) and same_w and match
        detail = (same, same_w, match)
    ok("X3 no held-out target reaches anything before scoring: with the held-out targets "
       "replaced by garbage (and NaN), our final model's weights and all four methods' "
       "held-out predictions are bit-identical; they match the --final run's", good, detail)

    rc_2, out_2 = run("heldout_eval.py", "--final", *A, "--out-root", runs_dir)
    rc_3, out_3 = run("heldout_eval.py", "--final", *A, "--out-root", runs_dir, "--rerun-reason", "test fix")
    ev3 = made(out_3) if rc_3 == 0 else None
    ok("X4 a second --final is refused (D9: once) unless --rerun-reason says why; that rerun "
       "records the reason", rc_2 != 0 and "D9 runs it once" in out_2 and ev3 is not None
       and "RERUN: test fix" in (ev3 / "artifacts" / "report.txt").read_text()
       and json.loads((ev3 / "artifacts" / "run_info.json").read_text())["rerun_reason"] == "test fix",
       out_2[-500:] + out_3[-800:])

    # X5: fixed-epoch training: exactly E epochs, no early stopping, the last epoch kept
    X, Y = np.random.default_rng(0).standard_normal((300, 16)).astype(np.float32), \
        np.random.default_rng(1).standard_normal((300, 3)).astype(np.float32)
    kw = dict(width=16, scale_fn=lambda w, g: np.ones(w), hidden=(8,), dim=4, ladder=(1, 2, 4),
              batch_size=32, log=lambda *a: None)
    m1, t1, h1 = M.train_fold(X, Y, np.ones(3), np.arange(300), np.array([], int), fixed_epochs=3, **kw)
    m2, t2, h2 = M.train_fold(X, Y, np.ones(3), np.arange(300), np.array([], int), fixed_epochs=3, **kw)
    ok("X5 train_fold(fixed_epochs=3): exactly 3 epochs with no early-stopping loss, best_epoch "
       "3, deterministic; refuses stop rows, a non-positive count, and the default path still "
       "requires them",
       len(h1) == 3 and all(np.isnan(h["inner_loss"]) for h in h1) and t1["best_epoch"] == 3
       and all(np.array_equal(a, b) for a, b in zip(m1.get_weights(), m2.get_weights()))
       and raises(lambda: M.train_fold(X, Y, np.ones(3), np.arange(200), np.arange(200, 300),
                                       fixed_epochs=3, **kw), ValueError, "no stop rows")
       and raises(lambda: M.train_fold(X, Y, np.ones(3), np.arange(300), np.array([], int),
                                       fixed_epochs=0, **kw), ValueError, "positive integer")
       and raises(lambda: M.train_fold(X, Y, np.ones(3), np.arange(300), np.array([], int), **kw),
                  ValueError, "early-stopping rows"))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mlp_test_"))
    try:
        unit_tests()
        runner_tests(tmp)
        holdout_tests(tmp)
        heldout_eval_tests(tmp)
    except Exception:
        RESULTS.append(False)
        print(f"FAIL crashed after {NAMES[-1] if NAMES else 'setup'}:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
