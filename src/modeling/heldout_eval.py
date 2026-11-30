#!/usr/bin/env python3
"""
heldout_eval.py -- the one-time held-out-PUMA evaluation (D9, issue #49): the only code
that reads the held-out PUMAs' targets. Everything it compares is chosen on the CV folds
first, from each method's own CV run; then each method is refit on the whole training
pool and scored once on the held-out PUMAs.

    # safe at any time: checks every input and prints the plan; reads no held-out target
    python heldout_eval.py --check --mlp <run> --ridge-input <run> --ridge-mind <run> --idw <run>

    # the evaluation itself (D9: once)
    python heldout_eval.py --final --mlp <run> --ridge-input <run> --ridge-mind <run> --idw <run>

Inputs, all CV runs on the same split, folds, evaluation set and data:
    --mlp          run_mlp.py, the frozen main design, every fold (no held-out family)
    --ridge-input  run_poi_baseline.py on the MLP's own input cache (plain ridge)
    --ridge-mind   run_ridge_baseline.py on the MIND cache; its widest configurations are
                   full MIND (chunked-penalty ridge, D8)
    --idw          run_coordinate_baseline.py (IDW on lat/lon)

The protocol (D9, fixed 11/27 before any held-out result):
  Chosen on the CV folds (held-out-fold selection, the primary metric: the equal-weight
  mean R^2 over the 18 headline variables, D15):
    our model    the ladder width m with the highest CV primary metric (ties: the
                 smaller); the probes' alpha per target at m (all-fold selection); the
                 epoch count: the median of the CV folds' best epochs
    ridge, input alpha per target (all-fold selection)
    ridge, MIND  among the full-width configurations, the gamma with the highest CV
                 primary metric (ties: the first listed); alpha per target there
    IDW          k per target (all-fold selection); the run's inverse-distance power
  Refit on the whole training pool (buffer tracts never used): our model trains exactly
  that many epochs (mlp.train_fold(fixed_epochs=...); the split file defines no early-
  stopping set for a full-pool fit) with the CV run's settings and seed, then ridge
  probes on its first m dimensions; the ridge baselines fit once (ridge_cp.fit_predict);
  IDW predicts each held-out tract from its k nearest training-pool tracts.
  Scored on the held-out PUMAs: per target, pooled R^2 over the held-out tracts with SST
  around their own mean (as in CV), on the model's scale; the primary metric over the 18
  headline variables. Our model BEATS a baseline when both hold:
    (a) a paired PUMA-block bootstrap (held-out PUMAs resampled with replacement,
        --n-boot times, --seed): the 95% percentile interval of (ours - baseline) on the
        primary metric lies above zero;
    (b) the primary metric within each Census region favors ours in >= 3 of the 4
        (a region with no held-out tract counts against).
  Criterion (iv) holds when ours beats all three baselines.
  Reported, not required: the CV-to-held-out gap per method; the mean over all scored
  targets (report weights) and by family; the primary metric by distance from each
  held-out tract to its nearest training-pool tract (quartiles).

Guards. Without --check or --final it refuses. --final refuses if --out-root already
holds a held-out evaluation, unless --rerun-reason says why (recorded; D9: a rerun after
a bug fix is reported with the first run). It refuses runs that aren't comparable (other
split, folds, targets, report weights, tract file, variables.csv or target analysis; a
partial or held-out-family MLP run; a ridge-input run on another cache; runs without the
fold buffer) and local data whose SHA-256 differs from the runs'. The final model takes
its settings from the MLP run, never from the command line.

Output, in data/runs/<UTC>-heldout-eval-<id>/artifacts/ (--out-root):
    report.txt        the verdict and every number above
    summary.csv       per method: held-out primary metric, CV primary metric, gap, the
                      all-target mean and by family
    comparisons.csv   per baseline: difference, bootstrap interval, region wins, verdict
    regions.csv       primary metric per method and Census region
    distance.csv      primary metric per method and distance quartile
    per_target.csv    held-out R^2 per target and method
    predictions.npz   held-out GEOIDs, target ids, each method's predictions, the truth
    checkpoints/      the final model's weights and input/target transforms
    run_info.json     the inputs, their hashes, every selection, the settings
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ridge_cp as R  # noqa: E402
import transfer_report as TR  # noqa: E402  (run loading, provenance, first_existing)
from run_ridge_baseline import git_commit  # noqa: E402

REPO_ROOT = HERE.parents[1]
METHODS = ("ours", "ridge_input", "ridge_mind", "idw")
CENSUS_REGIONS = ("Midwest", "Northeast", "South", "West")   # acs_slice.REGIONS
LABELS = {"ours": "Matryoshka MLP (ours)", "ridge_input": "ridge on the same input",
          "ridge_mind": "chunked ridge on full MIND", "idw": "IDW on (lat, lon)"}
EARTH_KM = 6371.0088


class EvalError(RuntimeError):
    pass


def git_dirty():
    """True if the code folder has uncommitted changes (then the commit alone doesn't
    identify the code that ran); None if git isn't available."""
    import subprocess
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE,
                           capture_output=True, text=True, timeout=10)
        return bool(r.stdout.strip()) if r.returncode == 0 else None
    except Exception:
        return None


# ---------------------------------------------------------------------------------------
# runs and the CV-side selections (no held-out data)
# ---------------------------------------------------------------------------------------
def load_run(path: Path, kind: str) -> dict:
    try:
        p = TR._artifacts(path)
    except TR.TransferError as e:
        raise EvalError(str(e))
    sc = np.load(p / "scores.npz", allow_pickle=False)
    info = json.loads((p / "run_info.json").read_text())
    found = ("idw" if "k_values" in sc.files else "ridge_input" if "config" in sc.files
             else "ridge_mind" if "configs" in sc.files else
             "full_info" if "full_info" in sc.files else "mlp")
    if found != kind:
        raise EvalError(f"{path} is a {found} run, not the {kind} run asked for")
    K = sc["SSE"].shape[0]
    run_folds = sc["run_folds"] if "run_folds" in sc.files else np.arange(K)
    if len(run_folds) < K:
        raise EvalError(f"{path} is a partial run (folds {list(run_folds)} of {K})")
    if not info.get("fold_buffer", False):
        raise EvalError(f"{path} was not scored on the split file's buffered folds")
    run = {"path": str(path), "art": p, "kind": kind, "info": info, "sc": sc,
           "sel": R.select(sc["SSE"], sc["SST"]), "ids": sc["target_ids"].astype(str),
           "eval_only": sc["eval_only"].astype(bool), "headline": sc["headline"].astype(bool),
           "weights": sc["weights"].astype(float), "folds": sc["folds"],
           "alphas": sc["alphas"].astype(float) if "alphas" in sc.files else R.ALPHAS}
    if kind == "mlp":
        s = info.get("settings") or {}
        if s.get("holdout_family"):
            raise EvalError(f"{path} holds out family {s['holdout_family']}; #49 evaluates "
                            "the all-families model")
        run["settings"] = s
    return run


def check_runs(runs: dict):
    ref = runs["mlp"]
    for k, r in runs.items():
        if k == "mlp":
            continue
        for key, what in (("ids", "targets"), ("eval_only", "evaluation-only flags"),
                          ("headline", "headline flags"), ("folds", "CV folds")):
            if not np.array_equal(ref[key], r[key]):
                raise EvalError(f"{r['path']} and {ref['path']} have different {what}")
        if not np.allclose(ref["weights"], r["weights"]):
            raise EvalError(f"{r['path']} and {ref['path']} used different report weights")
        pa, pb = TR._provenance(ref["info"]), TR._provenance(r["info"])
        for key, what in (("split", "split file"), ("tracts", "tract file"),
                          ("variables", "variables.csv"), ("target_analysis", "target analysis")):
            if pa[key] != pb[key]:
                raise EvalError(f"{r['path']} and {ref['path']} differ in their {what}")
    if TR._provenance(runs["ridge_input"]["info"])["cache"] != TR._provenance(ref["info"])["cache"]:
        raise EvalError(f"{runs['ridge_input']['path']} isn't on the MLP's input cache")
    if int(ref["headline"].sum()) == 0:
        raise EvalError("no headline variable is scored: the primary metric is undefined")


def headline_mean(r2, headline) -> float:
    v = np.asarray(r2, float)[np.asarray(headline, bool)]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def select_all(runs: dict) -> dict:
    """Every CV-side choice, from the runs' own scores (held-out-fold selection for the
    metric, all-fold selection for the refit's alpha or k)."""
    out = {}
    hl = runs["mlp"]["headline"]
    # ours: ladder width, alpha per target, epochs
    r = runs["mlp"]
    widths = [int(w) for w in r["sc"]["widths"]]
    ladder = [m for m in r["settings"]["ladder"] if m in widths]
    cv = {m: headline_mean(r["sel"]["r2_heldout_fold"][widths.index(m)], hl) for m in ladder}
    best = max(cv.values())
    m_hat = min(m for m in ladder if cv[m] == best)
    log = pd.read_csv(r["art"] / "training_log.csv")
    best_ep = sorted(int(g.loc[g["inner_loss"].idxmin(), "epoch"]) for _, g in log.groupby("fold"))
    if len(best_ep) != r["sc"]["SSE"].shape[0]:
        raise EvalError(f"{r['path']}: training_log.csv has {len(best_ep)} folds")
    out["ours"] = {"m": m_hat, "cv_by_m": cv, "cv_primary": cv[m_hat],
                   "alpha_index": r["sel"]["best_alpha_index"][widths.index(m_hat)],
                   "best_epochs": best_ep, "epochs": best_ep[len(best_ep) // 2]}
    # ridge on the same input
    r = runs["ridge_input"]
    d, g = (float(v) for v in r["sc"]["config"])
    out["ridge_input"] = {"config": (int(d), g), "alpha_index": r["sel"]["best_alpha_index"][0],
                          "cv_primary": headline_mean(r["sel"]["r2_heldout_fold"][0], hl)}
    # chunked ridge on full MIND
    r = runs["ridge_mind"]
    cfgs = [(int(w), float(g)) for w, g in np.asarray(r["sc"]["configs"], float)]
    full = max(w for w, _ in cfgs)
    cand = [i for i, (w, _) in enumerate(cfgs) if w == full]
    cvm = {i: headline_mean(r["sel"]["r2_heldout_fold"][i], hl) for i in cand}
    bestm = max(cvm.values())
    c = next(i for i in cand if cvm[i] == bestm)
    out["ridge_mind"] = {"config": cfgs[c], "alpha_index": r["sel"]["best_alpha_index"][c],
                         "cv_primary": cvm[c],
                         "cv_by_gamma": {cfgs[i][1]: cvm[i] for i in cand}}
    # IDW
    r = runs["idw"]
    kv = np.asarray(r["sc"]["k_values"], int)
    ki = r["sel"]["best_alpha_index"][0]
    out["idw"] = {"k": np.where(ki >= 0, kv[np.clip(ki, 0, None)], -1),
                  "power": float(r["sc"]["power"]),
                  "cv_primary": headline_mean(r["sel"]["r2_heldout_fold"][0], hl)}
    return out


# ---------------------------------------------------------------------------------------
# scoring (pure numpy; held-out data only after --final)
# ---------------------------------------------------------------------------------------
def target_r2(P, Y):
    """Per target over the rows: pooled R^2 with SST around these rows' own mean (the CV
    convention); NaN with fewer than 2 observed rows or no variance. Returns (r2, sse,
    sst, n)."""
    obs = np.isfinite(Y) & np.isfinite(P)
    n = obs.sum(axis=0)
    Y0 = np.where(obs, Y, 0.0)
    mean = Y0.sum(axis=0) / np.maximum(n, 1)
    sse = np.where(obs, (np.where(obs, P, 0.0) - Y0) ** 2, 0.0).sum(axis=0)
    sst = np.where(obs, (Y0 - mean) ** 2, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where((n >= 2) & (sst > 0), 1.0 - sse / sst, np.nan)
    return r2, sse, sst, n


def block_sums(P, Y, groups):
    """Per group (PUMA) and target: observed count, sum y, sum y^2 and SSE, over the
    rows where both Y and P are finite (the target_r2 rows)."""
    codes, uniq = pd.factorize(pd.Series(groups), sort=True)
    G = len(uniq)
    obs = np.isfinite(Y) & np.isfinite(P)
    Y0 = np.where(obs, Y, 0.0)
    E = np.where(obs, (np.where(obs, P, 0.0) - Y0) ** 2, 0.0)

    def agg(A):
        out = np.zeros((G, A.shape[1]))
        np.add.at(out, codes, A)
        return out
    return {"n": agg(obs.astype(float)), "sy": agg(Y0), "syy": agg(Y0 ** 2), "sse": agg(E),
            "groups": np.asarray(uniq)}


def r2_from_sums(n, sy, syy, sse):
    with np.errstate(invalid="ignore", divide="ignore"):
        sst = syy - sy ** 2 / np.where(n > 0, n, np.nan)
        return np.where((n >= 2) & (sst > 1e-12 * np.maximum(syy, 1e-300)), 1.0 - sse / sst, np.nan)


def bootstrap(sums: dict, headline, n_boot: int, seed: int):
    """Paired PUMA-block bootstrap of the primary metric: the same resampled PUMAs for
    every method. sums: method -> block_sums (same groups). Returns method -> (n_boot,)."""
    meths = list(sums)
    G = len(sums[meths[0]]["groups"])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    C = np.zeros((n_boot, G))
    np.add.at(C, (np.repeat(np.arange(n_boot), G), draws.ravel()), 1.0)
    hl = np.asarray(headline, bool)
    out = {}
    for m in meths:
        s = sums[m]
        r2 = r2_from_sums(C @ s["n"][:, hl], C @ s["sy"][:, hl], C @ s["syy"][:, hl], C @ s["sse"][:, hl])
        ok = np.isfinite(r2)
        cnt = ok.sum(axis=1)
        out[m] = np.where(cnt > 0, np.where(ok, r2, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    return out


def verdict(diff_boot, region_ours, region_base, regions_all):
    d = diff_boot[np.isfinite(diff_boot)]
    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
    wins = sum(1 for g in regions_all
               if np.isfinite(region_ours.get(g, np.nan)) and np.isfinite(region_base.get(g, np.nan))
               and region_ours[g] > region_base[g])
    return {"lo": float(lo), "hi": float(hi), "n_valid": int(len(d)), "region_wins": int(wins),
            "boot_pass": bool(np.isfinite(lo) and lo > 0), "region_pass": wins >= 3,
            "beats": bool(np.isfinite(lo) and lo > 0 and wins >= 3)}


# ---------------------------------------------------------------------------------------
# data and the refits (after the checks)
# ---------------------------------------------------------------------------------------
def input_kind(info) -> str:
    cmd = [str(c) for c in info.get("command", [])]
    for i, c in enumerate(cmd):
        if c == "--input-kind" and i + 1 < len(cmd):
            return cmd[i + 1]
        if c.startswith("--input-kind="):
            return c.split("=", 1)[1]
    return "mind"


def load_data(runs: dict):
    import data as D
    mi = runs["mlp"]["info"]
    # each file: the first path a run recorded that exists here -- the baselines' first
    # (usually made in the same job), the MLP run's last (it may come from an earlier job
    # or machine); the SHA-256 checks below make the choice safe. The MLP's input cache
    # can come from the ridge-input run's record: check_runs requires the same hash.
    recs = [runs[k]["info"]["data"] for k in ("ridge_input", "ridge_mind", "idw", "mlp")]
    split = TR.first_existing([(x.get("split") or {}).get("path") for x in recs],
                              D.REPO_ROOT / "data" / "processed" / "splits" / "splits.parquet")
    tracts = TR.first_existing([x.get("tracts") for x in recs], D.DEFAULT_TRACTS)
    variables = TR.first_existing([x.get("variables") for x in recs], D.DEFAULT_VARIABLES)
    cache = TR.first_existing([runs[k]["info"]["data"].get("cache") for k in ("ridge_input", "mlp")],
                              D.DEFAULT_CACHE)
    mcache = TR.first_existing([runs["ridge_mind"]["info"]["data"].get("cache")], D.DEFAULT_CACHE)
    common = dict(tracts_path=tracts, variables_path=variables,
                  exclude_families=mi["data"].get("exclude_families", []),
                  weights=mi.get("report_weights", "uniform"),
                  allow_incomplete_build="--allow-incomplete-build" in mi.get("command", []))
    kind = input_kind(mi)
    try:
        ds = D.load_dataset(split, cache_path=cache, cache_kind=kind, **common)
        dsm = D.load_dataset(split, cache_path=mcache, cache_kind="mind", **common)
    except Exception as e:
        raise EvalError(f"couldn't load the data ({type(e).__name__}: {e})") from e
    want = TR._provenance(mi)
    have = {"split": ds.info["split"]["sha256"], "tracts": ds.info["sha256"]["tracts"],
            "variables": ds.info["sha256"]["variables"], "cache": ds.info["sha256"]["cache"]}
    bad = [k for k in have if want[k] is not None and want[k] != have[k]]
    if dsm.info["sha256"]["cache"] != TR._provenance(runs["ridge_mind"]["info"])["cache"]:
        bad.append("MIND cache")
    if bad:
        raise EvalError(f"the local {bad} differ (SHA-256) from what the runs were made on")
    if not np.array_equal(ds.tracts["GEOID"].to_numpy(), dsm.tracts["GEOID"].to_numpy()):
        raise EvalError("the two loads ordered the tracts differently")
    pos = pd.Index(ds.targets["variable_id"].to_numpy(dtype=str)).get_indexer(runs["mlp"]["ids"])
    if (pos < 0).any():
        raise EvalError("some scored targets aren't in the local variables.csv")
    train, held = ds.rows("train"), ds.rows("heldout")
    if len(train) != len(runs["mlp"]["folds"]):
        raise EvalError(f"{len(train)} training-pool tracts here vs {len(runs['mlp']['folds'])} in the runs")
    return ds, dsm, pos, train, held, kind, {"split": str(split), "tracts": str(tracts),
                                               "variables": str(variables), "cache": str(cache),
                                               "mind_cache": str(mcache)}


def refit_ours(ds, pos, train, held, runs, sel, kind, ckpt: Path):
    import mlp as M
    r = runs["mlp"]
    s = r["settings"]
    lw = r["sc"]["loss_weights"].astype(np.float32)
    u = np.zeros(len(ds.targets), np.float32)
    u[pos] = lw
    if int((u > 0).sum()) != int(r["info"]["n_targets_in_loss"]):
        raise EvalError(f"{r['path']} trains {r['info']['n_targets_in_loss']} targets but only "
                        f"{int((u > 0).sum())} are scored: the loss weights can't be rebuilt")
    scale_fn = (lambda w, g: np.ones(w)) if kind in ("raw", "hgi") else R.chunk_scale
    kw = {k: s[k] for k in ("width", "gamma", "dim", "dropout", "lr", "weight_decay",
                            "batch_size", "max_epochs", "patience", "seed")}
    model, tf_, hist = M.train_fold(ds.X, ds.Y, u, train, np.array([], dtype=int),
                                    scale_fn=scale_fn, hidden=tuple(s["hidden"]),
                                    ladder=tuple(s["ladder"]), full_info=False,
                                    fixed_epochs=sel["ours"]["epochs"], **kw)
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(ckpt / "final.weights.h5"))
    np.savez(ckpt / "final_transforms.npz", **{k: v for k, v in tf_.items()})
    rows = np.concatenate([train, held])
    Z = np.zeros((len(ds.tracts), s["dim"]), np.float64)
    Z[rows] = M.embed(model, ds.X, rows, tf_)
    m = sel["ours"]["m"]
    P = R.fit_predict(Z, ds.Y[:, pos], train, held, (m, 1.0), sel["ours"]["alpha_index"],
                      alphas=r["alphas"], plain=True)
    return P, hist


def predict_idw(ds, pos, train, held, sel):
    from scipy.spatial import cKDTree
    import run_coordinate_baseline as CB
    ll = ds.tracts[["lat", "lon"]].to_numpy(float)
    tree = cKDTree(CB.to_xyz(ll[train, 0], ll[train, 1]))
    ks = sel["idw"]["k"]
    kmax = int(ks.max())
    chord, nbr = tree.query(CB.to_xyz(ll[held, 0], ll[held, 1]), k=max(kmax, 1))
    nbr, chord = nbr.reshape(len(held), -1), chord.reshape(len(held), -1)  # k=1 returns 1-D
    km = 2 * EARTH_KM * np.arcsin(np.minimum(chord / 2, 1.0))
    Yt = ds.Y[train][:, pos]
    P = np.full((len(held), len(pos)), np.nan)
    for k in np.unique(ks[ks > 0]):
        cols = np.flatnonzero(ks == k)
        P[:, cols] = CB.idw_predict(Yt[:, cols], nbr, km, sel["idw"]["power"], int(k))
    d1 = km[:, 0]
    return P, d1


# ---------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a, h in (("--mlp", "run_mlp.py CV run of the frozen design"),
                 ("--ridge-input", "run_poi_baseline.py on the MLP's input cache"),
                 ("--ridge-mind", "run_ridge_baseline.py on the MIND cache"),
                 ("--idw", "run_coordinate_baseline.py")):
        p.add_argument(a, type=Path, required=True, help=h)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check everything; read no held-out target")
    mode.add_argument("--final", action="store_true", help="the one-time held-out evaluation (D9)")
    p.add_argument("--rerun-reason", help="required for a second --final in the same --out-root")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=REPO_ROOT / "data" / "runs")
    args = p.parse_args(argv)
    if not (args.check or args.final):
        p.error("pass --check (safe: reads no held-out target) or --final (the one-time "
                "held-out evaluation, D9)")
    try:
        runs = {"mlp": load_run(args.mlp, "mlp"), "ridge_input": load_run(args.ridge_input, "ridge_input"),
                "ridge_mind": load_run(args.ridge_mind, "ridge_mind"), "idw": load_run(args.idw, "idw")}
        check_runs(runs)
        sel = select_all(runs)
        if args.final:
            prev = sorted(args.out_root.glob("*-heldout-eval-*/artifacts/report.txt")) if args.out_root.exists() else []
            if prev and not args.rerun_reason:
                raise EvalError(f"a held-out evaluation already exists ({prev[0].parent.parent.name}); "
                                "D9 runs it once. To rerun after a bug fix, pass --rerun-reason "
                                "'<what was fixed>' (recorded, and both runs get reported)")
        ds, dsm, pos, train, held, kind, paths = load_data(runs)
    except EvalError as e:
        sys.exit(f"heldout_eval: {e}")

    ids = runs["mlp"]["ids"]
    hl = runs["mlp"]["headline"]
    commit, dirty = git_commit(), git_dirty()
    regions = ds.tracts["region"].to_numpy(dtype=str)[held]
    pumas = ds.tracts["puma_id"].to_numpy(dtype=str)[held]
    plan = [f"Held-out-PUMA evaluation (D9, #49): {'FINAL' if args.final else 'check only'}",
            f"  our model: m = {sel['ours']['m']} (CV primary by ladder m: "
            + ", ".join(f"{m}:{v:.4f}" for m, v in sel["ours"]["cv_by_m"].items())
            + f"); refit for {sel['ours']['epochs']} epochs (median of CV best epochs "
              f"{sel['ours']['best_epochs']}); settings and seed from {runs['mlp']['path']}",
            f"  ridge on the same input: config {sel['ridge_input']['config']}",
            f"  chunked ridge on full MIND: config {sel['ridge_mind']['config']} (CV primary by "
            f"gamma: " + ", ".join(f"{g:g}:{v:.4f}" for g, v in sel["ridge_mind"]["cv_by_gamma"].items()) + ")",
            f"  IDW: k per target from {sorted(set(int(k) for k in sel['idw']['k'] if k > 0))}, "
            f"power {sel['idw']['power']:g}",
            f"  data: {len(train):,} training-pool tracts; {len(held):,} held-out tracts in "
            f"{len(set(pumas))} PUMAs; by region: "
            + ", ".join(f"{g} {int((regions == g).sum())}" for g in sorted(set(regions))),
            f"  {int(hl.sum())} headline variables (the primary metric); {len(ids)} targets scored",
            f"  code: commit {commit or 'unknown'}"
            + {True: " WITH UNCOMMITTED CHANGES", False: " (no uncommitted changes)", None: ""}[dirty]]
    if args.check:
        print("\n".join(plan) + "\n\nChecks passed. No held-out target was read. Run with "
              "--final for the evaluation (once).")
        return

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-heldout-eval-" + uuid.uuid4().hex[:6]
    out = args.out_root / run_id / "artifacts"
    out.mkdir(parents=True)
    Yh = ds.Y[held][:, pos]
    P = {}
    P["ours"], hist = refit_ours(ds, pos, train, held, runs, sel, kind, out / "checkpoints")
    P["ridge_input"] = R.fit_predict(ds.X, ds.Y[:, pos], train, held, sel["ridge_input"]["config"],
                                     sel["ridge_input"]["alpha_index"],
                                     alphas=runs["ridge_input"]["alphas"], plain=True)
    P["ridge_mind"] = R.fit_predict(dsm.X, ds.Y[:, pos], train, held, sel["ridge_mind"]["config"],
                                    sel["ridge_mind"]["alpha_index"], alphas=runs["ridge_mind"]["alphas"])
    P["idw"], dist = predict_idw(ds, pos, train, held, sel)

    w = runs["mlp"]["weights"]
    tr = ~runs["mlp"]["eval_only"]
    fams = (pd.read_csv(runs["mlp"]["art"] / "per_target.csv", dtype={"variable_id": str})
            .set_index("variable_id").loc[ids, "family"].to_numpy(dtype=str))
    res = {}
    for m in METHODS:
        r2, *_ = target_r2(P[m], Yh)
        res[m] = {"r2": r2, "primary": headline_mean(r2, hl),
                  "all": R.weighted_mean(np.where(tr, r2, np.nan), np.where(tr, w, 0.0)),
                  "family": {f: R.weighted_mean(r2[(fams == f) & tr], w[(fams == f) & tr])
                             for f in sorted(set(fams[tr]))}}
    sums = {m: block_sums(P[m], Yh, pumas) for m in METHODS}
    boot = bootstrap(sums, hl, args.n_boot, args.seed)
    reg = {m: {} for m in METHODS}
    for g in sorted(set(regions)):
        msk = regions == g
        for m in METHODS:
            reg[m][g] = headline_mean(target_r2(P[m][msk], Yh[msk])[0], hl)
    extra = sorted(set(regions) - set(CENSUS_REGIONS))
    if extra:
        sys.exit(f"heldout_eval: unexpected region names {extra}; expected {CENSUS_REGIONS}")
    regions_all = list(CENSUS_REGIONS)   # a region with no held-out tract counts against
    comps = {b: verdict(boot["ours"] - boot[b], reg["ours"], reg[b], regions_all)
             for b in METHODS[1:]}
    q = np.quantile(dist, [0.25, 0.5, 0.75])
    qbin = np.digitize(dist, q)
    dist_rows = []
    for i in range(4):
        msk = qbin == i
        row = {"quartile": i + 1, "km_from": float(dist[msk].min()) if msk.any() else np.nan,
               "km_to": float(dist[msk].max()) if msk.any() else np.nan, "n_tracts": int(msk.sum())}
        for m in METHODS:
            row[m] = headline_mean(target_r2(P[m][msk], Yh[msk])[0], hl) if msk.sum() >= 2 else np.nan
        dist_rows.append(row)
    met = all(c["beats"] for c in comps.values())

    def wcsv(name, rows):
        with open(out / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    wcsv("summary.csv", [{"method": m, "heldout_primary": res[m]["primary"],
                          "cv_primary": sel[m]["cv_primary"],
                          "gap_cv_minus_heldout": sel[m]["cv_primary"] - res[m]["primary"],
                          "heldout_all_targets": res[m]["all"],
                          **{f"heldout_{f}": v for f, v in res[m]["family"].items()}} for m in METHODS])
    wcsv("comparisons.csv", [{"baseline": b, "ours_minus_baseline": res["ours"]["primary"] - res[b]["primary"],
                              "boot_lo": c["lo"], "boot_hi": c["hi"], "boot_valid": c["n_valid"],
                              "region_wins": c["region_wins"], "beats": c["beats"]} for b, c in comps.items()])
    wcsv("regions.csv", [{"region": g, **{m: reg[m].get(g, np.nan) for m in METHODS},
                          "n_tracts": int((regions == g).sum())} for g in regions_all])
    wcsv("distance.csv", dist_rows)
    wcsv("per_target.csv", [{"variable_id": ids[j], "family": fams[j], "headline": bool(hl[j]),
                             "eval_only": bool(runs["mlp"]["eval_only"][j]),
                             **{m: res[m]["r2"][j] for m in METHODS}} for j in range(len(ids))])
    np.savez(out / "predictions.npz", geoid=ds.tracts["GEOID"].to_numpy(dtype=str)[held],
             target_ids=ids, truth=Yh.astype(np.float32),
             **{m: P[m].astype(np.float32) for m in METHODS})
    pd.DataFrame(hist).to_csv(out / "final_training_log.csv", index=False)

    L = plan + ["", f"Held-out PUMAs, primary metric (equal-weight mean R^2 over the {int(hl.sum())} "
                    "headline variables; SST around the held-out tracts' own mean):"]
    for m in METHODS:
        L.append(f"  {LABELS[m]:<30} held out {res[m]['primary']:.4f}   CV {sel[m]['cv_primary']:.4f}   "
                 f"all targets {res[m]['all']:.4f}   " + "  ".join(f"{f} {v:.4f}" for f, v in res[m]["family"].items()))
    L += ["", f"Ours against each baseline (paired PUMA-block bootstrap, {args.n_boot} resamples, "
              f"seed {args.seed}; region rule: >= 3 of 4):"]
    for b, c in comps.items():
        L.append(f"  vs {LABELS[b]:<28} {res['ours']['primary'] - res[b]['primary']:+.4f} "
                 f"[{c['lo']:+.4f}, {c['hi']:+.4f}]  regions won {c['region_wins']}/4  -> "
                 + ("BEATS" if c["beats"] else "does not beat"))
    L += ["", f"Criterion (iv): {'MET' if met else 'NOT MET'} (ours must beat all three).", "",
          "By Census region (primary metric):"]
    L += [f"  {g:<10} " + "  ".join(f"{m} {reg[m].get(g, np.nan):.4f}" for m in METHODS)
          + f"  ({int((regions == g).sum())} tracts)" for g in regions_all]
    L += ["", "By distance to the nearest training-pool tract (quartiles of held-out tracts):"]
    L += [f"  {d['km_from']:.1f}-{d['km_to']:.1f} km ({d['n_tracts']} tracts): "
          + "  ".join(f"{m} {d[m]:.4f}" for m in METHODS) for d in dist_rows]
    if args.rerun_reason:
        L += ["", f"RERUN: {args.rerun_reason}"]
    L += ["", f"Artifacts: {out}"]
    text = "\n".join(L)
    (out / "report.txt").write_text(text + "\n")
    info = {"run_id": run_id, "command": sys.argv if argv is None else ["heldout_eval.py", *map(str, argv)],
            "runs": {k: r["path"] for k, r in runs.items()}, "data": paths,
            "provenance": TR._provenance(runs["mlp"]["info"]),
            "selections": {m: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                               for k, v in sel[m].items()} for m in METHODS},
            "settings": runs["mlp"]["settings"], "n_boot": args.n_boot, "seed": args.seed,
            "git_commit": commit, "git_uncommitted_changes": dirty,
            "criterion_iv_met": met, "rerun_reason": args.rerun_reason}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    print(text)


if __name__ == "__main__":
    main()
