#!/usr/bin/env python3
"""
predict_tracts.py -- per-tract predictions for a finished run_mlp.py run, for error
analysis (maps, correlation with tract area, slicing by family) that the run's own saved
summary.csv/scores.npz can't answer, since those only hold statistics already aggregated
over tracts.

Reuses the run's own checkpoints (checkpoints/fold<f>.weights.h5,
fold<f>_transforms.npz) and mlp.py's own predict() -- no retraining, and no
reimplementation of the input/target standardization, so this can't drift from what the
run actually did.

Library use (a notebook -- the main point of this module):
    import predict_tracts as PT
    run = PT.load_run("../../data/runs/<run id>")
    model, tf_ = PT.load_fold_model(run, fold=0)
    rows = PT.fold_rows(run, fold=0)                  # {"train", "early_stop", "val"}
    P, Y = PT.predict(run, model, tf_, rows["val"])    # (n, len(run.cols)) each, original units
    # run.geoid[...], run.family, run.weights, run.target_ids line up with P/Y's columns/rows
    # for whatever you're building: a map, an area correlation, a family slice, a residual
    # correlogram (reuse correlogram.py), specific worst-case tracts, ...

CLI use (a quick default dump, one row per tract/fold/role):
    python predict_tracts.py --run ../../data/runs/<run id>
    artifacts/tract_errors.csv            GEOID, fold, role, n_observed, weighted_sq_error
    artifacts/tract_errors_by_family.csv  + family
(the D12 report-weighted mean squared error, renormalized over each tract's observed
targets; R^2 isn't meaningful for a single tract, since it needs variance across many)

For each fold f, three row sets, from the split file's roles (run_common.fold_setup):
"train" (the fit rows, in-sample), "early_stop" (the fold's early-stopping rows) and
"val" (cv_fold == f, the genuinely held-out rows -- what the run's own R^2 is computed
from). A tract appears once under "val" (its own fold) and under "train" for every other
fold whose model fit on it.

Caveat: for a non-full-info run, these predictions come from the MLP's own widest head
(the last ladder prediction, m = --dim), not from the ridge probe fit on the frozen
embedding that the run's own summary.csv/per_target.csv R^2 is actually scored with
(U5). The two are close but not identical models. Fine for error *patterns* (maps,
family slices, train/val comparison); don't quote this as reproducing the official R^2.

Exploratory tooling, not a reported result: slicing by many things after the fact
(area, family, region, ...) is hypothesis-generating, not a pre-registered test like the
D-numbered decisions in docs/design-decisions.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import run_common as C  # noqa: E402
from run_ridge_baseline import parse_list  # noqa: E402


@dataclass
class Run:
    dir: Path
    info: dict
    full_info: bool
    ds: "D.Dataset"
    rows: np.ndarray       # absolute indices into ds.tracts/X/Y: the training pool
    folds: np.ndarray      # cv_fold per entry of `rows`
    fs: dict               # run_common.fold_setup(ds, rows)
    geoid: np.ndarray      # GEOID per entry of `rows`
    cols: np.ndarray       # column indices into ds.Y/ds.targets: the scored is_training targets
    weights: np.ndarray    # D12 report weight per entry of `cols`, sums to 1
    family: np.ndarray     # family label per entry of `cols`
    target_ids: np.ndarray  # variable_id per entry of `cols`


def _local_path(recorded: str, default: Path) -> Path:
    """The run's recorded path if it exists here too (e.g. the same machine that made the
    run), else this repo's current default -- a run made on EC2 records EC2's absolute
    paths, which don't exist on another machine even when the same file does, at the
    project's normal relative location."""
    p = Path(recorded)
    if p.exists():
        return p
    print(f"  (using local default {default}, not the run's recorded {p})")
    return default


def load_run(run_dir) -> Run:
    """Reloads the dataset a run was made on and lines its scored targets up with the
    run's saved scores.npz, so predictions/targets/weights/family all share one column
    order (run.cols) and one row order (run.rows). Falls back to this repo's default
    data paths for any recorded path that doesn't exist on this machine (see
    _local_path) -- only safe if this machine's data/processed is the same build the run
    used; load_run checks the tract count below as one guard against a mismatch."""
    run_dir = Path(run_dir)
    art = run_dir / "artifacts"
    info = json.loads((art / "run_info.json").read_text())
    sc = np.load(art / "scores.npz", allow_pickle=False)
    d = info["data"]
    default_split = D.REPO_ROOT / "data" / "processed" / "splits" / "splits.parquet"
    ds = D.load_dataset(_local_path(d["split"]["path"], default_split),
                       tracts_path=_local_path(d["tracts"], D.DEFAULT_TRACTS),
                       variables_path=_local_path(d["variables"], D.DEFAULT_VARIABLES),
                       cache_path=_local_path(d["cache"], D.DEFAULT_CACHE),
                       exclude_families=d.get("exclude_families", []),
                       weights=info.get("report_weights", "uniform"),
                       allow_incomplete_build="--allow-incomplete-build" in info["command"])
    recorded_sha = d.get("sha256") or {}
    mismatched = [k for k, h in recorded_sha.items() if k in ds.info.get("sha256", {})
                 and ds.info["sha256"][k] != h]
    if mismatched:
        print(f"  WARNING: local {mismatched} differ (by SHA-256) from what this run was "
             "trained on -- predictions below may not match the model's actual training "
             "data. Re-sync data/processed from s3://cs-230-data/processed/ if unsure.")
    rows = ds.rows("train")
    if len(rows) != len(sc["folds"]):
        raise ValueError(f"{run_dir}: {len(rows)} training-pool tracts now vs "
                         f"{len(sc['folds'])} when the run was made -- rebuild the split, or "
                         "point at a run made on the data currently in data/processed")

    by_id = ds.targets["variable_id"].to_numpy(dtype=str)
    pos = pd.Index(by_id).get_indexer(sc["target_ids"].astype(str))
    if (pos < 0).any():
        raise ValueError(f"{run_dir}: {int((pos < 0).sum())} scored targets aren't in the "
                         "current variables.csv")
    is_tr = ds.targets.iloc[pos]["is_training"].to_numpy(bool)
    cols, w = pos[is_tr], sc["weights"][is_tr]
    fam = ds.targets.iloc[pos]["family"].to_numpy()[is_tr]

    return Run(dir=run_dir, info=info, full_info=info.get("model") == "full_info", ds=ds,
              rows=rows, folds=sc["folds"], fs=C.fold_setup(ds, rows),
              geoid=ds.tracts["GEOID"].to_numpy()[rows], cols=cols, weights=w / w.sum(),
              family=fam, target_ids=by_id[cols])


def fold_rows(run: Run, fold: int) -> dict:
    """{"train", "early_stop", "val"} -> absolute row indices into run.ds (tracts/X/Y),
    for fold f's model: the fit rows, the early-stopping rows, and cv_fold == f (the
    genuinely held-out rows). Only non-empty roles are included."""
    idx = {"train": run.fs["mlp_fit"][fold], "early_stop": run.fs["mlp_stop"][fold],
          "val": np.flatnonzero(run.folds == fold)}
    return {role: run.rows[rel] for role, rel in idx.items() if len(rel)}


def load_fold_model(run: Run, fold: int):
    """Rebuilds fold f's trained model from its checkpoint (imports TensorFlow). Returns
    (model, transforms) for predict()."""
    import mlp as M
    s, hidden = run.info["settings"], tuple(run.info["settings"]["hidden"])
    n_all = run.ds.Y.shape[1]
    model = (M.FullInfoMLP(n_all, hidden, s["dropout"]) if run.full_info
            else M.MatryoshkaMLP(n_all, hidden, s["dim"], tuple(s["ladder"]), s["dropout"]))
    model(np.zeros((1, s["width"]), np.float32))  # build before loading weights
    model.load_weights(str(run.dir / "checkpoints" / f"fold{fold}.weights.h5"))
    tf_ = dict(np.load(run.dir / "checkpoints" / f"fold{fold}_transforms.npz"))
    tf_["width"] = s["width"]  # a plain int, not an ndarray, so run_mlp.py's savez dropped it
    return model, tf_


def predict(run: Run, model, transforms: dict, abs_rows: np.ndarray):
    """(P, Y): the model's predictions and the true values, both (len(abs_rows),
    len(run.cols)), in the targets' own units, restricted to the run's scored
    is_training targets (run.cols/run.family/run.weights/run.target_ids). Y is NaN where
    missing; P is never NaN."""
    import mlp as M
    P = M.predict(model, run.ds.X, abs_rows, transforms)[:, run.cols]
    Y = run.ds.Y[abs_rows][:, run.cols]
    return P, Y


def weighted_row_error(resid2: np.ndarray, obs: np.ndarray, w: np.ndarray):
    """Per-row (tract) weighted mean squared error, renormalizing w over each row's
    observed columns only. resid2, obs: (n, V); w: (V,) summing to 1 over all V. NaN
    where a row has no observed, positively-weighted column."""
    ww = obs * w[None, :]
    denom = ww.sum(axis=1)
    num = (ww * resid2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = num / denom
    return np.where(denom > 0, err, np.nan), obs.sum(axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="data/runs/<run id> directory")
    p.add_argument("--folds", help="comma-separated folds (default: every fold the run covered)")
    p.add_argument("--out", type=Path, help="output directory (default: <run>/artifacts)")
    args = p.parse_args()

    run = load_run(args.run)
    out = args.out or (args.run / "artifacts")
    out.mkdir(parents=True, exist_ok=True)
    run_folds = parse_list(args.folds, int) or list(np.load(args.run / "artifacts" / "scores.npz")
                                                     ["run_folds"])
    families = sorted(set(run.family))
    overall_rows, family_rows = [], []
    for f in run_folds:
        print(f"fold {f}: loading checkpoint, predicting", flush=True)
        model, tf_ = load_fold_model(run, f)
        for role, abs_rows in fold_rows(run, f).items():
            P, Y = predict(run, model, tf_, abs_rows)
            obs = np.isfinite(Y)
            resid2 = np.where(obs, (P - np.where(obs, Y, 0.0)) ** 2, 0.0)
            err, n_obs = weighted_row_error(resid2, obs, run.weights)
            g = run.ds.tracts["GEOID"].to_numpy()[abs_rows]
            overall_rows += [{"GEOID": gi, "fold": f, "role": role, "n_observed": int(n),
                              "weighted_sq_error": e}
                             for gi, n, e in zip(g, n_obs, err)]
            for fam_name in families:
                m = run.family == fam_name
                fe, fn = weighted_row_error(resid2[:, m], obs[:, m],
                                            run.weights[m] / run.weights[m].sum())
                family_rows += [{"GEOID": gi, "fold": f, "role": role, "family": fam_name,
                                 "n_observed": int(n), "weighted_sq_error": e}
                                for gi, n, e in zip(g, fn, fe)]

    pd.DataFrame(overall_rows).to_csv(out / "tract_errors.csv", index=False)
    pd.DataFrame(family_rows).to_csv(out / "tract_errors_by_family.csv", index=False)
    print(f"Wrote {len(overall_rows):,} rows to {out / 'tract_errors.csv'}")
    print(f"Wrote {len(family_rows):,} rows to {out / 'tract_errors_by_family.csv'}")


if __name__ == "__main__":
    main()
