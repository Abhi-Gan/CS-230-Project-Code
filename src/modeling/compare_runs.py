#!/usr/bin/env python3
"""
compare_runs.py -- compares MLP runs that differ only in their training-target variant
(D12(b): the main design, pruned, against the comparisons all and reliability), with the
decision rule fixed in advance.

    python compare_runs.py --main ../../data/runs/<main (pruned) run id> \\
        --variant ../../data/runs/<all run id> --variant ../../data/runs/<reliability run id>

Every variant is scored on the same evaluation set (run_mlp.py scores only it; pruned
targets are never scored). Two target sets, each target weighted equally (D12(a)):
    decision   the kept training targets (data/processed/target_analysis/targets.csv) --
               the DECISION set: where the targets carry signal, and the same for every
               variant
    headline   the headline variables, evaluation-only subtotals included (if
               headline_variables.csv exists)
Metrics: the D6 curve's average height over log2 m on the ladder (the decision metric),
the mean R^2 over the small prefixes m <= 8, and R^2 at the largest ladder width.

Uncertainty is PAIRED: both runs use the same folds, so the jackknife leaves out each
fold in turn and recomputes the *difference*. That is much tighter than comparing two
separate standard errors, because fold-to-fold variation is shared.

Decision rule (fixed in advance): a variant replaces the main design only if it beats
it on the decision metric (decision set) by more than one paired SE, AND the same holds
for a second seed pair (rerun both with --seed 1 and compare again). Otherwise the main
design stays.

--max-m: only ladder widths up to this. Needed only if a model trains on fewer targets
than the embedding width (D2: later prefixes would be unconstrained); analyze_targets.py
falls back to all targets as the main design in that case, so this is rarely needed.

Refuses runs that aren't comparable: different targets, folds or probe widths, or a
partial run (held-out-fold alpha selection needs every fold).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ridge_cp as R  # noqa: E402

REPO_ROOT = HERE.parents[1]


class CompareError(RuntimeError):
    pass


def load_run(path: Path) -> dict:
    p = Path(path)
    p = p / "artifacts" if (p / "artifacts" / "scores.npz").exists() else p
    if not (p / "scores.npz").exists():
        raise CompareError(f"no scores.npz in {path}")
    sc = np.load(p / "scores.npz", allow_pickle=False)
    K = sc["SSE"].shape[0]
    run_folds = sc["run_folds"] if "run_folds" in sc.files else np.arange(K)
    if len(run_folds) < K:
        raise CompareError(f"{path} is a partial run (folds {list(run_folds)} of {K}); "
                           "comparisons need every fold")
    sel = R.select(sc["SSE"], sc["SST"])
    info = json.loads((p / "run_info.json").read_text()) if (p / "run_info.json").exists() else {}
    if (info.get("settings") or {}).get("holdout_family"):
        raise CompareError(f"{path} is a held-out-family run (D17): its held-out family is "
                           "scored but never trained, so D12's decision set would mix transfer "
                           "into the comparison; use transfer_report.py for rotations")
    return {"path": str(path), "sse": sel["heldout_sse"], "sst": sel["heldout_sst"],
            "widths": sc["widths"].astype(int), "ids": sc["target_ids"].astype(str),
            "eval_only": (sc["eval_only"].astype(bool) if "eval_only" in sc.files
                          else np.zeros(len(sc["target_ids"]), bool)),
            "folds": sc["folds"], "info": info}


def ladder_of(widths, max_m):
    lad = [int(m) for m in widths if m & (m - 1) == 0 and m <= max_m]
    if len(lad) < 2:
        raise CompareError(f"fewer than two ladder widths up to --max-m {max_m}")
    return lad


def metrics(sse, sst, widths, subset, lad):
    """(auc, small-m mean, R^2 at the largest ladder width) from per-fold held-out SSE/SST
    (K, W, V) over the folds given, equal weight per target in `subset`."""
    r2 = R.pooled_r2(np.nansum(sse, axis=0), np.nansum(sst, axis=0))       # (W, V)
    r2 = np.where(np.isfinite(sse).any(axis=0), r2, np.nan)
    pos = {int(m): i for i, m in enumerate(widths)}
    w = subset.astype(float)
    curve = np.array([R.weighted_mean(np.where(subset, r2[pos[m]], np.nan), w) for m in lad])
    xs = np.log2(np.array(lad, float))
    # trapezoid rule written out (np.trapz is deprecated in NumPy 2; np.trapezoid is 2.0+)
    auc = float(np.sum((curve[1:] + curve[:-1]) / 2 * np.diff(xs)) / (xs[-1] - xs[0]))
    small = float(np.mean([c for m, c in zip(lad, curve) if m <= 8]))
    return np.array([auc, small, curve[-1]])


def paired(main, var, subset, lad):
    """Point estimates for both runs, the difference, and its paired jackknife SE."""
    K = main["sse"].shape[0]
    a = metrics(main["sse"], main["sst"], main["widths"], subset, lad)
    b = metrics(var["sse"], var["sst"], var["widths"], subset, lad)
    d = []
    for g in range(K):
        keep = np.arange(K) != g
        d.append(metrics(var["sse"][keep], var["sst"][keep], var["widths"], subset, lad)
                 - metrics(main["sse"][keep], main["sst"][keep], main["widths"], subset, lad))
    d = np.array(d)
    se = np.sqrt((K - 1) / K * ((d - d.mean(axis=0)) ** 2).sum(axis=0))
    return a, b, b - a, se


def check_comparable(main, var):
    for key, what in (("ids", "targets"), ("widths", "probe widths")):
        if not np.array_equal(main[key], var[key]):
            raise CompareError(f"{var['path']} and {main['path']} have different {what}")
    if not np.array_equal(main["folds"], var["folds"]):
        raise CompareError(f"{var['path']} and {main['path']} used different CV folds (a "
                           "different split file?); a paired comparison needs the same folds")


def main_():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", type=Path, required=True,
                   help="the main-design run (run_mlp.py --train-targets main: pruned)")
    p.add_argument("--variant", type=Path, action="append", required=True,
                   help="a variant run (repeatable)")
    p.add_argument("--targets-csv", type=Path,
                   default=REPO_ROOT / "data/processed/target_analysis/targets.csv")
    p.add_argument("--headline", type=Path,
                   default=REPO_ROOT / "data/processed/selection/headline_variables.csv")
    p.add_argument("--max-m", type=int, default=10 ** 9,
                   help="use only ladder widths up to this (see the docstring)")
    a = p.parse_args()

    try:
        main = load_run(a.main)
        tab = pd.read_csv(a.targets_csv, dtype={"variable_id": str}).set_index("variable_id")
        absent = [v for v, e in zip(main["ids"], main["eval_only"]) if not e and v not in tab.index]
        if absent:
            raise CompareError(f"{len(absent)} run targets aren't in {a.targets_csv} "
                               f"(e.g. {absent[0]})")
        prune = tab["prune"].astype(str).str.lower().eq("true")
        keep = np.array([not e and v in tab.index and not prune[v]
                         for v, e in zip(main["ids"], main["eval_only"])])
        if not keep.any():
            raise CompareError("no kept training targets among the runs' scored targets")
        sets = {"decision": keep}
        if a.headline.exists():
            hv = set(pd.read_csv(a.headline, dtype={"variable_id": str})["variable_id"])
            h = np.isin(main["ids"], list(hv))
            if h.any():
                sets["headline"] = h
        lad = ladder_of(main["widths"], a.max_m)
        variants = [load_run(v) for v in a.variant]
        for v in variants:
            check_comparable(main, v)
    except CompareError as e:
        sys.exit(f"refused: {e}")

    names = ["D6 curve height", "mean R^2, m <= 8", f"R^2 at m = {lad[-1]}"]
    L = [f"Main: {a.main}", f"Ladder used: {lad}; {main['sse'].shape[0]} folds; paired "
                            "jackknife SEs over folds", ""]
    for v in variants:
        L.append(f"Variant: {v['path']}")
        L.append(f"  {'target set':<16}{'metric':<20}{'main':>8}{'variant':>9}{'diff':>9}"
                 f"{'paired SE':>11}{'diff/SE':>9}")
        verdict = None
        for sname, sub in sets.items():
            ma, va, d, se = paired(main, v, sub, lad)
            for i, nm in enumerate(names):
                z = d[i] / se[i] if se[i] > 0 else float("inf") * np.sign(d[i])
                label = f"{sname} ({int(sub.sum())})" if i == 0 else ""
                L.append(f"  {label:<16}{nm:<20}{ma[i]:>8.4f}{va[i]:>9.4f}{d[i]:>+9.4f}"
                         f"{se[i]:>11.4f}{z:>9.2f}")
            if sname == "decision":
                verdict = d[0] > se[0]
        L.append("  DECISION (decision set, D6 curve height): "
                 + ("beats the main design by more than 1 paired SE -> adopt only if a "
                    "second seed pair agrees" if verdict else
                    "does not beat the main design by more than 1 paired SE -> main design stays"))
        L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    main_()
