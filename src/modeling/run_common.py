"""
run_common.py -- what run_ridge_baseline.py and run_mlp.py share, so the baseline and the
model are always scored on the same targets and folds.

    targets   which targets are scored (the evaluation set, D12(b)): the kept training
              targets of analyze_targets.py's output for this split (all of them under its
              fallback), plus the evaluation-only headline subtotals (D15). Pruned targets
              are never scored. --all-targets skips the analysis and scores every training
              target: development runs only, and the report says so.
    folds     the split file's per-fold roles (D14): ridge, and the probes on the MLP's
              embedding, fit on fit + stop + stop_gap and never on gap (the fold buffer);
              the MLP fits on fit and stops early on stop.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import target_variants as TV


def add_target_args(p, default_variant=None):
    p.add_argument("--target-analysis", type=Path, default=TV.DEFAULT_DIR,
                   help="analyze_targets.py's output for this split: the evaluation set, and "
                        "the main design's loss weights")
    p.add_argument("--all-targets", action="store_true",
                   help="DEVELOPMENT ONLY: score every training target without reading the "
                        "target analysis (not the evaluation set; not for reporting)")
    if default_variant:
        p.add_argument("--train-targets", choices=list(TV.VARIANTS), default=default_variant,
                       help="training-target variant (D12(b)): main (the analysis's main "
                            "design: pruned, or all under its fallback), pruned, all, reliability")


def target_setup(ds, args, variant=None) -> dict:
    """Evaluation columns, loss weights (if variant), and provenance for run_info."""
    ids = ds.targets["variable_id"].to_numpy(dtype=str)
    eval_only = ~ds.targets["is_training"].to_numpy(bool)
    try:
        if args.all_targets:
            if variant not in (None, "all"):
                sys.exit("--all-targets runs only with --train-targets all (the other variants "
                         "need the target analysis)")
            a, mask = None, np.ones(len(ids), bool)       # everything loaded
            label = "DEVELOPMENT: every training target (no target analysis; not for reporting)"
        else:
            a = TV.load_analysis(args.target_analysis, split_file=args.split_file)
            mask = TV.evaluation_mask(ids, a, eval_only=eval_only)
            label = (f"evaluation set: {int((mask & ~eval_only).sum())} kept training targets"
                     + (f" + {int((mask & eval_only).sum())} evaluation-only headline targets"
                        if (mask & eval_only).any() else "")
                     + f" (target analysis {args.target_analysis}; main design "
                       f"{a['main_design']})")
        u = TV.variant_weights(ids, variant, a, eval_only=eval_only) if variant else None
        resolved = TV.resolve(variant, a) if variant else None
    except TV.VariantError as e:
        sys.exit(f"targets: {e}")
    cols = np.flatnonzero(mask)
    w = ds.targets["weight"].to_numpy(dtype=float)[cols]   # 0 for evaluation-only targets
    w = w / w.sum()                                        # renormalized over the scored ones
    return {"cols": cols, "ids": ids[cols], "eval_only": eval_only[cols], "u": u, "weights": w,
            "variant": resolved, "label": label,
            "headline": ds.targets["is_headline"].to_numpy(bool)[cols],
            "provenance": None if a is None else {
                "dir": str(a["dir"]), "targets_csv_sha256": a["targets_csv_sha256"],
                "main_design": a["main_design"]}}


def fold_setup(ds, rows: np.ndarray) -> dict:
    """Per-fold masks over the training-pool rows, from the split file's roles."""
    try:
        R = ds.fold_roles(rows)
    except Exception as e:  # noqa: BLE001 -- data.LoadError, with its message
        sys.exit(str(e))
    K = R.shape[1]
    return {"roles": R, "K": K,
            "gap": [R[:, f] == "gap" for f in range(K)],
            "mlp_fit": [np.flatnonzero(R[:, f] == "fit") for f in range(K)],
            "mlp_stop": [np.flatnonzero(R[:, f] == "stop") for f in range(K)]}


def headline_mean(values: np.ndarray, setup: dict) -> float:
    """Equal-weight mean over the scored headline variables (NaN if none)."""
    v = np.asarray(values)[setup["headline"]]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")
