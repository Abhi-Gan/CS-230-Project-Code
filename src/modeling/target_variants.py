"""
target_variants.py -- which targets train the model and which are scored (D12(b)), read
from src/data_retrieval/analyze_targets.py's output for the same split.

    import target_variants as TV
    a = TV.load_analysis(args.target_analysis, split_file=args.split_file)
    u = TV.variant_weights(ids, "main", a, eval_only=~is_training)   # loss weights
    scored = TV.evaluation_mask(ids, a, eval_only=~is_training)      # evaluation set

Training-target variants (only the loss weights u change; Y keeps every target):
    main         the main design, decided by the analysis: "pruned", or "all" when pruning
                 would leave fewer training targets than the embedding width D (D2: the
                 later prefixes would be unconstrained), the fallback fixed in D12(b)
    pruned       u = 0 for targets the fixed rule prunes (reliability < 0.3, or a rare
                 rate: mean < 1% and more than half the tracts exactly zero), else 1
    all          u = 1 for every training target (the comparison)
    reliability  u = clip(reliability, 0, 1), 1 where it can't be computed (the comparison)
Evaluation-only targets (headline subtotals, D15) get u = 0 in every variant.

Held-out family (D17; run_mlp.py --holdout-family): any variant's u with every target of
one family set to 0 (holdout_weights below). The family stays in the evaluation set, so
the probes score how well the embedding transfers to variables it never trained on.

The evaluation set is the same for every variant, so the three compare: the targets the
analysis marks in_evaluation_set (the kept targets; all of them under the fallback) plus
the evaluation-only targets. Pruned targets are never scored, in validation or test.

Refuses (each would silently change what a variant means or what is scored):
    - an analysis computed on a different split file than the run's (by SHA-256);
    - an analysis that was a dry run;
    - a training target with no row in the analysis (it was computed for other targets);
    - weights that are all zero.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "data" / "processed" / "target_analysis"
VARIANTS = ("main", "pruned", "all", "reliability")


class VariantError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_analysis(analysis_dir: Path = DEFAULT_DIR, split_file: Path | None = None) -> dict:
    """The analysis's targets table (indexed by variable_id) and info, validated."""
    analysis_dir = Path(analysis_dir)
    info_p, tab_p = analysis_dir / "target_analysis_info.json", analysis_dir / "targets.csv"
    if not (info_p.exists() and tab_p.exists()):
        raise VariantError(f"no target analysis in {analysis_dir}: run "
                           "src/data_retrieval/analyze_targets.py on this split first")
    info = json.loads(info_p.read_text())
    if info.get("dry_run"):
        raise VariantError(f"{analysis_dir} holds a DRY RUN analysis; don't train on it")
    if split_file is not None and info["sha256"]["split_file"] != _sha256(Path(split_file)):
        raise VariantError(f"the target analysis in {analysis_dir} was computed on a different "
                           f"split file than {split_file}; rerun analyze_targets.py on this split")
    tab = pd.read_csv(tab_p, dtype={"variable_id": str}).set_index("variable_id")
    for c in ("prune", "in_evaluation_set"):
        if c in tab.columns:
            tab[c] = tab[c].astype(str).str.lower().eq("true")
    if "in_evaluation_set" not in tab.columns:      # an analysis from before D12(b)'s rewrite
        tab["in_evaluation_set"] = ~tab["prune"]
    return {"dir": analysis_dir, "table": tab, "info": info,
            "main_design": info.get("main_design", "pruned"),
            "targets_csv_sha256": _sha256(tab_p)}


def _rows(ids, a, eval_only):
    ids = [str(v) for v in ids]
    eo = np.zeros(len(ids), bool) if eval_only is None else np.asarray(eval_only, bool)
    tab = a["table"]
    absent = [v for v, e in zip(ids, eo) if not e and v not in tab.index]
    if absent:
        raise VariantError(f"{len(absent)} training targets have no row in the target analysis "
                           f"(e.g. {absent[0]}); rerun analyze_targets.py on the current "
                           "variables.csv")
    return ids, eo, tab


def resolve(variant: str, a: dict | None) -> str:
    if variant not in VARIANTS:
        raise VariantError(f"unknown variant {variant!r}; use one of {VARIANTS}")
    if variant == "main":
        if a is None:
            raise VariantError("the main design needs the target analysis")
        return a["main_design"]
    return variant


def variant_weights(ids, variant: str, a: dict | None, eval_only=None) -> np.ndarray:
    """Loss weights u (float32, aligned with ids). a: load_analysis()'s result (may be None
    only for variant "all")."""
    v = resolve(variant, a)
    if v == "all" and a is None:
        u = np.ones(len(ids))
        eo = np.zeros(len(ids), bool) if eval_only is None else np.asarray(eval_only, bool)
    else:
        ids, eo, tab = _rows(ids, a, eval_only)
        tr = [i for i, e in zip(ids, eo) if not e]
        u = np.zeros(len(ids))
        if v == "all":
            vals = np.ones(len(tr))
        elif v == "reliability":
            vals = tab.loc[tr, "weight_reliability"].to_numpy(dtype=float)
        else:
            vals = np.where(tab.loc[tr, "prune"].to_numpy(bool), 0.0, 1.0)
        u[~eo] = vals
    u[eo] = 0.0
    if not (u > 0).any():
        raise VariantError(f"variant {variant!r} gives every target weight 0")
    return u.astype(np.float32)


def holdout_weights(u, families, family: str):
    """A held-out-family rotation's loss weights (D17): u with every target of `family` set
    to 0, every other weight unchanged. families: each loaded target's family, aligned with
    u. Returns (weights, mask of the family's targets).

    Refuses a family no loaded target belongs to (a typo, or one dropped by
    --exclude-family), a family none of whose targets has a positive weight (holding it
    out would change nothing, so the run would silently be the all-families run), and a
    result with no positive weight left."""
    u = np.array(u, dtype=np.float32, copy=True)
    fam = np.asarray(families).astype(str)
    if fam.shape != u.shape:
        raise VariantError(f"internal error: {len(fam)} target families for {len(u)} loss weights")
    known = sorted(set(fam.tolist()))
    if family not in known:
        raise VariantError(f"--holdout-family {family!r} matches no loaded target family; "
                           f"families are {known}")
    held = fam == family
    if not (u[held] > 0).any():
        raise VariantError(f"no target of family {family!r} has a positive loss weight in this "
                           "variant, so holding it out would change nothing")
    u[held] = 0.0
    if not (u > 0).any():
        raise VariantError(f"holding out {family!r} leaves no target with a positive loss weight")
    return u, held


def evaluation_mask(ids, a: dict, eval_only=None) -> np.ndarray:
    """Which targets are scored: the analysis's in_evaluation_set for training targets,
    and every evaluation-only target."""
    ids, eo, tab = _rows(ids, a, eval_only)
    m = np.ones(len(ids), bool)
    tr = ~eo
    m[tr] = tab.loc[[i for i, e in zip(ids, eo) if not e], "in_evaluation_set"].to_numpy(bool)
    return m
