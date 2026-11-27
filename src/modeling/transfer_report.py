#!/usr/bin/env python3
"""
transfer_report.py -- the held-out-family analysis (D17): does the embedding carry
information about a family of variables it was never trained on?

Inputs, all on the same split, folds, evaluation set and input cache:
    --all       run_mlp.py, every family trained (the reference)
    --holdout   run_mlp.py --holdout-family F, one per rotation (repeatable; normally one
                per family). Each must be the --all run with F's loss weights set to 0 and
                nothing else changed
    --ridge     plain ridge on the same input the MLP read (run_poi_baseline.py on that
                cache, or run_ridge_baseline.py with the MLP's width and gamma)

    python transfer_report.py --all ../../data/runs/<all-families run> \\
        --holdout ../../data/runs/<...-heldout-demographics-...> \\
        --holdout ../../data/runs/<...-heldout-economic-...> \\
        --holdout ../../data/runs/<...-heldout-housing-...> \\
        --ridge ../../data/runs/<ridge run on the same cache>

What it reports (D17, fixed before any held-out-family run), per rotation F, on the
validation folds, over F's kept training targets with the report weights (uniform):
    transfer    E_-F(F), the held-out embedding's probe R^2 at the comparison width m*,
                against plain ridge on the full input for F
    retention   E_-F(F) against E_all(F), the all-families embedding at m*: the ratio and
                the difference
    reading     E_-F(F) - ridge, by its paired SE: > +1 SE "beats ridge" (the embedding
                learned features that help variables it never saw); within +-1 SE
                "matches ridge" (it kept the input's linear information about F in m*
                dimensions without supervision); < -1 SE "falls short of ridge" (the
                bottleneck specialized to the training families). All three are results;
                nothing is tuned on them.
Also: the families still trained, held-out run vs all-families run (what holding F out
cost them); R^2 curves over the ladder; F's headline variables one by one; and per
variable, transfer R^2 against the variable's highest |Spearman rho| with any of the
rotation's training targets (training tracts only, no model), summarized by a Spearman
correlation whose 95% interval comes from resampling whole tables (cells of one table
share a denominator; as in D16).

Comparison width m*: the widest ladder prefix no wider than every rotation's
training-target count. A linear head from an m-prefix to V targets has rank <= V (D2), so
a wider prefix has directions no training loss checks; they can carry leftover input
information a probe on the held-out family could use, which would inflate transfer for
reasons unrelated to what the census supervision taught. With fewer rotations than
families, m* uses only the rotations given, and the report says PROVISIONAL.

All uncertainty is a jackknife over the CV folds; every difference is PAIRED (same folds,
the difference recomputed with each fold left out; ceiling_check.paired). Held-out PUMAs
are never read.

Refuses runs that aren't comparable: a partial run; different targets, folds, report
weights, split, input cache, tracts, variables, target analysis or training-target
variant; a rotation whose settings differ from --all in anything but the held-out family,
or whose loss weights differ from --all anywhere but on that family; the same family
twice; an --all run that holds a family out; a ridge run on another input, on folds
without the fold buffer, or without the MLP's input configuration; and, for the
per-variable correlation, local data that can't be loaded or whose split, tract file or
variables.csv differ by SHA-256 from the runs'. The data files are the first paths the
rotations (then --all) recorded that exist on this machine, else the repo's defaults, so
an --all run made on a teammate's machine works as long as the files match.

Output, in data/runs/<UTC>-transfer-<id>/artifacts/ (--out-root):
    report.txt               the summary
    transfer_summary.csv     one row per rotation: the numbers above
    transfer_curves.csv      per rotation and ladder m: E_-F(F), E_all(F), ridge, trained
    transfer_per_target.csv  per held-out target: R^2 of each model at m*, max |rho| and the
                             training target attaining it
    transfer.svg             R^2 against m per rotation: held out solid, all families
                             dashed, ridge dotted, m* marked
    run_info.json            the inputs, their hashes and the settings checked
--no-correlation skips the per-variable correlation (it loads the data; the rest reads
only the runs' artifacts).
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
import ceiling_check as CC  # noqa: E402
import ridge_cp as R  # noqa: E402

REPO_ROOT = HERE.parents[1]


class TransferError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------
# loading and checks
# ---------------------------------------------------------------------------------------
def _artifacts(path: Path) -> Path:
    p = Path(path)
    p = p / "artifacts" if (p / "artifacts" / "scores.npz").exists() else p
    if not (p / "scores.npz").exists():
        raise TransferError(f"no scores.npz in {path}")
    if not (p / "run_info.json").exists():
        raise TransferError(f"no run_info.json in {path}")
    return p


def _not_partial(sc, path):
    K = sc["SSE"].shape[0]
    run_folds = sc["run_folds"] if "run_folds" in sc.files else np.arange(K)
    if len(run_folds) < K:
        raise TransferError(f"{path} is a partial run (folds {list(run_folds)} of {K}); "
                            "the comparison needs every fold")


def load_mlp(path: Path) -> dict:
    """A run_mlp.py Matryoshka run: held-out-fold-selected per-fold SSE/SST (K, W, V) and
    what the checks need."""
    p = _artifacts(path)
    sc = np.load(p / "scores.npz", allow_pickle=False)
    if "configs" in sc.files or "config" in sc.files:
        raise TransferError(f"{path} is a ridge run, not a run_mlp.py run")
    if "full_info" in sc.files:
        raise TransferError(f"{path} is a full-information run (no embedding to probe)")
    _not_partial(sc, path)
    info = json.loads((p / "run_info.json").read_text())
    ids = sc["target_ids"].astype(str)
    pt = (pd.read_csv(p / "per_target.csv", dtype={"variable_id": str, "table": str})
          .set_index("variable_id"))
    missing = [v for v in ids if v not in pt.index]
    if missing:
        raise TransferError(f"{path}: per_target.csv lacks scored targets (e.g. {missing[0]})")
    sel = R.select(sc["SSE"], sc["SST"])
    settings = info.get("settings") or {}
    return {"path": str(path), "info": info, "settings": settings,
            "holdout": settings.get("holdout_family"),
            "sse": sel["heldout_sse"], "sst": sel["heldout_sst"],
            "widths": sc["widths"].astype(int), "ids": ids,
            "eval_only": sc["eval_only"].astype(bool), "headline": sc["headline"].astype(bool),
            "weights": sc["weights"].astype(float), "loss_weights": sc["loss_weights"].astype(float),
            "folds": sc["folds"], "families": pt.loc[ids, "family"].to_numpy(dtype=str),
            "tables": pt.loc[ids, "table"].to_numpy(dtype=str),
            "n_loss": int(info["n_targets_in_loss"]),
            "ladder": [int(m) for m in settings.get("ladder", [])]}


def load_ridge(path: Path, width: int, gamma: float) -> dict:
    """A plain-ridge run (run_poi_baseline.py: one configuration) or a chunked-ridge run
    (run_ridge_baseline.py: several), at the MLP's input configuration (width, gamma)."""
    p = _artifacts(path)
    sc = np.load(p / "scores.npz", allow_pickle=False)
    if "config" in sc.files:
        configs = [tuple(np.asarray(sc["config"], float).tolist())]
    elif "configs" in sc.files:
        configs = [tuple(c) for c in np.asarray(sc["configs"], float).tolist()]
    else:
        raise TransferError(f"{path} is not a ridge run (no configuration in scores.npz)")
    _not_partial(sc, path)
    info = json.loads((p / "run_info.json").read_text())
    if not info.get("fold_buffer", False):
        raise TransferError(f"{path} was not scored on the split file's buffered folds (its "
                            "fold_buffer is off); the MLP's probes are, so rerun it with them")
    hit = [i for i, (w, g) in enumerate(configs) if int(w) == int(width) and np.isclose(g, gamma)]
    if len(hit) != 1:
        raise TransferError(f"{path} has no configuration at the MLP's input (width {width}, "
                            f"gamma {gamma:g}); it has {[(int(w), g) for w, g in configs]}")
    sel = R.select(sc["SSE"], sc["SST"])
    c = hit[0]
    return {"path": str(path), "info": info, "config": (int(width), float(gamma)),
            "sse": sel["heldout_sse"][:, c], "sst": sel["heldout_sst"][:, c],
            "ids": sc["target_ids"].astype(str), "eval_only": sc["eval_only"].astype(bool),
            "weights": sc["weights"].astype(float), "folds": sc["folds"]}


def _provenance(info: dict) -> dict:
    d = info.get("data") or {}
    sha = d.get("sha256") or {}
    return {"split": (d.get("split") or {}).get("sha256"), "cache": sha.get("cache"),
            "tracts": sha.get("tracts"), "variables": sha.get("variables"),
            "target_analysis": (info.get("target_analysis") or {}).get("targets_csv_sha256"),
            "report_weights": info.get("report_weights", (d.get("weights")))}


def _same_scoring(ref, other):
    for key, what in (("ids", "targets"), ("eval_only", "evaluation-only flags"),
                      ("folds", "CV folds (a different split file?)")):
        if not np.array_equal(ref[key], other[key]):
            raise TransferError(f"{other['path']} and {ref['path']} have different {what}")
    if not np.allclose(ref["weights"], other["weights"]):
        raise TransferError(f"{other['path']} and {ref['path']} used different report weights")
    pa, pb = _provenance(ref["info"]), _provenance(other["info"])
    for k, what in (("split", "split file"), ("cache", "input cache"), ("tracts", "tract file"),
                    ("variables", "variables.csv"), ("target_analysis", "target analysis"),
                    ("report_weights", "report weights")):
        if pa[k] != pb[k]:
            raise TransferError(f"{other['path']} and {ref['path']} differ in their {what} "
                                f"({pb[k]} vs {pa[k]})")


def check_rotation(all_run: dict, ho: dict):
    """A rotation must be the --all run with one family's loss weights set to 0."""
    _same_scoring(all_run, ho)
    F = ho["holdout"]
    if not F:
        raise TransferError(f"--holdout {ho['path']} holds no family out (run it with "
                            "run_mlp.py --holdout-family)")
    keys = set(all_run["settings"]) | set(ho["settings"])
    diff = sorted(k for k in keys - {"holdout_family"}
                  if all_run["settings"].get(k) != ho["settings"].get(k))
    for k in ("train_targets", "report_weights"):
        if all_run["info"].get(k) != ho["info"].get(k):
            diff.append(k)
    if diff:
        raise TransferError(f"{ho['path']} differs from --all {all_run['path']} in {diff}, not "
                            "only in the held-out family: rerun one so only that differs")
    if not np.array_equal(all_run["widths"], ho["widths"]):
        raise TransferError(f"{ho['path']} and {all_run['path']} have different probe widths")
    held = all_run["families"] == F
    if not (held & ~all_run["eval_only"]).any():
        raise TransferError(f"family {F} has no scored training target in {all_run['path']}")
    if not np.allclose(ho["loss_weights"][~held], all_run["loss_weights"][~held]):
        raise TransferError(f"{ho['path']}'s loss weights differ from --all's outside family {F}")
    if (ho["loss_weights"][held] != 0).any():
        raise TransferError(f"{ho['path']} gives family {F}'s targets a nonzero loss weight")
    n_zeroed = int((ho["info"].get("holdout") or {}).get("n_zeroed", -1))
    if n_zeroed < 1 or all_run["n_loss"] - n_zeroed != ho["n_loss"]:
        raise TransferError(f"{ho['path']}: {ho['n_loss']} training targets, but --all has "
                            f"{all_run['n_loss']} and the rotation zeroed {n_zeroed}")


def check_ridge(all_run: dict, ridge: dict):
    _same_scoring(all_run, ridge)


def comparison_width(ladder, n_loss_by_family: dict) -> int:
    """The widest ladder prefix no wider than every rotation's training-target count."""
    cap = min(n_loss_by_family.values())
    ok = [m for m in ladder if m <= cap]
    if not ok:
        raise TransferError(f"no ladder width is at most {cap}, the smallest rotation's "
                            "training-target count")
    return max(ok)


# ---------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------
def reading(diff: float, se: float) -> str:
    """D17's fixed reading of E_-F(F) - ridge against its paired SE (the boundary, exactly
    one SE, counts as matching)."""
    if not (np.isfinite(diff) and np.isfinite(se)):
        return "undetermined (no SE)"
    if diff > se:
        return "beats ridge"
    if diff < -se:
        return "falls short of ridge"
    return "matches ridge"


def _patterns(obs: np.ndarray):
    """Columns grouped by missingness pattern: [(row mask, column indices), ...]."""
    if obs.shape[1] == 0:
        return []
    keys, inv = np.unique(obs.T, axis=0, return_inverse=True)
    inv = np.ravel(inv)
    return [(keys[k], np.flatnonzero(inv == k)) for k in range(len(keys))]


def spearman_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Spearman rho between every column of A and every column of B (rows: tracts), each
    pair over exactly the rows where both are observed, ranks recomputed on those rows
    (average ranks for ties). NaN for a pair with < 3 shared rows or a constant column."""
    from scipy.stats import rankdata
    out = np.full((A.shape[1], B.shape[1]), np.nan)
    for ma, ca in _patterns(np.isfinite(A)):
        for mb, cb in _patterns(np.isfinite(B)):
            both = ma & mb
            if both.sum() < 3:
                continue
            ra = rankdata(A[np.ix_(both, ca)], axis=0)
            rb = rankdata(B[np.ix_(both, cb)], axis=0)
            ra -= ra.mean(axis=0)
            rb -= rb.mean(axis=0)
            na, nb = np.sqrt((ra ** 2).sum(axis=0)), np.sqrt((rb ** 2).sum(axis=0))
            with np.errstate(invalid="ignore", divide="ignore"):
                rho = (ra.T @ rb) / np.outer(na, nb)
            out[np.ix_(ca, cb)] = np.where(np.outer(na, nb) > 0, rho, np.nan)
    return out


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def table_bootstrap(x, y, tables, n_boot: int, seed: int):
    """Spearman(x, y) and a 95% percentile interval from resampling whole tables with
    replacement (D16). Returns (rho, lo, hi, n_valid_resamples)."""
    x, y, tables = np.asarray(x, float), np.asarray(y, float), np.asarray(tables).astype(str)
    ok = np.isfinite(x) & np.isfinite(y)
    rho = spearman(x, y)
    uniq = np.unique(tables[ok])
    if len(uniq) < 2 or not np.isfinite(rho):
        return rho, float("nan"), float("nan"), 0
    members = {t: np.flatnonzero(ok & (tables == t)) for t in uniq}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([members[t] for t in rng.choice(uniq, size=len(uniq))])
        s = spearman(x[idx], y[idx])
        if np.isfinite(s):
            stats.append(s)
    if not stats:
        return rho, float("nan"), float("nan"), 0
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return rho, float(lo), float(hi), len(stats)


def _mean_se(sse, sst, w):
    """Weighted mean pooled R^2, its fold-jackknife SE, and the per-target pooled R^2."""
    r2 = CC.pooled(sse, sst, np.ones(sse.shape[0], bool))
    return R.weighted_mean(r2, w), R.jackknife_se(sse, sst, w), r2


# ---------------------------------------------------------------------------------------
# the correlation step (loads the data the runs were made on)
# ---------------------------------------------------------------------------------------
def first_existing(recorded, default) -> Path:
    """The first recorded path that exists on this machine, else the default."""
    for r in recorded:
        if r and Path(r).exists():
            return Path(r)
    return Path(default)


def load_training_targets(all_run: dict, rotations: list):
    """(Y, paths): every scored target (columns, in --all's order) over the training-pool
    tracts (rows), from the data the runs were made on, and the files read. Each file is
    the first path a run recorded that exists on this machine -- the rotations' first,
    since they are usually made where this report runs, while --all may come from a
    teammate's machine whose absolute paths don't exist here -- else the repo's default.
    Refused unless the split, tract file and variables.csv match the runs by SHA-256 (the
    cache only has to cover every tract: Y doesn't depend on it)."""
    import data as D
    info = all_run["info"]
    recs = [r["info"]["data"] for r in rotations] + [info["data"]]
    paths = {
        "split": first_existing([(x.get("split") or {}).get("path") for x in recs],
                                D.REPO_ROOT / "data" / "processed" / "splits" / "splits.parquet"),
        "tracts": first_existing([x.get("tracts") for x in recs], D.DEFAULT_TRACTS),
        "variables": first_existing([x.get("variables") for x in recs], D.DEFAULT_VARIABLES),
        "cache": first_existing([x.get("cache") for x in recs], D.DEFAULT_CACHE)}
    try:
        ds = D.load_dataset(paths["split"], tracts_path=paths["tracts"],
                            variables_path=paths["variables"], cache_path=paths["cache"],
                            exclude_families=info["data"].get("exclude_families", []),
                            weights=info.get("report_weights", "uniform"),
                            allow_incomplete_build="--allow-incomplete-build" in info["command"],
                            cache_kind="raw")
    except Exception as e:  # LoadError, or a missing or unreadable file
        raise TransferError(f"couldn't load the data for the per-variable correlation "
                            f"({type(e).__name__}: {e}); tried {', '.join(map(str, paths.values()))}. "
                            "Sync data/processed, or use --no-correlation") from e
    want, have = _provenance(info), {"split": ds.info["split"]["sha256"],
                                      **{k: ds.info["sha256"][k] for k in ("tracts", "variables")}}
    bad = [k for k in have if want[k] is not None and want[k] != have[k]]
    if bad:
        raise TransferError(f"the local {bad} differ (SHA-256) from what {all_run['path']} was "
                            "made on; sync data/processed, or use --no-correlation")
    rows = ds.rows("train")
    if len(rows) != len(all_run["folds"]):
        raise TransferError(f"{len(rows)} training-pool tracts here vs {len(all_run['folds'])} "
                            f"in {all_run['path']}")
    pos = pd.Index(ds.targets["variable_id"].to_numpy(dtype=str)).get_indexer(all_run["ids"])
    if (pos < 0).any():
        raise TransferError("some scored targets aren't in the local variables.csv")
    return ds.Y[np.ix_(rows, pos)], {k: str(v) for k, v in paths.items()}


# ---------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------
def svg_plot(curves: dict, ridge_lines: dict, m_star: int, path: Path):
    """One small panel per rotation: R^2 against log2 m (held out solid, all families
    dashed), ridge as a dotted horizontal line, m* marked. Hand-written SVG (no plotting
    dependency, as capacity_sweep.py)."""
    fams = list(curves)
    pw, ph, pad = 260, 200, 44
    W, H = pad + len(fams) * (pw + pad), ph + 2 * pad
    vals = [v for f in fams for v in (*curves[f]["held"], *curves[f]["all"], ridge_lines[f])
            if np.isfinite(v)]
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    lo, hi = min(lo, 0.0), hi + 0.05 * (hi - lo + 1e-9)
    dec = max(2, int(np.ceil(-np.log10((hi - lo) / 4))) + 1)  # tick labels that differ
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           'font-family="sans-serif" font-size="11">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    for i, f in enumerate(fams):
        x0, y0 = pad + i * (pw + pad), pad
        ms = curves[f]["m"]
        lx = np.log2(np.array(ms, float))
        X = lambda v: x0 + (v - lx[0]) / max(lx[-1] - lx[0], 1e-9) * pw  # noqa: E731
        Y = lambda v: y0 + ph - (v - lo) / (hi - lo) * ph                  # noqa: E731
        out.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
        out.append(f'<text x="{x0 + pw / 2}" y="{y0 - 8}" text-anchor="middle">{f} held out</text>')
        for t in np.linspace(lo, hi, 5):
            out.append(f'<text x="{x0 - 4}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:.{dec}f}</text>')
        for m, v in zip(ms, lx):
            out.append(f'<text x="{X(v):.1f}" y="{y0 + ph + 14}" text-anchor="middle">{m}</text>')
        xs = X(np.log2(m_star))
        out.append(f'<line x1="{xs:.1f}" y1="{y0}" x2="{xs:.1f}" y2="{y0 + ph}" stroke="#bbb"/>')
        if np.isfinite(ridge_lines[f]):
            yr = Y(ridge_lines[f])
            out.append(f'<line x1="{x0}" y1="{yr:.1f}" x2="{x0 + pw}" y2="{yr:.1f}" '
                       'stroke="#555" stroke-dasharray="2,3"/>')
        for key, dash, col in (("all", "6,3", "#4C72B0"), ("held", "", "#DD8452")):
            pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(lx, curves[f][key])
                           if np.isfinite(b))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"'
                       + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    out.append(f'<text x="{pad}" y="{H - 10}">x: prefix size m (log scale); y: validation R^2. '
               f'Solid: held-out family; dashed: all families trained; dotted: ridge on the '
               f'input; grey: m* = {m_star}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", type=Path, required=True, help="run_mlp.py run, every family trained")
    p.add_argument("--holdout", type=Path, action="append", required=True,
                   help="run_mlp.py --holdout-family run (repeatable, one per family)")
    p.add_argument("--ridge", type=Path, required=True, help="plain ridge on the same input")
    p.add_argument("--no-correlation", action="store_true",
                   help="skip the per-variable max-|rho| correlation (it loads the data)")
    p.add_argument("--n-boot", type=int, default=2000, help="table resamples for the interval")
    p.add_argument("--seed", type=int, default=0, help="seed for the table resampling")
    p.add_argument("--out-root", type=Path, default=REPO_ROOT / "data" / "runs")
    args = p.parse_args(argv)

    try:
        all_run = load_mlp(args.all)
        if all_run["holdout"]:
            raise TransferError(f"--all {args.all} holds out {all_run['holdout']}; it must "
                                "train every family")
        rots = [load_mlp(h) for h in args.holdout]
        fams_seen = [r["holdout"] for r in rots]
        for r in rots:
            check_rotation(all_run, r)
        dup = sorted({f for f in fams_seen if fams_seen.count(f) > 1})
        if dup:
            raise TransferError(f"family {dup} held out by more than one --holdout run")
        s = all_run["settings"]
        ridge = load_ridge(args.ridge, int(s["width"]), float(s.get("gamma", 1.0)))
        check_ridge(all_run, ridge)
        ladder = [m for m in all_run["ladder"] if m in set(all_run["widths"].tolist())]
        m_star = comparison_width(ladder, {r["holdout"]: r["n_loss"] for r in rots})
        Ytr, data_paths = ((None, None) if args.no_correlation
                           else load_training_targets(all_run, rots))
    except TransferError as e:
        sys.exit(f"transfer_report: {e}")

    fams_all = sorted(set(all_run["families"][~all_run["eval_only"]].tolist()))
    provisional = sorted(set(fams_all) - set(fams_seen))
    rots = sorted(rots, key=lambda r: r["holdout"])
    pos = {int(m): i for i, m in enumerate(all_run["widths"])}
    mi = pos[m_star]
    tr = ~all_run["eval_only"]
    w = all_run["weights"]
    allk = np.ones(all_run["sse"].shape[0], bool)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-transfer-" + uuid.uuid4().hex[:6]
    out = args.out_root / run_id / "artifacts"
    out.mkdir(parents=True)

    summary, curve_rows, per_target, curves, ridge_lines, head_lines = [], [], [], {}, {}, []
    ridge_r2 = CC.pooled(ridge["sse"], ridge["sst"], allk)
    for r in rots:
        F = r["holdout"]
        held = (all_run["families"] == F) & tr
        kept = (all_run["families"] != F) & tr
        wF, wK = np.where(held, w, 0.0), np.where(kept, w, 0.0)
        E_ho = (r["sse"][:, mi], r["sst"][:, mi])
        E_all = (all_run["sse"][:, mi], all_run["sst"][:, mi])
        Rg = (ridge["sse"], ridge["sst"])
        m_ho, se_ho, r2_ho = _mean_se(*E_ho, wF)
        m_all, se_all, r2_all = _mean_se(*E_all, wF)
        m_rg, se_rg, _ = _mean_se(*Rg, wF)
        d_rg, se_d_rg, *_ = CC.paired(E_ho, Rg, wF)
        d_all, se_d_all, *_ = CC.paired(E_ho, E_all, wF)
        k_ho, _, _ = _mean_se(*E_ho, wK)
        k_all, _, _ = _mean_se(*E_all, wK)
        d_k, se_d_k, *_ = CC.paired(E_ho, E_all, wK)
        row = {"family": F, "n_targets": int(held.sum()), "n_training_targets": r["n_loss"],
               "m_star": m_star, "r2_heldout": m_ho, "se_heldout": se_ho,
               "r2_all_families": m_all, "se_all_families": se_all, "r2_ridge": m_rg,
               "se_ridge": se_rg, "heldout_minus_ridge": d_rg, "paired_se_vs_ridge": se_d_rg,
               "heldout_minus_all": d_all, "paired_se_vs_all": se_d_all,
               "retained": m_ho / m_all if m_all > 0 else float("nan"),  # n/a if E_all <= 0
               "reading": reading(d_rg, se_d_rg),
               "trained_families_heldout_run": k_ho, "trained_families_all_run": k_all,
               "trained_families_diff": d_k, "trained_families_paired_se": se_d_k,
               "run": r["path"]}
        summary.append(row)
        ridge_lines[F] = m_rg
        curves[F] = {"m": ladder, "held": [], "all": []}
        for m in ladder:
            a = R.weighted_mean(CC.pooled(r["sse"][:, pos[m]], r["sst"][:, pos[m]], allk), wF)
            b = R.weighted_mean(CC.pooled(all_run["sse"][:, pos[m]], all_run["sst"][:, pos[m]],
                                          allk), wF)
            c = R.weighted_mean(CC.pooled(r["sse"][:, pos[m]], r["sst"][:, pos[m]], allk), wK)
            curves[F]["held"].append(a); curves[F]["all"].append(b)
            curve_rows.append({"family": F, "m": m, "heldout": a, "all_families": b,
                               "ridge": m_rg, "trained_families_heldout_run": c})
        # per variable: R^2 of each model at m*, and max |rho| with the rotation's training targets
        trained_cols = np.flatnonzero(kept & (r["loss_weights"] > 0))
        held_cols = np.flatnonzero(held)
        rho = (spearman_matrix(Ytr[:, held_cols], Ytr[:, trained_cols])
               if Ytr is not None and len(trained_cols) else None)
        for j, c in enumerate(held_cols):
            if rho is not None and np.isfinite(rho[j]).any():
                k = int(np.nanargmax(np.abs(rho[j])))
                mx, arg = float(abs(rho[j, k])), all_run["ids"][trained_cols[k]]
            else:
                mx, arg = float("nan"), ""
            per_target.append({"family": F, "variable_id": all_run["ids"][c],
                               "table": all_run["tables"][c],
                               "headline": bool(all_run["headline"][c]),
                               "r2_heldout": r2_ho[c], "r2_all_families": r2_all[c],
                               "r2_ridge": ridge_r2[c], "all_minus_heldout": r2_all[c] - r2_ho[c],
                               "max_abs_rho_training": mx, "argmax_training_target": arg})
        # headline variables of F, subtotals (evaluation-only) included
        hl = np.flatnonzero((all_run["families"] == F) & all_run["headline"])
        for c in hl:
            head_lines.append(f"  {F:<13} {all_run['ids'][c]:<14} held out {r2_ho[c]:.4f}   all "
                              f"{r2_all[c]:.4f}   ridge {ridge_r2[c]:.4f}"
                              + ("   (evaluation-only subtotal)" if all_run["eval_only"][c] else ""))

    corr = {}
    if Ytr is not None:
        pt = pd.DataFrame(per_target)
        for F, g in pt.groupby("family"):
            rho_, lo, hi, nb = table_bootstrap(g["r2_heldout"], g["max_abs_rho_training"],
                                               g["table"], args.n_boot, args.seed)
            corr[F] = {"spearman": rho_, "lo": lo, "hi": hi, "n_resamples": nb,
                       "n_targets": int(np.isfinite(g["r2_heldout"] + g["max_abs_rho_training"]).sum()),
                       "n_tables": int(g["table"].nunique())}

    # files
    def write_csv(name, rows):
        with open(out / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    write_csv("transfer_summary.csv", summary)
    write_csv("transfer_curves.csv", curve_rows)
    if per_target:
        write_csv("transfer_per_target.csv", per_target)
    svg_plot(curves, ridge_lines, m_star, out / "transfer.svg")

    caps = ", ".join(f"{r['holdout']} held out: {r['n_loss']}" for r in rots)
    L = [f"Held-out-family transfer (D17): {run_id}",
         f"  all families: {all_run['path']}"]
    L += [f"  held out {r['holdout']}: {r['path']}" for r in rots]
    L += [f"  ridge on the input (width {ridge['config'][0]}, gamma {ridge['config'][1]:g}): "
          f"{ridge['path']}",
          "Checked: same split, folds, evaluation set, report weights, input cache, tract file, "
          "variables.csv, target analysis and training-target variant; each rotation's settings "
          "and loss weights equal --all's except on its held-out family.",
          f"Comparison width m* = {m_star}: the widest ladder prefix no wider than every "
          f"rotation's training-target count ({caps})."
          + (f" PROVISIONAL: no rotation for {provisional}, so m* may change." if provisional else ""),
          "",
          f"Validation folds; weighted mean pooled R^2 over the held-out family's kept training "
          f"targets at m = {m_star} (report weights), +- jackknife SE over folds; differences "
          "paired (same folds).", ""]
    def pm(x, se, sign=False):   # always 17 characters, so the columns line up
        return (f"{x:+7.4f}" if sign else f"{x:7.4f}") + f" +- {se:.4f}"
    L.append(f"  {'family':<13}{'n':>4}  {'held out':>17}  {'all families':>17}  {'ridge':>17}  "
             f"{'held out - ridge':>17}  {'held out - all':>17}  {'retained':>8}  reading")
    for s_ in summary:
        L.append(f"  {s_['family']:<13}{s_['n_targets']:>4}  "
                 f"{pm(s_['r2_heldout'], s_['se_heldout'])}  "
                 f"{pm(s_['r2_all_families'], s_['se_all_families'])}  "
                 f"{pm(s_['r2_ridge'], s_['se_ridge'])}  "
                 f"{pm(s_['heldout_minus_ridge'], s_['paired_se_vs_ridge'], True)}  "
                 f"{pm(s_['heldout_minus_all'], s_['paired_se_vs_all'], True)}  "
                 + (f"{100 * s_['retained']:>7.1f}%" if np.isfinite(s_['retained']) else f"{'n/a':>8}")
                 + f"  {s_['reading']}")
    L += ["", "Reading (D17, fixed before any held-out-family run): held out - ridge > +1 paired "
              "SE: beats ridge (features learned for the trained families help a family the "
              "embedding never saw); within +-1 SE: matches ridge (the input's linear "
              "information about the family survives in m* dims without supervision); < -1 SE: "
              "falls short of ridge (the bottleneck specialized to the training families).",
          "",
          f"Families still trained, held-out run vs --all at m = {m_star} (what holding a family "
          "out cost the others):"]
    for s_ in summary:
        L.append(f"  {s_['family']} held out: {s_['trained_families_heldout_run']:.4f} vs "
                 f"{s_['trained_families_all_run']:.4f}, {s_['trained_families_diff']:+.4f} +- "
                 f"{s_['trained_families_paired_se']:.4f}")
    L += ["", "R^2 of the held-out family by prefix size m (held out / all families; ridge "
              "flat):"]
    for F, c in curves.items():
        L.append(f"  {F}: " + "  ".join(f"m{m} {a:.3f}/{b:.3f}"
                                        for m, a, b in zip(c["m"], c["held"], c["all"]))
                 + f"   ridge {ridge_lines[F]:.3f}")
    if head_lines:
        L += ["", f"Headline variables of each held-out family (m = {m_star}):"] + head_lines
    if corr:
        L += ["", "Per variable: transfer R^2 (held out, m*) against the variable's highest "
                  "|Spearman rho| with any of the rotation's training targets (training tracts, "
                  "no model); Spearman correlation, 95% interval from resampling tables "
                  f"({args.n_boot} resamples, seed {args.seed}):"]
        for F, c in corr.items():
            if not np.isfinite(c["spearman"]):
                L.append(f"  {F}: n/a ({c['n_targets']} targets in {c['n_tables']} tables; needs "
                         "at least 3 targets with varying values)")
                continue
            ci = (f"[{c['lo']:+.3f}, {c['hi']:+.3f}]" if np.isfinite(c["lo"])
                  else "[no interval: fewer than 2 tables]")
            L.append(f"  {F}: {c['spearman']:+.3f} {ci} over {c['n_targets']} targets in "
                     f"{c['n_tables']} tables")
    elif args.no_correlation:
        L += ["", "Per-variable correlation skipped (--no-correlation)."]
    L += ["", "Settings, the input and the target design were chosen with every family "
              "trained, so each held-out family informed tuning weakly (D17); say so wherever "
              "these results are reported.", "", f"Artifacts: {out}"]
    text = "\n".join(L)
    (out / "report.txt").write_text(text + "\n")
    info = {"run_id": run_id, "command": sys.argv if argv is None else ["transfer_report.py", *map(str, argv)],
            "all": all_run["path"], "holdout": {r["holdout"]: r["path"] for r in rots},
            "ridge": ridge["path"], "ridge_config": ridge["config"], "m_star": m_star,
            "provisional": provisional, "provenance": _provenance(all_run["info"]),
            "settings": all_run["settings"], "correlation": corr,
            "correlation_data": data_paths, "n_boot": args.n_boot,
            "seed": args.seed}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    print(text)


if __name__ == "__main__":
    main()
