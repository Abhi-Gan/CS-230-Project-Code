#!/usr/bin/env python3
"""
ceiling_check.py -- is the MLP what holds R^2 down, or the MIND embedding? Sets three runs
on the same split side by side:

    ridge       run_ridge_baseline.py --cv split: a linear model on full MIND (D8)
    full-info   run_mlp.py --full-info: the same MLP with no bottleneck, scored on its own
                predictions (D3's upper reference: the most an MLP of this shape gets
                out of MIND)
    matryoshka  run_mlp.py (optional): the Matryoshka embedding's ridge probe at one
                prefix width m (default: the largest scored)

    python ceiling_check.py --ridge ../../data/runs/<ridge run> \\
        --full-info ../../data/runs/<mlpfull run> [--matryoshka ../../data/runs/<mlp run>]

Reading it:
    full-info ~ ridge         the nonlinear network finds little that a linear model on
                              MIND misses: the limit is the embedding, and tuning the
                              MLP won't raise R^2 much
    full-info >> ridge        there is nonlinear signal; an MLP can beat the baseline
    matryoshka << full-info   the bottleneck, the nesting or the training loses signal the
                              network can reach: that gap is what MLP work can win back
"~" and ">>" are judged against the paired SE printed with each difference; this script
reports, it doesn't decide.

All numbers are weighted mean pooled R^2 over the scored training targets (the runs'
report weights, D12) on the CV validation folds, alpha (for ridge and the probes) chosen
on the other folds. Uncertainty is PAIRED: every run uses the same folds, so each
difference gets a jackknife that leaves out one fold at a time and recomputes the
*difference*. The ridge configuration defaults to the best of its run (as
run_ridge_baseline.py reports it); picking the best of several on the same folds flatters
ridge slightly, which only makes "full-info beats ridge" harder to claim.

Refuses runs that aren't comparable: different targets, folds or report weights, a
partial run, or a ridge run on other folds than the split file's buffered ones. Reads
only the runs' artifacts; never touches data/ otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ridge_cp as R  # noqa: E402


class CheckError(RuntimeError):
    pass


def load(path: Path, kind: str) -> dict:
    p = Path(path)
    p = p / "artifacts" if (p / "artifacts" / "scores.npz").exists() else p
    if not (p / "scores.npz").exists():
        raise CheckError(f"no scores.npz in {path}")
    sc = np.load(p / "scores.npz", allow_pickle=False)
    info = json.loads((p / "run_info.json").read_text()) if (p / "run_info.json").exists() else {}
    K = sc["SSE"].shape[0]
    run_folds = sc["run_folds"] if "run_folds" in sc.files else np.arange(K)
    if len(run_folds) < K:
        raise CheckError(f"{path} is a partial run (folds {list(run_folds)} of {K}); the "
                         "check needs every fold")
    is_ridge, is_full = "configs" in sc.files, "full_info" in sc.files
    want = {"ridge": is_ridge, "full-info": is_full, "matryoshka": not is_ridge and not is_full}
    if not want[kind]:
        found = "a ridge run" if is_ridge else "a full-info run" if is_full else "a Matryoshka run"
        raise CheckError(f"--{kind} {path} is {found}")
    if kind == "ridge" and info.get("cv", "split") != "split":
        raise CheckError(f"{path} used --cv {info['cv']}; the MLP runs use the split file's "
                         "buffered folds, so rerun ridge with --cv split")
    sel = R.select(sc["SSE"], sc["SST"])
    if is_ridge:
        labels = [f"w{int(w)} g{g:g}" for w, g in sc["configs"]]
    elif is_full:
        labels = ["full"]
    else:
        labels = [f"m {int(m)}" for m in sc["widths"]]
    return {"path": str(path), "sse": sel["heldout_sse"], "sst": sel["heldout_sst"],
            "r2": sel["r2_heldout_fold"], "labels": labels,
            "widths": sc["widths"].astype(int) if "widths" in sc.files else None,
            "ids": sc["target_ids"].astype(str), "eval_only": sc["eval_only"].astype(bool),
            "headline": sc["headline"].astype(bool), "weights": sc["weights"].astype(float),
            "folds": sc["folds"], "info": info,
            "holdout_family": (info.get("settings") or {}).get("holdout_family")}


def pooled(sse, sst, keep):
    """Per-target pooled R^2 over the folds in `keep` (sse, sst: (K, V))."""
    r2 = R.pooled_r2(np.nansum(sse[keep], axis=0), np.nansum(sst[keep], axis=0))
    return np.where(np.isfinite(sse[keep]).any(axis=0), r2, np.nan)


def paired(a, b, w):
    """Weighted mean pooled R^2 of a and b (each (sse, sst), (K, V)), their difference a - b
    over the targets both score, and the paired fold-jackknife SE of that difference."""
    K = a[0].shape[0]
    allk = np.ones(K, bool)
    ra, rb = pooled(*a, allk), pooled(*b, allk)
    both = np.isfinite(ra) & np.isfinite(rb)
    ww = np.where(both, w, 0.0)
    diff = R.weighted_mean(np.where(both, ra, np.nan), ww) - R.weighted_mean(np.where(both, rb, np.nan), ww)
    theta = []
    for g in range(K):
        keep = np.arange(K) != g
        da, db = pooled(*a, keep), pooled(*b, keep)
        ok = both & np.isfinite(da) & np.isfinite(db)
        theta.append(R.weighted_mean(np.where(ok, da, np.nan), np.where(ok, w, 0.0))
                     - R.weighted_mean(np.where(ok, db, np.nan), np.where(ok, w, 0.0)))
    theta = np.array(theta)
    se = (float(np.sqrt((K - 1) / K * np.sum((theta - theta.mean()) ** 2)))
          if K > 1 and np.isfinite(theta).all() else float("nan"))
    return float(diff), se, ra, rb, both


def check_same(ref, other):
    if not np.array_equal(ref["ids"], other["ids"]):
        raise CheckError(f"{other['path']} scored different targets than {ref['path']} (same "
                         "target analysis and --train-targets evaluation set needed)")
    if not np.array_equal(ref["folds"], other["folds"]):
        raise CheckError(f"{other['path']} and {ref['path']} used different CV folds (a "
                         "different split file?)")
    if not np.allclose(ref["weights"], other["weights"]):
        raise CheckError(f"{other['path']} and {ref['path']} used different report weights")
    ha, hb = ref.get("holdout_family"), other.get("holdout_family")
    if ha != hb:  # D17: one trains on a family the other only scores
        raise CheckError(f"{ref['path']} holds out family {ha or '(none)'} and {other['path']} "
                         f"{hb or '(none)'}: they differ in their training targets; compare "
                         "held-out-family rotations with transfer_report.py")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ridge", type=Path, required=True, help="run_ridge_baseline.py --cv split run")
    p.add_argument("--full-info", type=Path, required=True, help="run_mlp.py --full-info run")
    p.add_argument("--matryoshka", type=Path, help="run_mlp.py run (optional)")
    p.add_argument("--ridge-config", help='ridge configuration, e.g. "w3072 g1" (default: the '
                                          "best of the run)")
    p.add_argument("--m", type=int, help="Matryoshka probe width (default: the largest scored)")
    p.add_argument("--top", type=int, default=10, help="targets listed by full-info - ridge gain")
    args = p.parse_args(argv)
    try:
        full = load(args.full_info, "full-info")
        ridge = load(args.ridge, "ridge")
        check_same(full, ridge)
        mat = None
        if args.matryoshka:
            mat = load(args.matryoshka, "matryoshka")
            check_same(full, mat)
    except CheckError as e:
        sys.exit(f"ceiling_check: {e}")

    tr = ~full["eval_only"]
    w = np.where(tr, full["weights"], 0.0)
    if args.ridge_config:
        if args.ridge_config not in ridge["labels"]:
            sys.exit(f"ceiling_check: --ridge-config {args.ridge_config!r} not in {ridge['labels']}")
        rc = ridge["labels"].index(args.ridge_config)
    else:
        rc = int(np.nanargmax([R.weighted_mean(ridge["r2"][c], w) for c in range(len(ridge["labels"]))]))
    models = {"ridge on MIND (" + ridge["labels"][rc] + ")":
              (ridge["sse"][:, rc], ridge["sst"][:, rc]),
              "full-info MLP": (full["sse"][:, 0], full["sst"][:, 0])}
    if mat is not None:
        widths = list(mat["widths"])
        m = args.m if args.m is not None else max(widths)
        if m not in widths:
            sys.exit(f"ceiling_check: --m {m} isn't a probe width of {args.matryoshka}")
        mi = widths.index(m)
        models[f"Matryoshka probe (m = {m})"] = (mat["sse"][:, mi], mat["sst"][:, mi])
    names = list(models)
    K = full["sse"].shape[0]

    lines = ["Ceiling check: ridge on MIND vs the full-information MLP"
             + (" vs the Matryoshka probe" if mat is not None else ""),
             f"  ridge:      {ridge['path']}", f"  full-info:  {full['path']}"]
    if mat is not None:
        lines.append(f"  matryoshka: {mat['path']}")
    lines += [f"{int(tr.sum())} scored training targets, {K} folds; weighted mean pooled R^2 on "
              "the validation folds, +- jackknife SE over folds", ""]
    for n in names:
        sse, sst = models[n]
        r2 = pooled(sse, sst, np.ones(K, bool))
        hl = r2[full["headline"]]
        hl = hl[np.isfinite(hl)]
        lines.append(f"  {n:<34} {R.weighted_mean(r2, w):.4f} +- {R.jackknife_se(sse, sst, w):.4f}"
                     + (f"   headline {hl.mean():.4f}" if len(hl) else ""))

    lines += ["", "Paired differences (same folds; SE of the difference):"]
    pairs = [(names[1], names[0])]
    if mat is not None:
        pairs += [(names[2], names[0]), (names[1], names[2])]
    res = {}
    for a, b in pairs:
        d, se, ra, rb, both = paired(models[a], models[b], w)
        res[(a, b)] = (d, se, ra, rb, both)
        z = d / se if se and np.isfinite(se) and se > 0 else float("nan")
        lines.append(f"  {a} - {b}: {d:+.4f} +- {se:.4f}"
                     + (f"  ({z:+.1f} SE)" if np.isfinite(z) else ""))

    d, se, ra, rb, both = res[(names[1], names[0])]
    lines += ["", f"Full-info - ridge by target: better on {int(((ra > rb) & both & tr).sum())} of "
                  f"{int((both & tr).sum())} targets"]
    gain = np.where(both & tr, ra - rb, np.nan)
    order = [i for i in np.argsort(-np.nan_to_num(gain, nan=-np.inf)) if np.isfinite(gain[i])]
    if args.top and order:
        lines.append("  largest gains: " + ", ".join(
            f"{full['ids'][i]} {gain[i]:+.3f}" for i in order[:args.top]))
        lines.append("  largest losses: " + ", ".join(
            f"{full['ids'][i]} {gain[i]:+.3f}" for i in order[::-1][:min(args.top, 5)]))

    lines += ["", "How to read it (see the docstring; this reports, it doesn't decide):",
              "  full-info ~ ridge: the network adds little over a linear model on MIND -- the "
              "limit is the embedding",
              "  full-info >> ridge: nonlinear signal exists; MLP work can pay off",
              "  Matryoshka << full-info: the bottleneck / nesting / training loses reachable "
              "signal -- the room MLP tuning can win back"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
