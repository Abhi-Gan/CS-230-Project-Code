#!/usr/bin/env python3
"""
run_ridge_baseline.py -- the chunked-penalty ridge baseline on MIND (D8), scored with
cross-validation on the training pool (the split's own folds, PUMA-grouped by default,
U3; or random-tract folds).

Usage:
    # plan only: data summary, missingness patterns, configurations, estimated time
    python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet --dry-run

    # the C4 split file (build_splits.py: held-out PUMAs + buffer, PUMA-grouped CV folds)
    python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet

    # fast iteration: point at build_small_subset.py + build_splits.py's small output
    python run_ridge_baseline.py --split-file ../../data/processed-small/splits/splits.parquet \
        --tracts ../../data/processed-small/ACS/acs_tracts_filtered.parquet \
        --cache ../../data/processed-small/mind_embeddings/mind_cache.npz --allow-incomplete-build

    # random-tract folds over the same training pool (U4's correlogram; the random vs
    # grouped comparison for the partitioning section)
    python run_ridge_baseline.py --split-file ... --cv random

    # only some configurations: --widths are truncation configurations (each width at
    # gamma 1), --gammas are penalty configurations (each gamma at full width)
    python run_ridge_baseline.py ... --widths 3072 --gammas 10     # full width, gamma 1 and 10
    python run_ridge_baseline.py ... --widths 64,128,256,512,1024,2048,3072   # D5 curve only

Only training-pool tracts (role "train") are used; held-out-PUMA and buffer tracts are
never read into a fit or a score. Which targets are scored: the evaluation set
(run_common.py): the kept training targets of analyze_targets.py's output for this split,
plus the evaluation-only headline subtotals; pruned targets are never fit or scored
(--all-targets: every training target, development runs only). Three kinds of folds:
    split           the split file's PUMA-grouped CV folds with the fold buffer (D14): when
                    validating fold f, the other folds' tracts among the k nearest of a
                    fold-f tract are never fit on, so CV faces the same gap as the
                    held-out-PUMA test. The default, and the number to report
    split-nobuffer  the same folds without the fold buffer (comparison only)
    random          each training tract assigned to one of --random-folds folds at random
                    (seeded): neighbors of validation tracts are in training, so this
                    measures interpolation (comparison only)
The three together show the leak the partitioning design removes.

Scores are pooled R^2: per target, 1 - sum(SSE) / sum(SST) over its folds, with SST
around each fold's own mean (see ridge_cp). Per target and configuration, alpha is
chosen two ways (see ridge_cp.select): on all folds (optimistic, since the same folds
choose and score), and per fold on the other folds (closer to honest). Report the
second; the first shows how much selection inflates it. Means over targets use D12's
weights (--weights, default "uniform"; "table" is a sensitivity check); the +- is a
jackknife over folds.

Output, in data/runs/<run id>/artifacts/ (run id = UTC time, "ridge", the CV type and a
random suffix, e.g. 20261109-031500-ridge-split-1a2b3c; like src/poc/'s run folders):
    report.txt       the summary, human-readable
    summary.csv      one row per configuration: weighted mean pooled R^2 both ways over the
                     scored training targets, its jackknife SE (held-out-fold selection),
                     the equal-weight mean over the headline variables, targets scored,
                     and, for comparison only, the mean of per-fold R^2 (the unstable old way)
    per_target.csv   one row per target: pooled R^2 per configuration (held-out-fold
                     selection), best configuration and its alpha (all-fold selection)
    scores.npz       SSE[fold, configuration, alpha, target], SST[fold, target], the
                     per-fold R2, n_val, alphas, configs, target ids, eval_only and
                     headline flags, weights and folds: everything needed to recompute the
                     tables
    run_info.json    provenance: command, inputs and their hashes, BUILD_INFO settings
                     ID, cache manifest, split source, git commit, package versions
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import ridge_cp as R  # noqa: E402
import run_common as C  # noqa: E402


def parse_list(text, kind=float):
    return [kind(x) for x in text.split(",") if x.strip()] if text else None


def build_configs(d, widths, gammas):
    """The configurations to run. Neither option: D6's 11. Otherwise only what is asked
    for: --widths gives truncation configurations (each width at gamma 1) and --gammas
    gives penalty configurations (each gamma at full width; gamma 1 there means full
    width, unpenalized chunks). Giving both runs both lists, without repeats."""
    if widths is None and gammas is None:
        return R.d6_configs(d)
    for w in widths or []:
        try:
            R.chunk_edges(int(w))
        except ValueError as e:
            sys.exit(f"--widths: {e}")
        if int(w) > d:
            sys.exit(f"--widths: {w} exceeds the cache's width {d}")
    if any(g <= 0 for g in gammas or []):
        sys.exit("--gammas must be positive")
    configs = [(int(w), 1.0) for w in widths or []] + [(d, float(g)) for g in gammas or []]
    return list(dict.fromkeys(configs))  # drop repeats, keep order


def random_folds(n, k, seed):
    """Balanced random assignment of n tracts to k folds."""
    rng = np.random.default_rng(seed)
    f = np.arange(n) % k
    rng.shuffle(f)
    return f


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def time_one_eigh(d):
    a = np.random.default_rng(0).standard_normal((d, d))
    a = a @ a.T
    t = time.time()
    np.linalg.eigh(a)
    return time.time() - t


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True,
                   help="C4 split file (build_splits.py; see data.py for format)")
    p.add_argument("--cv", choices=["split", "split-nobuffer", "random"], default="split",
                   help="split: the split file's PUMA-grouped folds with their fold buffer (D14; "
                        "the default and the one to report); split-nobuffer: the same folds "
                        "without it; random: random-tract folds (the last two show the leak "
                        "the design removes, for the partitioning section)")
    p.add_argument("--random-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="seed for --cv random")
    p.add_argument("--widths", help="truncation configurations: comma-separated MIND widths, "
                                    "each at gamma 1 (default, with no --gammas: D6's 11)")
    p.add_argument("--gammas", help="penalty configurations: comma-separated gammas, each at "
                                    "full width")
    p.add_argument("--weights", choices=["uniform", "table"], default="uniform",
                   help="how targets are averaged in the report (D12: uniform)")
    p.add_argument("--exclude-family", action="append", default=[],
                   help="leave out a target family (the held-out family of a rotation)")
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=D.DEFAULT_CACHE)
    p.add_argument("--allow-incomplete-build", action="store_true",
                   help="accept a SUBSET or missing BUILD_INFO.txt (fast-iteration runs "
                        "against build_small_subset.py's output)")
    p.add_argument("--out-root", type=Path, default=D.REPO_ROOT / "data" / "runs")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and an estimated time; write nothing")
    C.add_target_args(p)
    args = p.parse_args()

    t_start = time.time()
    ds = D.load_dataset(args.split_file, tracts_path=args.tracts, variables_path=args.variables,
                        cache_path=args.cache, exclude_families=args.exclude_family,
                        weights=args.weights, allow_incomplete_build=args.allow_incomplete_build)
    rows = ds.rows("train")
    tset = C.target_setup(ds, args)
    cols = tset["cols"]
    Y = ds.Y[:, cols]
    tg = ds.targets.iloc[cols].reset_index(drop=True)
    exclude = None
    if args.cv in ("split", "split-nobuffer"):
        folds = ds.tracts["cv_fold"].to_numpy()[rows]
        if args.cv == "split":
            exclude = C.fold_setup(ds, rows)["gap"]
    else:
        folds = random_folds(len(rows), args.random_folds, args.seed)
    if not (ds.tracts["role"].to_numpy()[rows] == "train").all():  # never heldout/buffer
        sys.exit("internal error: non-train tracts in the training pool; nothing was run")
    d = ds.X.shape[1]
    configs = build_configs(d, parse_list(args.widths, int), parse_list(args.gammas, float))
    patterns = R.missingness_patterns(Y[rows])
    K = int(folds.max()) + 1

    print(f"Split: {args.split_file}")
    print(f"Tracts by role: {ds.info['n_tracts_by_role']}; CV: {args.cv}, {K} folds")
    for f in range(K):
        sel = rows[folds == f]
        pm = ds.tracts["puma_id"].to_numpy()[sel]
        print(f"  fold {f}: {len(sel):,} tracts"
              + (f", {len(set(pm))} PUMAs" if args.cv != "random" else "")
              + (f"; fit on {int((folds != f).sum() - exclude[f].sum()):,} (fold buffer drops "
                 f"{int(exclude[f].sum()):,})" if exclude is not None else ""))
    print(f"Targets: {tset['label']}")
    print(f"{len(cols)} targets scored ({args.weights} weights), {len(patterns)} missingness "
          f"patterns; inputs {d}-d; configurations: "
          + ", ".join(f"w{w}/g{g:g}" for w, g in configs))

    if args.dry_run:
        e = time_one_eigh(d)
        cost = sum((w / d) ** 3 for w, _ in configs)  # in full-width eigendecompositions
        # 1.6: the two matrix products and the alpha loop that follow each
        # eigendecomposition; this matched a full-scale run (75k tracts) within 3%
        est = K * len(patterns) * cost * e * 1.6
        print(f"One {d}x{d} eigendecomposition takes {e:.1f}s here; estimated CV time "
              f"{max(est / 60, 1):.0f} min ({K} folds x {len(patterns)} patterns x "
              f"{cost:.1f} full-width-equivalent configurations), plus about half a minute "
              "for the per-fold sums. Needs about 2.7 GB of memory at full scale. "
              "Dry run: nothing written.")
        return

    cv = R.cross_validate(ds.X, Y, rows, folds, configs, exclude=exclude)
    sel = R.select(cv["sse"], cv["sst"])
    old_way = R.mean_of_folds(cv["r2"], sel["heldout_alpha_index"])
    w = tset["weights"]   # report weights over the scored training targets; 0 if evaluation-only
    is_tr = tg["is_training"].to_numpy(bool)

    summary = []
    for c, (wd, g) in enumerate(configs):
        summary.append({"width": wd, "gamma": g,
                        "r2_heldout_fold_selection": R.weighted_mean(sel["r2_heldout_fold"][c], w),
                        "se_jackknife": R.jackknife_se(sel["heldout_sse"][:, c], sel["heldout_sst"][:, c], w),
                        "r2_all_fold_selection": R.weighted_mean(sel["r2_all_folds"][c], w),
                        "r2_mean_of_per_fold_r2": R.weighted_mean(old_way[c], w),
                        "r2_headline_mean": C.headline_mean(sel["r2_heldout_fold"][c], tset),
                        "n_targets_scored": int(np.isfinite(sel["r2_heldout_fold"][c][is_tr]).sum())})
    best_c = int(np.nanargmax([s["r2_heldout_fold_selection"] for s in summary]))

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-ridge-"
              + f"{args.cv}-" + uuid.uuid4().hex[:6])
    out = args.out_root / run_id / "artifacts"
    out.mkdir(parents=True)
    np.savez(out / "scores.npz", SSE=cv["sse"], SST=cv["sst"], R2=cv["r2"],
             n_val=cv["n_val"], alphas=R.ALPHAS,
             configs=np.array(configs), target_ids=tset["ids"], eval_only=tset["eval_only"],
             headline=tset["headline"], weights=w, folds=folds)
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    with open(out / "per_target.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        cfg_names = [f"r2_w{wd}_g{g:g}" for wd, g in configs]
        wr.writerow(["variable_id", "table", "family", "weight", "eval_only", "headline"]
                    + cfg_names
                    + ["best_config_all_folds", "best_alpha_all_folds", "r2_best_all_folds"])
        for v, row in tg.iterrows():
            allf = sel["r2_all_folds"][:, v]
            bc = int(np.nanargmax(allf)) if np.isfinite(allf).any() else -1
            ba = R.ALPHAS[sel["best_alpha_index"][bc, v]] if bc >= 0 else float("nan")
            wr.writerow([row["variable_id"], row["table"], row["family"], f"{w[v]:.6g}",
                         not row["is_training"], bool(row["is_headline"])]
                        + [f"{x:.6g}" for x in sel["r2_heldout_fold"][:, v]]
                        + ([f"w{configs[bc][0]}/g{configs[bc][1]:g}", f"{ba:g}",
                            f"{allf[bc]:.6g}"] if bc >= 0 else ["", "", ""]))

    import pandas as pd
    import scipy
    info = {"run_id": run_id, "command": sys.argv, "cv": args.cv, "n_folds": K,
            "seed": args.seed if args.cv == "random" else None,
            "fold_buffer": args.cv == "split", "targets": tset["label"],
            "target_analysis": tset["provenance"],
            "configs": configs, "alphas": R.ALPHAS.tolist(), "git_commit": git_commit(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    lines = [f"Chunked-penalty ridge on MIND (D8): {run_id}",
             f"Split file: {args.split_file}",
             f"CV: {args.cv}" + (" (PUMA-grouped folds with the fold buffer, D14)" if args.cv == "split"
                                 else " (NO fold buffer: a comparison, not the number to report)")
             + f", {K} folds over {len(rows):,} training-pool tracts",
             f"Targets: {tset['label']}; {args.weights} weights over the training targets",
             "", "Weighted mean pooled R^2 over the scored training targets (each target pooled "
                 "over folds; alpha per target "
                 "by held-out-fold selection, +- jackknife SE over folds; all-fold selection in "
                 "brackets):"]
    for c, s in enumerate(summary):
        lines.append(f"  width {s['width']:>4}, gamma {s['gamma']:>6g}: "
                     f"{s['r2_heldout_fold_selection']:.4f} +- {s['se_jackknife']:.4f} "
                     f"[{s['r2_all_fold_selection']:.4f}]  ({s['n_targets_scored']} targets)"
                     + (f"; headline mean {s['r2_headline_mean']:.4f}"
                        if np.isfinite(s['r2_headline_mean']) else "")
                     + ("  <- highest" if c == best_c else ""))
    fam = tg["family"].to_numpy()
    lines += ["  (\"highest\" is picked on these same folds, so as a single best-configuration "
              "number it is slightly optimistic: say so where it is reported, or list every "
              "configuration)",
              "", f"By family, highest configuration (width {configs[best_c][0]}, gamma "
                  f"{configs[best_c][1]:g}):"]
    for fm in sorted(set(fam[is_tr])):
        m = (fam == fm) & is_tr
        lines.append(f"  {fm}: {R.weighted_mean(sel['r2_heldout_fold'][best_c][m], w[m]):.4f} "
                     f"({int(m.sum())} targets)")
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
