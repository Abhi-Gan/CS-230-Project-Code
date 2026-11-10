#!/usr/bin/env python3
"""
buffer_correlogram.py -- chooses U4's buffer k (build_splits.py --buffer-k) from a
residual correlogram of the chunked-penalty ridge baseline on MIND (D8). Issue #28.

The rule (U4, Overleaf notes; D14 in docs/design-decisions.md): out-of-fold residuals of
chunked-penalty ridge on MIND from 5-fold CV over random training tracts, averaged over
training targets with the U2 weights (D12: uniform); take the smallest k at which
neighbors' residual correlation falls below 0.1.

The pool (--pool) never includes the held-out PUMAs, which are the test set:
  outside-held-out (default; the one for choosing k)  every filtered tract outside the
      held-out PUMAs of --split-file: its training and buffer tracts. build_splits.py
      draws the held-out PUMAs before it uses k (they depend only on --seed and
      --puma-holdout-frac), so any split built with the final seed and fraction gives
      the same pool, whatever its --buffer-k. No circularity, and no test tract enters.
      Buffer tracts are used here because the buffer itself depends on k; they are not
      test tracts, and no held-out tract is ever a pair partner.
  train       that split's training tracts only: a self-consistency check of its k
      (holes around the held-out PUMAs remove some neighbor pairs).
  all         every filtered tract, held-out PUMAs INCLUDED: uses test tracts' targets,
      so it is for comparison with earlier runs only, never for choosing k.

What it does:
  1. Loads the pool (data.py). Each pool tract goes in one of --random-folds random
     folds (seeded), as run_ridge_baseline.py --cv random does.
  2. Cross-validates the ridge configurations (default D6's 11; --widths/--gammas to
     restrict), picks the configuration with the highest weighted pooled R^2, and for
     each fold and target the alpha chosen on the other folds (held-out-fold selection).
  3. Refits at those choices and predicts each tract from the fit on the other folds:
     out-of-fold residuals = observed - predicted, per target.
  4. For neighbor rank j = 1..--kmax (j-th nearest tract out of ALL tracts, the same
     neighbors build_splits.py's buffer drops), the Pearson correlation between each
     pool tract's residual and its j-th neighbor's (when the neighbor is also in the
     pool), per target; then the weighted mean over targets. See correlogram.py.
  5. k = the smallest rank whose correlation is below --cutoff (default 0.1); also
     reported at --check-cutoffs (default 0.05, 0.2) to show how much the cutoff matters.

Run it on the shared split (any --buffer-k; built with the final seed and fraction):

    cd src/modeling
    python buffer_correlogram.py --dry-run
    python buffer_correlogram.py
    # faster: one configuration instead of D6's 11 (k barely depends on it; say so)
    python buffer_correlogram.py --widths 3072

then, if k changed, rebuild the split with the k it reports and update TUNED_BUFFER_K
in build_splits.py and D14 together:

    cd ../data_retrieval
    python build_splits.py --buffer-k <k>

Output, in data/runs/<run id>/artifacts/ (run id: UTC time, "buffer-k", the pool --
outside, train or all -- and a random suffix):
    report.txt         k at each cutoff, the curve, the ridge configuration used
    correlogram.csv    one row per rank: weighted correlation, per-family correlations,
                       pairs used, share of neighbors in the training pool, median and
                       90th-percentile distance in km
    correlogram.npz    rho[rank, target], pair counts, the curve, target ids, weights
    oof_residuals.npz  GEOID and residuals (float32) for every training-pool tract
    run_info.json      provenance, as run_ridge_baseline.py's
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import correlogram as CG  # noqa: E402
import data as D  # noqa: E402
import ridge_cp as R  # noqa: E402
from run_ridge_baseline import (build_configs, git_commit, parse_list,  # noqa: E402
                                random_folds, time_one_eigh)

DEFAULT_ALL_TRACTS = D.PROCESSED / "ACS" / "acs_tracts_all.parquet"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, default=D.PROCESSED / "splits" / "splits.parquet",
                   help="a build_splits.py split with the final --seed and --puma-holdout-frac "
                        "(any --buffer-k): its held-out PUMAs are left out of the pool")
    p.add_argument("--pool", choices=["outside-held-out", "train", "all"],
                   default="outside-held-out",
                   help="outside-held-out (default, for choosing k): training + buffer tracts; "
                        "train: training tracts only (a self-consistency check); all: every "
                        "filtered tract, test tracts included (comparison only)")
    p.add_argument("--random-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="seed for the random folds")
    p.add_argument("--widths", help="truncation configurations (see run_ridge_baseline.py)")
    p.add_argument("--gammas", help="penalty configurations (see run_ridge_baseline.py)")
    p.add_argument("--weights", choices=["uniform", "table"], default="uniform",
                   help="averaging over targets (U2/D12: uniform; table only as a sensitivity check)")
    p.add_argument("--kmax", type=int, default=200, help="largest neighbor rank to compute")
    p.add_argument("--cutoff", type=float, default=0.1)
    p.add_argument("--check-cutoffs", default="0.05,0.2",
                   help="other cutoffs to report, for sensitivity")
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--all-tracts", type=Path, default=DEFAULT_ALL_TRACTS,
                   help="every tract's point (GEOID, lat, lon), for neighbor ranks; the same "
                        "file build_splits.py's buffer uses")
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=D.DEFAULT_CACHE)
    p.add_argument("--allow-incomplete-build", action="store_true",
                   help="accept a SUBSET build (e.g. build_small_subset.py's), for testing")
    p.add_argument("--out-root", type=Path, default=D.REPO_ROOT / "data" / "runs")
    p.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    args = p.parse_args()
    if args.random_folds < 2:
        sys.exit("--random-folds must be at least 2")
    if args.kmax < 1:
        sys.exit("--kmax must be at least 1")
    cutoffs = [args.cutoff] + [c for c in parse_list(args.check_cutoffs) or [] if c != args.cutoff]

    t_start = time.time()
    if args.pool != "all" and not args.split_file.exists():
        sys.exit(f"no split file {args.split_file}: build one with build_splits.py (any "
                 "--buffer-k; the held-out PUMAs don't depend on it), or pass --split-file")
    with tempfile.TemporaryDirectory() as tmp:
        # The loader's "train" role marks the pool; the CV folds are redrawn below, so the
        # temporary split's folds are placeholders.
        if args.pool == "train":
            split_file = args.split_file
        else:
            if args.pool == "all":
                g = pd.read_parquet(args.tracts, columns=["GEOID"])["GEOID"].astype(str)
                sp = pd.DataFrame({"GEOID": g, "split": "train"})
            else:
                sp = D.read_split_file(args.split_file)
                sp["split"] = np.where(sp["role"] == "heldout", "held_out_puma", "train")
            tr_ = (sp["split"] == "train").to_numpy()
            sp["cv_fold"] = np.where(tr_, np.cumsum(tr_) % 2, -1)
            split_file = Path(tmp) / "pool.parquet"
            sp[["GEOID", "split", "cv_fold"]].to_parquet(split_file, index=False)
        ds = D.load_dataset(split_file, tracts_path=args.tracts, variables_path=args.variables,
                            cache_path=args.cache, weights=args.weights,
                            allow_incomplete_build=args.allow_incomplete_build,
                            eval_only_headline=False)   # U4 averages over training targets
    source = args.pool
    ds.info["split"] = {"pool": args.pool,
                        "split_file": None if args.pool == "all" else str(args.split_file),
                        "split_sha256": None if args.pool == "all" else D.sha256_file(args.split_file)}
    label = {"outside-held-out": "outside", "train": "train", "all": "all"}[source]
    pool_desc = {
        "outside-held-out": (f"every filtered tract outside the held-out PUMAs of "
                             f"{args.split_file} (training + buffer tracts; the held-out "
                             "PUMAs don't depend on k, so neither does this pool)"),
        "train": (f"training tracts of {args.split_file} (held-out PUMAs and buffer left "
                  "out; a self-consistency check of that split's k)"),
        "all": ("every filtered tract, held-out PUMAs INCLUDED (uses test tracts: for "
                "comparison only, NOT for choosing k)")}[source]
    rows = ds.rows("train")
    if not (ds.tracts["role"].to_numpy()[rows] == "train").all():
        sys.exit("internal error: non-train tracts in the training pool; nothing was run")
    folds = random_folds(len(rows), args.random_folds, args.seed)
    d = ds.X.shape[1]
    configs = build_configs(d, parse_list(args.widths, int), parse_list(args.gammas, float))
    patterns = R.missingness_patterns(ds.Y[rows])
    w = ds.targets["weight"].to_numpy()

    if not args.all_tracts.exists():
        sys.exit(f"no all-tracts file {args.all_tracts} (acs_national.py writes it); the "
                 "neighbor ranks must count every tract, as build_splits.py's buffer does")
    allp = pd.read_parquet(args.all_tracts, columns=["GEOID", "lat", "lon"])
    allp["GEOID"] = allp["GEOID"].astype(str)

    print(f"Pool: {pool_desc}; "
          f"{len(rows):,} tracts in {args.random_folds} random "
          f"folds (seed {args.seed}); {len(ds.targets)} targets ({args.weights} weights), "
          f"{len(patterns)} missingness patterns; configurations: "
          + ", ".join(f"w{wd}/g{g:g}" for wd, g in configs))
    print(f"Neighbors: ranks 1..{args.kmax} among {len(allp):,} tracts ({args.all_tracts}); "
          f"cutoffs {cutoffs}")

    if args.dry_run:
        e = time_one_eigh(d)
        cost = sum((wd / d) ** 3 for wd, _ in configs) + 1.0  # + the refit at the chosen one
        est = args.random_folds * len(patterns) * cost * e * 1.6
        print(f"One {d}x{d} eigendecomposition takes {e:.1f}s here; estimated time "
              f"{max(est / 60, 1):.0f} min, plus about a minute for sums and the correlogram. "
              "Dry run: nothing written.")
        return

    # 1-3: CV, selection, out-of-fold residuals
    cv = R.cross_validate(ds.X, ds.Y, rows, folds, configs)
    sel = R.select(cv["sse"], cv["sst"])
    scores = [R.weighted_mean(sel["r2_heldout_fold"][c], w) for c in range(len(configs))]
    best_c = int(np.nanargmax(scores))
    config = configs[best_c]
    alpha_index = sel["heldout_alpha_index"][:, best_c, :]
    print(f"Chosen configuration: width {config[0]}, gamma {config[1]:g} (weighted pooled "
          f"R^2 {scores[best_c]:.4f}, random folds)")
    P = R.oof_predictions(ds.X, ds.Y, rows, folds, config, alpha_index)
    res = ds.Y[rows] - P

    # 4: correlogram
    t0 = time.time()
    geo = ds.tracts["GEOID"].to_numpy(dtype=str)[rows]
    all_ids = allp["GEOID"].to_numpy()
    nb_all, km = CG.neighbor_ranks(all_ids, allp["lat"].to_numpy(), allp["lon"].to_numpy(),
                                   geo, args.kmax)
    pool_pos = np.full(len(all_ids), -1)          # all-tracts index -> row in res, or -1
    hit = pd.Index(all_ids).get_indexer(geo)
    pool_pos[hit] = np.arange(len(geo))
    nbr = pool_pos[nb_all]
    rho, npairs = CG.residual_correlogram(res, nbr)
    curve = CG.weighted_curve(rho, w)
    fam = ds.targets["family"].to_numpy()
    fams = sorted(set(fam))
    fam_curves = {f: CG.weighted_curve(rho[:, fam == f], w[fam == f]) for f in fams}
    print(f"correlogram: {time.time() - t0:.0f}s")

    # 5: k at each cutoff
    picks = {c: CG.choose_k(curve, c) for c in cutoffs}
    k = picks[args.cutoff]

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-buffer-k-{label}-"
              + uuid.uuid4().hex[:6])
    out = args.out_root / run_id / "artifacts"
    out.mkdir(parents=True)
    in_pool = (nbr >= 0).mean(axis=0)
    with open(out / "correlogram.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["rank", "rho_weighted"] + [f"rho_{f}" for f in fams]
                    + ["median_pairs_per_target", "share_neighbors_in_pool", "median_km", "p90_km"])
        for j in range(args.kmax):
            wr.writerow([j + 1, f"{curve[j]:.6g}"] + [f"{fam_curves[f][j]:.6g}" for f in fams]
                        + [int(np.median(npairs[j])), f"{in_pool[j]:.4f}",
                           f"{np.median(km[:, j]):.4g}", f"{np.percentile(km[:, j], 90):.4g}"])
    np.savez(out / "correlogram.npz", rho=rho, npairs=npairs, curve=curve,
             median_km=np.median(km, axis=0), target_ids=ds.targets["variable_id"].to_numpy(dtype=str),
             weights=w, cutoffs=np.array(cutoffs),
             k=np.array([picks[c] if picks[c] is not None else -1 for c in cutoffs]))
    np.savez_compressed(out / "oof_residuals.npz", geoid=geo, residuals=res.astype(np.float32),
                        folds=folds, target_ids=ds.targets["variable_id"].to_numpy(dtype=str))

    import scipy
    info = {"run_id": run_id, "command": sys.argv, "random_folds": args.random_folds,
            "seed": args.seed, "configs": configs, "chosen_config": config,
            "config_scores": scores, "alphas": R.ALPHAS.tolist(), "kmax": args.kmax,
            "cutoffs": cutoffs, "k": {str(c): picks[c] for c in cutoffs},
            "all_tracts": str(args.all_tracts), "all_tracts_sha256": D.sha256_file(args.all_tracts),
            "git_commit": git_commit(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    def kdesc(c):
        kc = picks[c]
        if kc is None:
            return f"none within {args.kmax} ranks (rerun with a larger --kmax)"
        tail = CG.max_after(curve, kc)
        return (f"k = {kc} (rho at rank {kc}: {curve[kc - 1]:.3f}; median distance "
                f"{np.median(km[:, kc - 1]):.2f} km; largest rho beyond it: {tail:.3f}"
                + (", crosses back above the cutoff" if tail >= c else "") + ")")

    lines = [f"Buffer k from the residual correlogram (U4): {run_id}",
             f"Pool: {pool_desc}",
             f"Ridge (D8) on MIND, {args.random_folds} random folds (seed {args.seed}) over "
             f"{len(rows):,} training-pool tracts; configuration width {config[0]}, gamma "
             f"{config[1]:g} (highest of {len(configs)}, weighted pooled R^2 {scores[best_c]:.4f}); "
             "alpha per fold and target chosen on the other folds",
             f"Residual correlation with the j-th nearest tract (of all {len(allp):,}; pairs "
             f"only where both are in the pool), {len(ds.targets)} targets, {args.weights} "
             f"weights" + (" (D12)" if args.weights == "uniform" else
                           " (NOT D12's: a sensitivity check)"),
             "", f"Cutoff {args.cutoff:g}: {kdesc(args.cutoff)}"]
    lines += [f"Cutoff {c:g}: {kdesc(c)}" for c in cutoffs[1:]]
    lines += ["  (the rank that first falls below the cutoff is itself buffered, so the nearest "
              "training tract left is at rank k + 1 or beyond)", "",
              "rank  rho    median km  in pool" + "".join(f"  {f[:10]:>10}" for f in fams)]
    show = sorted(set(list(range(1, min(args.kmax, 30) + 1))
                      + [r for r in (40, 50, 75, 100, 150, 200, 300, 500) if r <= args.kmax]))
    for j in show:
        lines.append(f"{j:>4}  {curve[j - 1]:.3f}  {np.median(km[:, j - 1]):>9.2f}  "
                     f"{in_pool[j - 1]:>7.2f}" + "".join(f"  {fam_curves[f][j - 1]:>10.3f}" for f in fams))
    if k is not None and source == "outside-held-out" and args.weights == "uniform":
        lines += ["", "If this differs from build_splits.py's TUNED_BUFFER_K, rebuild the split "
                      "with it (from src/data_retrieval/) and update TUNED_BUFFER_K and D14 together:",
                  f"  python build_splits.py --buffer-k {k}"]
    elif k is not None:
        lines += ["", "Not the decision run (needs --pool outside-held-out and uniform weights): "
                      "don't rebuild the split from this k."]
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
