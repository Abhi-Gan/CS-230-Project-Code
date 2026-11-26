#!/usr/bin/env python3
"""
run_poi_baseline.py -- plain (unchunked) ridge regression on any flat feature cache with a
"kind" in its manifest (build_poi_cache.py's POI-distance features by default; also used,
with --cache, for train_hgi.py's HGI embeddings or any other non-nested cache), scored
exactly like run_ridge_baseline.py's MIND ridge and run_coordinate_baseline.py's IDW, so
every such baseline compares directly on the same split, folds, targets and weights. The
run id, report title and the cache_kind passed to data.load_dataset all come from the
cache's own manifest["kind"] (e.g. "poi_distance", "hgi"), not from this script's name --
the name stuck from when there was only one such cache.

Usage:
    python run_poi_baseline.py --split-file ../../data/processed/splits/splits.parquet

    # fast iteration (needs a POI cache built with --limit matching the small tract file)
    python run_poi_baseline.py --split-file ../../data/processed-small/splits/splits.parquet \
        --tracts ../../data/processed-small/ACS/acs_tracts_filtered.parquet \
        --cache ../../data/processed/poi_distance_features_dryrun/poi_cache.npz --allow-incomplete-build

Only training-pool tracts (role "train") are used; held-out-PUMA and buffer tracts are
never read into a fit or a score. The split file's PUMA-grouped CV folds with the fold
buffer (D14) are used, same as the ridge and coordinate baselines. Which targets are
scored: the evaluation set (run_common.py), same as every other baseline.

Unlike MIND, POI-distance categories have no natural nested order (there's nothing to
truncate), so there's one configuration: plain ridge on every kept category at once
(ridge_cp.cross_validate's plain=True, gamma fixed at 1). Alpha is chosen two ways
(ridge_cp.select): on all folds (optimistic) and per fold on the other folds (honest,
reported). Means over targets use D12's weights; the +- is a jackknife over folds.

Also reports a training-side number: each fold's ridge fit scored in-sample, on the same
fit rows it was trained on (ridge_cp.cross_validate's include_train) -- not a held-out
check at all, but the natural ridge analog of run_coordinate_baseline.py's leave-one-out
training number, and what lets you tell whether a gap between this and validation reflects
a real geographic-transfer problem or just this input's general ceiling. Alpha is selected
independently for this side (its own held-out-fold selection over the training-side
scores), exactly as run_coordinate_baseline.py selects k independently for its two roles.

Output, in data/runs/<run id>/artifacts/ (run id: UTC time, the cache's manifest["kind"]
    tag -- "poi" or "hgi" so far -- a random suffix):
    report.txt       the summary, human-readable, for both validation and training
    summary.csv      one row per role ("val" or "train"): weighted mean pooled R^2 both
                     ways, jackknife SE, headline mean, targets scored
    per_target.csv   one row per target: pooled R^2 and alpha, for both roles
    scores.npz       SSE/SST/n_val (validation) and SSE_train/SST_train/n_train
                     (in-sample), alphas, target ids, eval_only and headline flags,
                     weights and folds
    run_info.json    provenance: command, inputs and their hashes, cache manifest (the
                     categories used and their CONUS counts), git commit, package versions
"""
from __future__ import annotations

import argparse
import csv
import json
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
from run_ridge_baseline import git_commit  # noqa: E402

POI_CACHE = D.PROCESSED / "poi_distance_features" / "poi_cache.npz"
KIND_LABELS = {"poi_distance": ("poi", "POI-distance"), "hgi": ("hgi", "HGI")}


def cache_kind_and_label(cache_path):
    """The run-id tag and human label for this cache, from its own manifest["kind"] --
    never hardcoded to "poi", so a run on a different cache (e.g. train_hgi.py's HGI
    embeddings) isn't mislabeled as a POI run."""
    with np.load(cache_path, allow_pickle=False) as npz:
        manifest = json.loads(str(npz["manifest"])) if "manifest" in npz.files else {}
    kind = manifest.get("kind")
    return KIND_LABELS.get(kind, (kind or "ridge", kind or "unlabeled")), manifest


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True,
                   help="C4 split file (build_splits.py; see data.py for format)")
    p.add_argument("--weights", choices=["uniform", "table"], default="uniform",
                   help="how targets are averaged in the report (D12: uniform)")
    p.add_argument("--exclude-family", action="append", default=[],
                   help="leave out a target family (the held-out family of a rotation)")
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=POI_CACHE,
                   help="build_poi_cache.py's output (default: data/processed/poi_distance_features/"
                        "poi_cache.npz)")
    p.add_argument("--allow-incomplete-build", action="store_true",
                   help="accept a SUBSET or missing BUILD_INFO.txt (fast-iteration runs)")
    p.add_argument("--out-root", type=Path, default=D.REPO_ROOT / "data" / "runs")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan; write nothing")
    C.add_target_args(p)
    args = p.parse_args()

    t_start = time.time()
    (tag, label), _ = cache_kind_and_label(args.cache)
    ds = D.load_dataset(args.split_file, tracts_path=args.tracts, variables_path=args.variables,
                        cache_path=args.cache, exclude_families=args.exclude_family,
                        weights=args.weights, allow_incomplete_build=args.allow_incomplete_build,
                        cache_kind=tag)
    rows = ds.rows("train")
    if not (ds.tracts["role"].to_numpy()[rows] == "train").all():
        sys.exit("internal error: non-train tracts in the training pool; nothing was run")
    tset = C.target_setup(ds, args)
    cols = tset["cols"]
    Y = ds.Y[:, cols]
    tg = ds.targets.iloc[cols].reset_index(drop=True)
    folds = ds.tracts["cv_fold"].to_numpy()[rows]
    exclude = C.fold_setup(ds, rows)["gap"]
    d = ds.X.shape[1]
    config = (d, 1.0)
    K = int(folds.max()) + 1
    categories = (ds.info.get("cache_manifest") or {}).get("categories")

    print(f"Split: {args.split_file}")
    print(f"Tracts by role: {ds.info['n_tracts_by_role']}; {K} PUMA-grouped folds with fold buffers")
    print(f"Targets: {tset['label']}")
    print(f"{len(cols)} targets scored ({args.weights} weights); {label} inputs: {d}-d"
          + (f" ({len(categories)} categories)" if categories else ""))

    if args.dry_run:
        print(f"Would run plain ridge (width {d}, gamma 1) over {K} folds on "
              f"{len(rows):,} training-pool tracts. Dry run: nothing written.")
        return

    cv = R.cross_validate(ds.X, Y, rows, folds, [config], exclude=exclude, plain=True,
                          include_train=True)
    sel = R.select(cv["sse"], cv["sst"])
    sel_tr = R.select(cv["sse_train"], cv["sst_train"])
    w = tset["weights"]
    is_tr = tg["is_training"].to_numpy(bool)

    r2_heldout, r2_heldout_tr = sel["r2_heldout_fold"][0], sel_tr["r2_heldout_fold"][0]
    r2_allfold, r2_allfold_tr = sel["r2_all_folds"][0], sel_tr["r2_all_folds"][0]
    se = R.jackknife_se(sel["heldout_sse"][:, 0], sel["heldout_sst"][:, 0], w)
    se_tr = R.jackknife_se(sel_tr["heldout_sse"][:, 0], sel_tr["heldout_sst"][:, 0], w)
    r2_headline = C.headline_mean(r2_heldout, tset)
    r2_main, r2_tr_main = R.weighted_mean(r2_heldout, w), R.weighted_mean(r2_heldout_tr, w)
    r2_all_main, r2_all_tr_main = R.weighted_mean(r2_allfold, w), R.weighted_mean(r2_allfold_tr, w)
    n_scored = int(np.isfinite(r2_heldout[is_tr]).sum())
    n_scored_tr = int(np.isfinite(r2_heldout_tr[is_tr]).sum())

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"-{tag}-" + uuid.uuid4().hex[:6]
    out = args.out_root / run_id / "artifacts"
    out.mkdir(parents=True)
    np.savez(out / "scores.npz", SSE=cv["sse"], SST=cv["sst"], R2=cv["r2"], n_val=cv["n_val"],
             SSE_train=cv["sse_train"], SST_train=cv["sst_train"], n_train=cv["n_train"],
             alphas=R.ALPHAS, config=np.array(config), target_ids=tset["ids"],
             eval_only=tset["eval_only"], headline=tset["headline"], weights=w, folds=folds)
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["role", "width", "gamma", "r2_heldout_fold_selection",
                                            "se_jackknife", "r2_all_fold_selection",
                                            "r2_headline_mean", "n_targets_scored"])
        wr.writeheader()
        wr.writerow({"role": "val", "width": d, "gamma": 1.0, "r2_heldout_fold_selection": r2_main,
                    "se_jackknife": se, "r2_all_fold_selection": r2_all_main,
                    "r2_headline_mean": r2_headline, "n_targets_scored": n_scored})
        wr.writerow({"role": "train", "width": d, "gamma": 1.0,
                    "r2_heldout_fold_selection": r2_tr_main, "se_jackknife": se_tr,
                    "r2_all_fold_selection": r2_all_tr_main,
                    "r2_headline_mean": C.headline_mean(r2_heldout_tr, tset),
                    "n_targets_scored": n_scored_tr})
    with open(out / "per_target.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable_id", "table", "family", "weight", "eval_only", "headline",
                    "r2_val_heldout_fold", "best_alpha_val",
                    "r2_train_heldout_fold", "best_alpha_train"])
        for v, row in tg.iterrows():
            ba = R.ALPHAS[sel["best_alpha_index"][0, v]] if np.isfinite(r2_allfold[v]) else float("nan")
            ba_tr = (R.ALPHAS[sel_tr["best_alpha_index"][0, v]]
                     if np.isfinite(r2_allfold_tr[v]) else float("nan"))
            wr.writerow([row["variable_id"], row["table"], row["family"], f"{w[v]:.6g}",
                        not row["is_training"], bool(row["is_headline"]),
                        f"{r2_heldout[v]:.6g}", f"{ba:g}",
                        f"{r2_heldout_tr[v]:.6g}", f"{ba_tr:g}"])

    import pandas as pd
    import scipy
    info = {"run_id": run_id, "command": sys.argv, "n_folds": K, "fold_buffer": True,
            "input_kind": tag, "input_width": d, "categories": categories, "targets": tset["label"],
            "target_analysis": tset["provenance"], "alphas": R.ALPHAS.tolist(),
            "git_commit": git_commit(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    lines = [f"Plain ridge baseline ({label} input): {run_id}",
             f"Split file: {args.split_file}; {K} PUMA-grouped folds with fold buffers (D14), "
             f"over {len(rows):,} training-pool tracts",
             f"Targets: {tset['label']}; {args.weights} weights over the training targets",
             f"Input: {d}-d {label} features"
             + (f" ({len(categories)} Overture categories, log1p km to 3 nearest)"
                if categories else ""),
             "", "Validation (held-out fold): weighted mean pooled R^2 over the scored "
                 "training targets (alpha per target by held-out-fold selection, +- "
                 "jackknife SE over folds; all-fold selection in brackets):",
             f"  {r2_main:.4f} +- {se:.4f}  [{r2_all_main:.4f}]  ({n_scored} targets)"
             + (f"; headline mean {r2_headline:.4f}" if np.isfinite(r2_headline) else "")]
    fam = tg["family"].to_numpy()
    lines += ["", "By family (validation):"]
    for fm in sorted(set(fam[is_tr])):
        m = (fam == fm) & is_tr
        lines.append(f"  {fm}: {R.weighted_mean(r2_heldout[m], w[m]):.4f} ({int(m.sum())} targets)")
    lines += ["", "Training (in-sample: each fold's ridge fit scored on its own fit rows, "
                  "not held out -- the generalization-gap analog of the coordinate "
                  "baseline's leave-one-out training number; alpha selected independently "
                  "for this side):",
             f"  {r2_tr_main:.4f} +- {se_tr:.4f}  [{r2_all_tr_main:.4f}]  ({n_scored_tr} targets)"]
    lines += ["", "By family (training):"]
    for fm in sorted(set(fam[is_tr])):
        m = (fam == fm) & is_tr
        lines.append(f"  {fm}: {R.weighted_mean(r2_heldout_tr[m], w[m]):.4f} ({int(m.sum())} targets)")
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
