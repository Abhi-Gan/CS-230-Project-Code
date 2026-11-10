#!/usr/bin/env python3
"""
run_mlp.py -- trains the Matryoshka MLP (mlp.py) with PUMA-grouped cross-validation and
scores its embedding with ridge probes (U5), the same way run_ridge_baseline.py scores
MIND, so the two tables compare directly.

Usage:
    # time it first (D11 step 1): data summary, model size, seconds per epoch; writes nothing
    python run_mlp.py --split-file ../../data/processed/splits/splits.parquet --dry-run

    # the milestone run: all 5 folds at full MIND width, gamma 1 (where D11 starts)
    python run_mlp.py --split-file ../../data/processed/splits/splits.parquet

    # another input configuration, or a learning rate for D11's tuning
    python run_mlp.py --split-file ... --width 128
    python run_mlp.py --split-file ... --gamma 3 --lr 3e-4

    # fast iteration: point at build_small_subset.py + build_splits.py's small output
    python run_mlp.py --split-file ../../data/processed-small/splits/splits.parquet \
        --tracts ../../data/processed-small/ACS/acs_tracts_filtered.parquet \
        --cache ../../data/processed-small/mind_embeddings/mind_cache.npz --allow-incomplete-build

For each fold f: train on the other folds' training-pool tracts (early stopping on whole
training PUMAs held out from those; mlp.py), embed every training-pool tract with that
model, fit ridge probes on the first m embedding dimensions using the other folds'
tracts, and score fold f. Probes run at every m from 1 to 128 (D1), or the ladder only
(--probe-widths ladder). Held-out-PUMA and buffer tracts are never trained on, embedded
or scored.

Scores (as in run_ridge_baseline.py): each target's pooled R^2 over the folds, alpha per
target chosen on the other folds (reported) or on all folds (optimistic, in brackets),
means with the U2 weights, +- a jackknife over folds. The D6 metric is the area under
the weighted-mean R^2 vs log2(m) curve over the ladder, divided by its length (so it is
the curve's average height).

Output, in data/runs/<run id>/ (run id: UTC time, "mlp", the split label, "w<width>g<gamma>",
a random suffix):
    artifacts/report.txt       the summary
    artifacts/summary.csv      one row per probe width m
    artifacts/per_target.csv   pooled R^2 per target at the ladder widths
    artifacts/scores.npz       SSE[fold, m, alpha, target], SST[fold, target], n_val,
                               widths, alphas, target ids, weights, folds
    artifacts/training_log.csv per fold and epoch: training and inner losses, seconds
    artifacts/run_info.json    settings, per-fold training summary, provenance, versions
    checkpoints/fold<f>.weights.h5 and fold<f>_transforms.npz  each fold's model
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
from run_ridge_baseline import git_commit, parse_list  # noqa: E402


def d6_auc(widths, r2_by_width, ladder):
    """Average height of the weighted-mean R^2 vs log2(m) curve over the ladder (D6)."""
    pos = {m: i for i, m in enumerate(widths)}
    xs = np.log2(np.array(ladder, float))
    ys = np.array([r2_by_width[pos[m]] for m in ladder], float)
    if not np.isfinite(ys).all():
        return float("nan")
    return float(np.trapz(ys, xs) / (xs[-1] - xs[0])) if len(xs) > 1 else float(ys[0])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True,
                   help="C4 split file (build_splits.py; see data.py for format)")
    p.add_argument("--folds", help="comma-separated folds to run (default all; a partial run "
                                   "can't do held-out-fold alpha selection and says so)")
    p.add_argument("--width", type=int, default=3072, help="MIND input width (a nested width)")
    p.add_argument("--gamma", type=float, default=1.0, help="chunk penalty ratio (D7)")
    p.add_argument("--hidden", default="1024,1024", help="hidden layer widths")
    p.add_argument("--dim", type=int, default=128, help="embedding width D (D2)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--inner-frac", type=float, default=0.08,
                   help="share of the training tracts (whole PUMAs) for early stopping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--probe-widths", choices=["all", "ladder"], default="all")
    p.add_argument("--weights", choices=["table", "uniform"], default="table")
    p.add_argument("--exclude-family", action="append", default=[])
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=D.DEFAULT_CACHE)
    p.add_argument("--allow-incomplete-build", action="store_true",
                   help="accept a SUBSET or missing BUILD_INFO.txt (fast-iteration runs "
                        "against build_small_subset.py's output)")
    p.add_argument("--out-root", type=Path, default=D.REPO_ROOT / "data" / "runs")
    p.add_argument("--dry-run", action="store_true",
                   help="time 30 training steps and estimate the run; write nothing")
    args = p.parse_args()

    R.chunk_edges(args.width)  # a MIND nested width
    if args.gamma <= 0:
        sys.exit("--gamma must be positive")
    hidden = parse_list(args.hidden, int)
    import mlp as M  # imports TensorFlow (slow), so after argument checks
    import tensorflow as tf
    import keras
    ladder = tuple(m for m in M.LADDER if m <= args.dim)
    if args.dim not in ladder:
        sys.exit(f"--dim must be a ladder width {M.LADDER}")

    ds = D.load_dataset(args.split_file, tracts_path=args.tracts, variables_path=args.variables,
                        cache_path=args.cache, exclude_families=args.exclude_family,
                        weights=args.weights, allow_incomplete_build=args.allow_incomplete_build)
    rows = ds.rows("train")
    if not (ds.tracts["role"].to_numpy()[rows] == "train").all():
        sys.exit("internal error: non-train tracts in the training pool; nothing was run")
    folds = ds.tracts["cv_fold"].to_numpy()[rows]
    pumas = ds.tracts["puma_id"].to_numpy()
    K = int(folds.max()) + 1
    run_folds = parse_list(args.folds, int) or list(range(K))
    if any(f not in range(K) for f in run_folds):
        sys.exit(f"--folds must be within 0..{K - 1}")
    u = ds.targets["weight"].to_numpy()
    widths = list(range(1, args.dim + 1)) if args.probe_widths == "all" else list(ladder)
    probe_cfg = [(m, 1.0) for m in widths]
    settings = dict(width=args.width, gamma=args.gamma, scale_fn=R.chunk_scale, hidden=hidden,
                    dim=args.dim, ladder=ladder, dropout=args.dropout, lr=args.lr,
                    weight_decay=args.weight_decay, batch_size=args.batch_size,
                    max_epochs=args.max_epochs, patience=args.patience,
                    inner_frac=args.inner_frac, seed=args.seed)

    print(f"Split: {args.split_file}; "
          f"{len(rows):,} training-pool tracts in {K} PUMA-grouped folds; "
          f"{len(ds.targets)} targets ({args.weights} weights)")
    print(f"Model: MIND width {args.width}, gamma {args.gamma:g} -> hidden {hidden} -> "
          f"embedding {args.dim}; heads at {list(ladder)}; AdamW lr {args.lr:g}, weight "
          f"decay {args.weight_decay:g}, batch {args.batch_size}, dropout {args.dropout:g}")
    print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}; devices: "
          + ", ".join(d.device_type for d in tf.config.list_physical_devices()))

    if args.dry_run:
        tr_rows = rows[folds != run_folds[0]]
        t0 = time.time()
        timing = dict(settings, max_epochs=1)
        model, _, hist = M.train_fold(ds.X, ds.Y, u, tr_rows, pumas[tr_rows], **timing,
                                      max_steps=30, log=lambda *_: None)
        per_step = (time.time() - t0) / 30
        n_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))
        steps = int(np.ceil(len(tr_rows) * (1 - args.inner_frac) / args.batch_size))
        print(f"{n_params:,} parameters. About {per_step * steps:.0f}s per epoch here "
              f"(first steps include setup, so this errs high); early stopping usually ends "
              f"well before --max-epochs {args.max_epochs}. At 40 epochs: ~"
              f"{per_step * steps * 40 * len(run_folds) / 60:.0f} min for {len(run_folds)} "
              "fold(s), plus a minute or two of probes. Dry run: nothing written.")
        return

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-mlp-split"
              + f"-w{args.width}g{args.gamma:g}-" + uuid.uuid4().hex[:6])
    out, ckpt = args.out_root / run_id / "artifacts", args.out_root / run_id / "checkpoints"
    out.mkdir(parents=True); ckpt.mkdir()

    V = ds.Y.shape[1]
    SSE = np.full((K, len(widths), len(R.ALPHAS), V), np.nan)
    SST = np.full((K, V), np.nan)
    n_val = np.zeros((K, V), dtype=int)
    Yp = ds.Y[rows]
    log_rows, fold_info = [], []
    t_start = time.time()
    for f in run_folds:
        print(f"\nFold {f}: training on {int((folds != f).sum()):,} tracts", flush=True)
        tr_rows = rows[folds != f]
        model, tf_, hist = M.train_fold(ds.X, ds.Y, u, tr_rows, pumas[tr_rows], **settings)
        model.save_weights(str(ckpt / f"fold{f}.weights.h5"))
        np.savez(ckpt / f"fold{f}_transforms.npz",
                 **{k: v for k, v in tf_.items() if isinstance(v, np.ndarray)})
        Z = M.embed(model, ds.X, rows, tf_)  # training-pool tracts only
        cvf = R.cross_validate(Z, Yp, np.arange(len(rows)), folds, probe_cfg, plain=True,
                               only_fold=f, log=lambda *_: None)
        SSE[f], SST[f], n_val[f] = cvf["sse"][f], cvf["sst"][f], cvf["n_val"][f]
        log_rows += [{"fold": f, **h} for h in hist]
        fold_info.append({"fold": f, "epochs": len(hist), "best_epoch": tf_["best_epoch"],
                          "best_inner_loss": tf_["best_inner_loss"], "n_fit": tf_["n_fit"],
                          "n_inner": tf_["n_inner"], "inner_pumas": tf_["inner_pumas"],
                          "seconds": round(sum(h["seconds"] for h in hist), 1)})
        print(f"  fold {f}: {len(hist)} epochs (best {tf_['best_epoch']}), "
              f"{fold_info[-1]['seconds']:.0f}s; probes scored", flush=True)

    sel = R.select(SSE, SST)
    partial = len(run_folds) < K
    summ = []
    for i, m in enumerate(widths):
        summ.append({"m": m,
                     "r2_heldout_fold_selection": R.weighted_mean(sel["r2_heldout_fold"][i], u),
                     "se_jackknife": R.jackknife_se(sel["heldout_sse"][:, i][run_folds],
                                                    sel["heldout_sst"][:, i][run_folds], u),
                     "r2_all_fold_selection": R.weighted_mean(sel["r2_all_folds"][i], u),
                     "n_targets_scored": int(np.isfinite(sel["r2_heldout_fold"][i]).sum())})
    key = "r2_all_fold_selection" if partial else "r2_heldout_fold_selection"
    per_key = "r2_all_folds" if partial else "r2_heldout_fold"  # the matching per-target array
    auc = d6_auc(widths, [s[key] for s in summ], ladder)

    np.savez(out / "scores.npz", SSE=SSE, SST=SST, n_val=n_val, widths=np.array(widths),
             alphas=R.ALPHAS, target_ids=ds.targets["variable_id"].to_numpy(dtype=str),
             weights=u, folds=folds, run_folds=np.array(run_folds))
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summ[0])); wr.writeheader(); wr.writerows(summ)
    with open(out / "training_log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(log_rows[0])); wr.writeheader(); wr.writerows(log_rows)
    pos = {m: i for i, m in enumerate(widths)}
    with open(out / "per_target.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable_id", "table", "family", "weight"] + [f"r2_m{m}" for m in ladder])
        for v, row in ds.targets.iterrows():
            wr.writerow([row["variable_id"], row["table"], row["family"], f"{row['weight']:.6g}"]
                        + [f"{sel[per_key][pos[m], v]:.6g}" for m in ladder])

    import pandas as pd
    import scipy
    info = {"run_id": run_id, "command": sys.argv, "settings": {k: v for k, v in settings.items()
                                                                 if k != "scale_fn"},
            "probe_widths": args.probe_widths, "folds_run": run_folds, "partial": partial,
            "d6_auc": auc, "folds": fold_info, "git_commit": git_commit(),
            "versions": {"tensorflow": tf.__version__, "keras": keras.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    sel_label = ("all-fold selection (PARTIAL run: held-out-fold selection needs all folds)"
                 if partial else "held-out-fold selection, +- jackknife SE; all-fold in brackets")
    lines = [f"Matryoshka MLP (mlp.py): {run_id}",
             f"Split: {args.split_file}; folds run: {run_folds}"
             + ("  [PARTIAL]" if partial else ""),
             f"Input: MIND width {args.width}, gamma {args.gamma:g}; hidden {hidden}; embedding "
             f"{args.dim}; lr {args.lr:g}, weight decay {args.weight_decay:g}, batch "
             f"{args.batch_size}, dropout {args.dropout:g}, seed {args.seed}",
             "", f"Probe R^2 by prefix size m (weighted mean pooled R^2; {sel_label}):"]
    for m in ladder:
        s = summ[pos[m]]
        lines.append(f"  m {m:>3}: {s[key]:.4f}"
                     + ("" if partial else f" +- {s['se_jackknife']:.4f} "
                                           f"[{s['r2_all_fold_selection']:.4f}]")
                     + f"  ({s['n_targets_scored']} targets)")
    lines.append(f"D6 metric (average of the curve over log2 m, ladder): {auc:.4f}")
    fam = ds.targets["family"].to_numpy()
    full = pos[args.dim]
    lines += ["", f"By family at m = {args.dim}:"]
    for fm in sorted(set(fam)):
        msk = fam == fm
        vals = sel[per_key][full][msk]
        lines.append(f"  {fm}: {R.weighted_mean(vals, u[msk]):.4f} ({int(msk.sum())} targets)")
    lines += ["", "Training (early stopping on held-out training PUMAs):"]
    for fi in fold_info:
        lines.append(f"  fold {fi['fold']}: {fi['epochs']} epochs, best {fi['best_epoch']}, "
                     f"{fi['seconds']:.0f}s; inner PUMAs {fi['inner_pumas']}")
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
