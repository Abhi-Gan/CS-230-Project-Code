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

    # the main design (D12(b)): pruned training targets, as decided by analyze_targets.py
    # for this split (or all of them under its fallback); the comparisons
    python run_mlp.py --split-file ... --train-targets all
    python run_mlp.py --split-file ... --train-targets reliability

    # a held-out-family rotation (D17): loss weight 0 on one family's targets, which stay
    # in the evaluation set, so the probes measure transfer; compare with transfer_report.py
    python run_mlp.py --split-file ... --holdout-family demographics

    # fast iteration: point at build_small_subset.py + build_splits.py's small output
    python run_mlp.py --split-file ../../data/processed-small/splits/splits.parquet \
        --tracts ../../data/processed-small/ACS/acs_tracts_filtered.parquet \
        --cache ../../data/processed-small/mind_embeddings/mind_cache.npz --allow-incomplete-build

For each fold f, with the split file's roles for that fold (build_splits.py, D14): train
on the "fit" tracts, stopping early on the "stop" tracts (whole PUMAs with their own
buffer); embed every training-pool tract; fit ridge probes on the first m embedding
dimensions using the other folds' tracts outside the fold buffer ("gap" tracts are never
fit on); score fold f. Probes run at every m from 1 to 128 (D1), or the ladder only
(--probe-widths ladder). Held-out-PUMA and buffer tracts are never trained on, embedded
or scored.

Targets (run_common.py, target_variants.py):
    loss      --train-targets (D12(b)): "main" (default: the analysis's main design,
              "pruned", or "all" under its fallback), or a comparison, "all" or
              "reliability". Evaluation-only headline subtotals get loss weight 0 always.
    scored    the evaluation set, the same in every variant: the kept training targets
              plus the evaluation-only headline subtotals. Pruned targets are never scored.
    held out  --holdout-family F (D17): the variant's weights with every target of family
              F set to 0, in the training and the early-stopping loss alike, so F can't
              shape the embedding; F's targets stay in the evaluation set and the probes
              score them (transfer). Not --exclude-family, which also drops F from scoring.
              Recorded in the run's settings, so no sweep reuses it for an all-families run.
    report    --weights (default "uniform", D12): how the scored training targets are
              averaged in the summary and the D6 metric; the headline variables also get
              an equal-weight mean of their own. compare_runs.py compares variant runs
              with D12's decision rule.

Scores (as in run_ridge_baseline.py): each target's pooled R^2 over the folds, alpha per
target chosen on the other folds (reported) or on all folds (optimistic, in brackets),
means with the report weights, +- a jackknife over folds. The D6 metric is the area under
the weighted-mean R^2 vs log2(m) curve over the ladder, divided by its length (so it is
the curve's average height).

Also reports a training-side number per probe width: each fold's probe scored in-sample,
on the same fit rows it was trained on (ridge_cp.cross_validate's include_train, on by
default) -- not held out at all, but the natural analog of run_coordinate_baseline.py's
leave-one-out training number, and what lets you tell whether a gap between this and the
validation curve reflects a real geographic-transfer problem or just this input's general
ceiling. Alpha is selected independently for this side, exactly as the validation side
does.

Full-information check (--full-info, D3's upper reference): the same training with no
embedding bottleneck (mlp.FullInfoMLP), scored on its own predictions for each validation
fold -- no probes, no alpha, no ladder. Pooled R^2 per target exactly as above (SST around
each fold's own mean). ceiling_check.py sets it beside ridge on full MIND and the
Matryoshka probes, with paired fold-jackknife SEs. Run id says "mlpfull"; the
artifacts are the same files without the probe-width columns.

    python run_mlp.py --split-file ../../data/processed/splits/splits.parquet --full-info

Output, in data/runs/<run id>/ (run id: UTC time, "mlp", the split label, "w<width>g<gamma>",
the training-target variant, "heldout-<family>" for a held-out-family run, a random suffix):
    artifacts/report.txt       the summary
    artifacts/summary.csv      one row per probe width m
    artifacts/per_target.csv   pooled R^2 per target at the ladder widths
    artifacts/scores.npz       SSE/SST/n_val (validation) and SSE_train/SST_train/n_train
                               (in-sample), each [fold, m, alpha, target] or [fold, target],
                               widths, alphas, target ids, eval_only and headline flags,
                               weights (report), loss_weights, folds, run_folds (scored
                               targets only)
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
import run_common as C  # noqa: E402
import target_variants as TV  # noqa: E402
from run_ridge_baseline import git_commit, parse_list  # noqa: E402


def d6_auc(widths, r2_by_width, ladder):
    """Average height of the weighted-mean R^2 vs log2(m) curve over the ladder (D6).
    The trapezoid rule is written out: np.trapz is deprecated in NumPy 2 and
    np.trapezoid doesn't exist before it."""
    pos = {m: i for i, m in enumerate(widths)}
    xs = np.log2(np.array(ladder, float))
    ys = np.array([r2_by_width[pos[m]] for m in ladder], float)
    if not np.isfinite(ys).all():
        return float("nan")
    if len(xs) == 1:
        return float(ys[0])
    area = float(np.sum((ys[1:] + ys[:-1]) / 2 * np.diff(xs)))
    return area / float(xs[-1] - xs[0])


def unit_scale(width, gamma):
    return np.ones(width)


def probe_curve_lines(ladder, summ, pos, key, n_key, se_key=None, all_key=None,
                      headline_key=None, partial=False):
    """One report line per ladder width m, shared by the validation and training-side
    probe curves: value, optionally +- jackknife SE [all-fold selection], targets scored,
    optionally a headline mean (validation only)."""
    lines = []
    for m in ladder:
        s = summ[pos[m]]
        line = f"  m {m:>3}: {s[key]:.4f}"
        if not partial and se_key:
            line += f" +- {s[se_key]:.4f} [{s[all_key]:.4f}]"
        line += f"  ({s[n_key]} targets)"
        if headline_key and np.isfinite(s[headline_key]):
            line += f"; headline {s[headline_key]:.4f}"
        lines.append(line)
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True,
                   help="C4 split file (build_splits.py, with per-fold roles; see data.py)")
    p.add_argument("--folds", help="comma-separated folds to run (default all; a partial run "
                                   "can't do held-out-fold alpha selection and says so)")
    p.add_argument("--input-kind", choices=["mind", "hgi", "raw"], default="mind")
    p.add_argument("--width", type=int,
                   help="MIND nested input width (default 128, chosen by the tuning sweep, D11); "
                        "HGI and raw inputs use their entire vector")
    p.add_argument("--gamma", type=float, default=1.0, help="chunk penalty ratio (D7)")
    p.add_argument("--hidden", default="512,512",
                   help="hidden layer widths (512,512: chosen by the 1-SE capacity sweep, D11)")
    p.add_argument("--dim", type=int, default=128, help="embedding width D (D2)")
    p.add_argument("--single-head", action="store_true",
                   help="train one head at --dim only, no nested ladder (D1's "
                        "fixed-size, non-Matryoshka baseline)")
    p.add_argument("--dropout", type=float, default=0.3, help="(0.3: tuning sweep, D11)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2, help="(1e-2: tuning sweep, D11)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0,
                   help="initialization and batch order (the early-stopping sets are the split file's)")
    p.add_argument("--probe-widths", choices=["all", "ladder"], default="all")
    p.add_argument("--weights", choices=["uniform", "table"], default="uniform",
                   help="report weights (D12: uniform); the loss weights come from --train-targets")
    p.add_argument("--exclude-family", action="append", default=[])
    p.add_argument("--holdout-family",
                   help="D17: loss weight 0 (training and early stopping) on this family's "
                        "targets, which stay in the evaluation set: the probes then score "
                        "transfer to variables the embedding never trained on "
                        "(transfer_report.py compares the rotations)")
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=D.DEFAULT_CACHE)
    p.add_argument("--allow-incomplete-build", action="store_true",
                   help="accept a SUBSET or missing BUILD_INFO.txt (fast-iteration runs "
                        "against build_small_subset.py's output)")
    p.add_argument("--out-root", type=Path, default=D.REPO_ROOT / "data" / "runs")
    p.add_argument("--full-info", action="store_true",
                   help="train the full-information MLP (no bottleneck, D3) and score its own "
                        "predictions; the ceiling check (ceiling_check.py)")
    p.add_argument("--print-settings", action="store_true",
                   help="print the settings run_info.json would record (JSON) and exit; "
                        "loads no data (run_tuning_sweep.py uses it to reuse matching runs)")
    p.add_argument("--dry-run", action="store_true",
                   help="time 30 training steps and estimate the run; write nothing")
    C.add_target_args(p, default_variant="main")
    args = p.parse_args()

    if args.gamma <= 0:
        sys.exit("--gamma must be positive")
    if args.single_head and args.full_info:
        p.error("--single-head (a one-head Matryoshka ladder at --dim) and --full-info "
                "(no bottleneck at all) are different baselines; pick one")
    if args.holdout_family is not None:
        if args.full_info:
            p.error("--holdout-family needs the Matryoshka embedding and its probes; the "
                    "full-information model (--full-info) has neither")
        if args.holdout_family in args.exclude_family:
            p.error(f"--holdout-family {args.holdout_family} is also --exclude-family: "
                    "excluding drops it from scoring, so nothing would measure transfer")
    scale_fn = R.chunk_scale
    if args.input_kind == "hgi":
        if args.width is not None or args.gamma != 1.0:
            p.error("HGI uses its entire input vector and gamma 1")
        with np.load(args.cache, allow_pickle=False) as cache:
            manifest = json.loads(str(cache["manifest"])) if "manifest" in cache.files else {}
        if manifest.get("kind") != "hgi":
            p.error("--input-kind hgi expects the cache exported by train_hgi.py")
        args.width = manifest["training"]["width"]
        scale_fn = unit_scale
    elif args.input_kind == "raw":
        if args.width is not None or args.gamma != 1.0:
            p.error("--input-kind raw uses its entire input vector and gamma 1")
        with np.load(args.cache, allow_pickle=False) as cache:
            args.width = cache["embedding"].shape[1]
        scale_fn = unit_scale
    else:
        args.width = args.width if args.width is not None else 128   # D11
        R.chunk_edges(args.width)
    args.input_label = (f"HGI width {args.width}" if args.input_kind == "hgi"
                        else f"raw {args.width}-d input" if args.input_kind == "raw"
                        else f"MIND width {args.width}, gamma {args.gamma:g}")
    hidden = parse_list(args.hidden, int)
    import mlp as M  # imports TensorFlow (slow), so after argument checks
    import tensorflow as tf
    import keras
    if args.dim not in M.LADDER:
        sys.exit(f"--dim must be a ladder width {M.LADDER}")
    ladder = (args.dim,) if args.single_head else tuple(m for m in M.LADDER if m <= args.dim)
    settings = dict(width=args.width, gamma=args.gamma, scale_fn=scale_fn, hidden=hidden,
                    dim=args.dim, ladder=ladder, dropout=args.dropout, lr=args.lr,
                    weight_decay=args.weight_decay, batch_size=args.batch_size,
                    max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
                    full_info=args.full_info)
    if args.holdout_family is not None:   # D17; absent otherwise (older runs match as before)
        settings["holdout_family"] = args.holdout_family
    # what mlp.train_fold takes: holdout_family is recorded, not a training setting (it
    # acts through the loss weights u)
    fold_kw = {k: v for k, v in settings.items() if k != "holdout_family"}
    if args.print_settings:   # what run_info.json's "settings" will hold; no data loaded
        print(json.dumps({k: v for k, v in settings.items() if k != "scale_fn"}))
        return

    ds = D.load_dataset(args.split_file, tracts_path=args.tracts, variables_path=args.variables,
                        cache_path=args.cache, exclude_families=args.exclude_family,
                        weights=args.weights, allow_incomplete_build=args.allow_incomplete_build,
                        cache_kind=args.input_kind)
    if args.input_kind == "hgi" and ds.X.shape[1] != args.width:
        p.error("HGI cache width differs from its training manifest")
    rows = ds.rows("train")
    if not (ds.tracts["role"].to_numpy()[rows] == "train").all():
        sys.exit("internal error: non-train tracts in the training pool; nothing was run")
    folds = ds.tracts["cv_fold"].to_numpy()[rows]
    fs = C.fold_setup(ds, rows)
    K = fs["K"]
    run_folds = parse_list(args.folds, int) or list(range(K))
    if any(f not in range(K) for f in run_folds):
        sys.exit(f"--folds must be within 0..{K - 1}")
    tset = C.target_setup(ds, args, variant=args.train_targets)
    holdout = None
    if args.holdout_family is not None:  # D17: zero the family's loss weights, keep it scored
        u_variant = tset["u"]
        try:
            tset["u"], held_all = TV.holdout_weights(
                u_variant, ds.targets["family"].to_numpy(dtype=str), args.holdout_family)
        except TV.VariantError as e:
            sys.exit(f"targets: {e}")
        zeroed = held_all & (u_variant > 0)
        held_scored = held_all[tset["cols"]] & ~tset["eval_only"]
        if not held_scored.any():
            sys.exit(f"targets: no target of family {args.holdout_family!r} is in the evaluation "
                     "set, so nothing would measure transfer")
        holdout = {"family": args.holdout_family,
                   "n_zeroed": int(zeroed.sum()),
                   "zeroed_ids": ds.targets["variable_id"].to_numpy(dtype=str)[zeroed].tolist(),
                   "n_scored": int(held_scored.sum())}
    u, cols = tset["u"], tset["cols"]                   # loss weights (all loaded targets)
    tg = ds.targets.iloc[cols].reset_index(drop=True)   # the scored targets
    w_rep = tset["weights"]   # report weights over the scored training targets; 0 if evaluation-only
    is_tr = tg["is_training"].to_numpy(bool)
    n_loss = int((u > 0).sum())
    widths = list(range(1, args.dim + 1)) if args.probe_widths == "all" else list(ladder)
    probe_cfg = [(m, 1.0) for m in widths]
    puma = ds.tracts["puma_id"].astype(str).to_numpy()[rows]

    print(f"Split: {args.split_file}; {len(rows):,} training-pool tracts in {K} PUMA-grouped "
          "folds with fold buffers")
    print(f"Targets: {tset['label']}")
    print(f"Training targets: {tset['variant']} (asked for {args.train_targets}); {n_loss} of "
          f"{len(u)} loaded targets with loss weight > 0; {len(cols)} scored")
    if holdout:
        print(f"Held-out family (D17): {holdout['family']}: {holdout['n_zeroed']} targets set to "
              f"loss weight 0; {holdout['n_scored']} of them scored (transfer)")
    print(f"Model: {args.input_label} -> hidden {hidden} -> "
          + ("all targets (full-information, no bottleneck)" if args.full_info else
             f"embedding {args.dim}; heads at {list(ladder)}")
          + f"; AdamW lr {args.lr:g}, weight "
          f"decay {args.weight_decay:g}, batch {args.batch_size}, dropout {args.dropout:g}")
    print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}; devices: "
          + ", ".join(d.device_type for d in tf.config.list_physical_devices()))

    if args.dry_run:
        f0 = run_folds[0]
        fit, stop = rows[fs["mlp_fit"][f0]], rows[fs["mlp_stop"][f0]]
        t0 = time.time()
        model, _, _ = M.train_fold(ds.X, ds.Y, u, fit, stop, **dict(fold_kw, max_epochs=1),
                                   max_steps=30, log=lambda *_: None)
        per_step = (time.time() - t0) / 30
        n_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))
        steps = int(np.ceil(len(fit) / args.batch_size))
        print(f"{n_params:,} parameters. About {per_step * steps:.0f}s per epoch here "
              f"(first steps include setup, so this errs high); early stopping usually ends "
              f"well before --max-epochs {args.max_epochs}. At 40 epochs: ~"
              f"{per_step * steps * 40 * len(run_folds) / 60:.0f} min for {len(run_folds)} "
              "fold(s), plus a minute or two of probes. Dry run: nothing written.")
        return

    if args.full_info:
        return run_full_info(args, ds, rows, folds, fs, run_folds, tset, settings, puma, hidden,
                             M, tf, keras)

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-mlp-split"
              + f"-w{args.width}g{args.gamma:g}-{tset['variant']}-"
              + (f"heldout-{holdout['family']}-" if holdout else "") + uuid.uuid4().hex[:6])
    out, ckpt = args.out_root / run_id / "artifacts", args.out_root / run_id / "checkpoints"
    out.mkdir(parents=True); ckpt.mkdir()

    V = len(cols)
    SSE = np.full((K, len(widths), len(R.ALPHAS), V), np.nan)
    SST = np.full((K, V), np.nan)
    n_val = np.zeros((K, V), dtype=int)
    SSE_tr = np.full((K, len(widths), len(R.ALPHAS), V), np.nan)
    SST_tr = np.full((K, V), np.nan)
    n_train = np.zeros((K, V), dtype=int)
    Yp = ds.Y[rows][:, cols]
    log_rows, fold_info = [], []
    t_start = time.time()
    for f in run_folds:
        fit, stop = rows[fs["mlp_fit"][f]], rows[fs["mlp_stop"][f]]
        print(f"\nFold {f}: fitting on {len(fit):,} tracts, early stopping on {len(stop):,} "
              f"({int(fs['gap'][f].sum()):,} in the fold buffer, never used)", flush=True)
        model, tf_, hist = M.train_fold(ds.X, ds.Y, u, fit, stop, **fold_kw)
        n_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))
        model.save_weights(str(ckpt / f"fold{f}.weights.h5"))
        np.savez(ckpt / f"fold{f}_transforms.npz",
                 **{k: v for k, v in tf_.items() if isinstance(v, np.ndarray)})
        Z = M.embed(model, ds.X, rows, tf_)  # training-pool tracts only
        cvf = R.cross_validate(Z, Yp, np.arange(len(rows)), folds, probe_cfg, plain=True,
                               only_fold=f, exclude=fs["gap"], log=lambda *_: None)
        SSE[f], SST[f], n_val[f] = cvf["sse"][f], cvf["sst"][f], cvf["n_val"][f]
        SSE_tr[f], SST_tr[f], n_train[f] = cvf["sse_train"][f], cvf["sst_train"][f], cvf["n_train"][f]
        log_rows += [{"fold": f, **h} for h in hist]
        fold_info.append({"fold": f, "epochs": len(hist), "best_epoch": tf_["best_epoch"],
                          "best_inner_loss": tf_["best_inner_loss"], "n_fit": tf_["n_fit"],
                          "n_stop": tf_["n_stop"], "n_gap": int(fs["gap"][f].sum()),
                          "stop_pumas": sorted(set(puma[fs["mlp_stop"][f]].tolist())),
                          "seconds": round(sum(h["seconds"] for h in hist), 1)})
        print(f"  fold {f}: {len(hist)} epochs (best {tf_['best_epoch']}), "
              f"{fold_info[-1]['seconds']:.0f}s; probes scored", flush=True)

    sel = R.select(SSE, SST)
    sel_tr = R.select(SSE_tr, SST_tr)
    partial = len(run_folds) < K
    summ = []
    for i, m in enumerate(widths):
        summ.append({"m": m,
                     "r2_heldout_fold_selection": R.weighted_mean(sel["r2_heldout_fold"][i], w_rep),
                     "se_jackknife": R.jackknife_se(sel["heldout_sse"][:, i][run_folds],
                                                    sel["heldout_sst"][:, i][run_folds], w_rep),
                     "r2_all_fold_selection": R.weighted_mean(sel["r2_all_folds"][i], w_rep),
                     "r2_headline_mean": C.headline_mean(
                         sel["r2_all_folds" if partial else "r2_heldout_fold"][i], tset),
                     "n_targets_scored": int(np.isfinite(sel["r2_heldout_fold"][i][is_tr]).sum()),
                     "r2_train_heldout_fold_selection": R.weighted_mean(
                         sel_tr["r2_heldout_fold"][i], w_rep),
                     "se_train_jackknife": R.jackknife_se(sel_tr["heldout_sse"][:, i][run_folds],
                                                          sel_tr["heldout_sst"][:, i][run_folds], w_rep),
                     "r2_train_all_fold_selection": R.weighted_mean(sel_tr["r2_all_folds"][i], w_rep),
                     "n_targets_train_scored": int(
                         np.isfinite(sel_tr["r2_heldout_fold"][i][is_tr]).sum())})
    key = "r2_all_fold_selection" if partial else "r2_heldout_fold_selection"
    key_tr = "r2_train_all_fold_selection" if partial else "r2_train_heldout_fold_selection"
    per_key = "r2_all_folds" if partial else "r2_heldout_fold"  # the matching per-target array
    per_key_tr = "r2_all_folds" if partial else "r2_heldout_fold"
    auc = d6_auc(widths, [s[key] for s in summ], ladder)

    np.savez(out / "scores.npz", SSE=SSE, SST=SST, n_val=n_val, SSE_train=SSE_tr, SST_train=SST_tr,
             n_train=n_train, widths=np.array(widths), alphas=R.ALPHAS, target_ids=tset["ids"],
             eval_only=tset["eval_only"], headline=tset["headline"], weights=w_rep,
             loss_weights=u[cols], folds=folds, run_folds=np.array(run_folds))
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summ[0])); wr.writeheader(); wr.writerows(summ)
    with open(out / "training_log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(log_rows[0])); wr.writeheader(); wr.writerows(log_rows)
    pos = {m: i for i, m in enumerate(widths)}
    with open(out / "per_target.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable_id", "table", "family", "weight", "loss_weight", "eval_only",
                     "headline"] + [f"r2_m{m}" for m in ladder] + [f"r2_train_m{m}" for m in ladder])
        for v, row in tg.iterrows():
            wr.writerow([row["variable_id"], row["table"], row["family"], f"{w_rep[v]:.6g}",
                         f"{u[cols][v]:.6g}", not row["is_training"], bool(row["is_headline"])]
                        + [f"{sel[per_key][pos[m], v]:.6g}" for m in ladder]
                        + [f"{sel_tr[per_key_tr][pos[m], v]:.6g}" for m in ladder])

    import pandas as pd
    import scipy
    info = {"run_id": run_id, "command": sys.argv, "settings": {k: v for k, v in settings.items()
                                                                 if k != "scale_fn"},
            "probe_widths": args.probe_widths, "folds_run": run_folds, "partial": partial,
            "train_targets": tset["variant"], "train_targets_requested": args.train_targets,
            "holdout_family": args.holdout_family, "holdout": holdout,
            "report_weights": args.weights, "n_targets_in_loss": n_loss,
            "n_targets_scored": int(len(cols)), "targets": tset["label"],
            "target_analysis": tset["provenance"], "fold_buffer": True,
            "d6_auc": auc, "n_params": n_params, "folds": fold_info, "git_commit": git_commit(),
            "versions": {"tensorflow": tf.__version__, "keras": keras.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    sel_label = ("all-fold selection (PARTIAL run: held-out-fold selection needs all folds)"
                 if partial else "held-out-fold selection, +- jackknife SE; all-fold in brackets")
    lines = [f"Matryoshka MLP (mlp.py): {run_id}",
             f"Split: {args.split_file}; folds run: {run_folds}"
             + ("  [PARTIAL]" if partial else "") + "; PUMA-grouped folds with fold buffers (D14)",
             f"Input: {args.input_label}; hidden {hidden}; embedding "
             f"{args.dim}; lr {args.lr:g}, weight decay {args.weight_decay:g}, batch "
             f"{args.batch_size}, dropout {args.dropout:g}, seed {args.seed}",
             f"Training targets: {tset['variant']} ({n_loss} targets with loss weight > 0)"
             + (f"; family {holdout['family']} HELD OUT (D17): its {holdout['n_zeroed']} "
                "targets have loss weight 0 in training and early stopping, and are scored "
                "as transfer" if holdout else ""),
             f"Scored: {tset['label']}; report weights {args.weights}",
             "", f"Probe R^2 by prefix size m (weighted mean pooled R^2 over the scored training "
                 f"targets; {sel_label}; equal-weight headline mean last):"]
    lines += probe_curve_lines(ladder, summ, pos, key, "n_targets_scored", "se_jackknife",
                               "r2_all_fold_selection", "r2_headline_mean", partial)
    lines.append(f"D6 metric (average of the curve over log2 m, ladder): {auc:.4f}")
    fam = tg["family"].to_numpy()
    full = pos[args.dim]
    lines += ["", f"By family at m = {args.dim} (scored training targets):"]
    for fm in sorted(set(fam[is_tr])):
        msk = (fam == fm) & is_tr
        vals = sel[per_key][full][msk]
        lines.append(f"  {fm}: {R.weighted_mean(vals, w_rep[msk]):.4f} ({int(msk.sum())} targets)"
                     + ("  [HELD OUT: never trained]" if holdout and fm == holdout["family"] else ""))
    if holdout:
        held = (fam == holdout["family"]) & is_tr
        kept = ~held & is_tr
        lines += ["", f"Held-out family {holdout['family']} (transfer: probes on an embedding "
                      f"never trained on it) vs the families trained, by prefix size m "
                      f"({sel_label.split(',')[0]}):"]
        for m in ladder:
            r2m = sel[per_key][pos[m]]
            lines.append(f"  m {m:>3}: held out {R.weighted_mean(r2m[held], w_rep[held]):.4f} "
                         f"({int(held.sum())} targets)   trained "
                         f"{R.weighted_mean(r2m[kept], w_rep[kept]):.4f} ({int(kept.sum())})")
        lines.append(f"  Prefixes wider than this run's {n_loss} training targets are not all "
                     "constrained by its loss (D2); transfer_report.py compares rotations at "
                     "the widest ladder prefix every rotation constrains.")
    lines += ["", "Training (in-sample: each fold's probe scored on its own fit rows, not held "
                  "out -- the generalization-gap analog of run_coordinate_baseline.py's "
                  "leave-one-out training number; alpha selected independently for this side):"]
    lines += probe_curve_lines(ladder, summ, pos, key_tr, "n_targets_train_scored",
                               "se_train_jackknife", "r2_train_all_fold_selection", partial=partial)
    lines += ["", "Training (fit / early-stopping sets from the split file):"]
    for fi in fold_info:
        lines.append(f"  fold {fi['fold']}: {fi['epochs']} epochs, best {fi['best_epoch']}, "
                     f"{fi['seconds']:.0f}s; fit {fi['n_fit']:,}, early stopping "
                     f"{fi['n_stop']:,} tracts in {len(fi['stop_pumas'])} PUMAs, fold buffer "
                     f"{fi['n_gap']:,} (listed in run_info.json)")
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


def run_full_info(args, ds, rows, folds, fs, run_folds, tset, settings, puma, hidden, M, tf,
                  keras):
    """--full-info: train mlp.FullInfoMLP per fold on the same fit / stop roles and score
    its predictions on the validation fold directly (D3's upper reference)."""
    import pandas as pd
    import scipy
    K = fs["K"]
    u, cols, w_rep = tset["u"], tset["cols"], tset["weights"]
    tg = ds.targets.iloc[cols].reset_index(drop=True)
    is_tr = tg["is_training"].to_numpy(bool)
    run_id = (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-mlpfull-split"
              + f"-w{args.width}g{args.gamma:g}-{tset['variant']}-" + uuid.uuid4().hex[:6])
    out, ckpt = args.out_root / run_id / "artifacts", args.out_root / run_id / "checkpoints"
    out.mkdir(parents=True); ckpt.mkdir()

    V = len(cols)
    SSE = np.full((K, 1, 1, V), np.nan)
    SST = np.full((K, V), np.nan)
    n_val = np.zeros((K, V), dtype=int)
    Yp = ds.Y[rows][:, cols]
    log_rows, fold_info = [], []
    t_start = time.time()
    for f in run_folds:
        fit, stop = rows[fs["mlp_fit"][f]], rows[fs["mlp_stop"][f]]
        val = np.flatnonzero(folds == f)               # positions within rows
        print(f"\nFold {f}: fitting on {len(fit):,} tracts, early stopping on {len(stop):,}, "
              f"scoring {len(val):,} ({int(fs['gap'][f].sum()):,} in the fold buffer, never "
              "used)", flush=True)
        model, tf_, hist = M.train_fold(ds.X, ds.Y, u, fit, stop, **settings)
        n_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))
        model.save_weights(str(ckpt / f"fold{f}.weights.h5"))
        np.savez(ckpt / f"fold{f}_transforms.npz",
                 **{k: v for k, v in tf_.items() if isinstance(v, np.ndarray)})
        P = M.predict(model, ds.X, rows[val], tf_)[:, cols]
        sse, sst, n = M.score_predictions(P, Yp[val])
        SSE[f, 0, 0], SST[f], n_val[f] = sse, sst, n
        log_rows += [{"fold": f, **h} for h in hist]
        fold_info.append({"fold": f, "epochs": len(hist), "best_epoch": tf_["best_epoch"],
                          "best_inner_loss": tf_["best_inner_loss"], "n_fit": tf_["n_fit"],
                          "n_stop": tf_["n_stop"], "n_val": int(len(val)),
                          "n_gap": int(fs["gap"][f].sum()),
                          "stop_pumas": sorted(set(puma[fs["mlp_stop"][f]].tolist())),
                          "seconds": round(sum(h["seconds"] for h in hist), 1)})
        print(f"  fold {f}: {len(hist)} epochs (best {tf_['best_epoch']}), "
              f"{fold_info[-1]['seconds']:.0f}s; predictions scored", flush=True)

    sel = R.select(SSE, SST)        # one "alpha": both selections give the same numbers
    partial = len(run_folds) < K
    r2 = sel["r2_heldout_fold"][0]
    summ = {"model": "full_info",
            "r2": R.weighted_mean(r2, w_rep),
            "se_jackknife": R.jackknife_se(sel["heldout_sse"][:, 0][run_folds],
                                           sel["heldout_sst"][:, 0][run_folds], w_rep),
            "r2_headline_mean": C.headline_mean(r2, tset),
            "n_targets_scored": int(np.isfinite(r2[is_tr]).sum())}
    np.savez(out / "scores.npz", SSE=SSE, SST=SST, n_val=n_val, widths=np.array([0]),
             alphas=np.array([np.nan]), target_ids=tset["ids"], eval_only=tset["eval_only"],
             headline=tset["headline"], weights=w_rep, loss_weights=u[cols], folds=folds,
             run_folds=np.array(run_folds), full_info=np.array(True))
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summ)); wr.writeheader(); wr.writerow(summ)
    with open(out / "training_log.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(log_rows[0])); wr.writeheader(); wr.writerows(log_rows)
    with open(out / "per_target.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable_id", "table", "family", "weight", "loss_weight", "eval_only",
                     "headline", "r2"])
        for v, row in tg.iterrows():
            wr.writerow([row["variable_id"], row["table"], row["family"], f"{w_rep[v]:.6g}",
                         f"{u[cols][v]:.6g}", not row["is_training"], bool(row["is_headline"]),
                         f"{r2[v]:.6g}"])
    info = {"run_id": run_id, "command": sys.argv, "model": "full_info",
            "settings": {k: v for k, v in settings.items() if k not in ("scale_fn", "dim", "ladder")},
            "folds_run": run_folds, "partial": partial,
            "train_targets": tset["variant"], "train_targets_requested": args.train_targets,
            "report_weights": args.weights, "n_targets_in_loss": int((u > 0).sum()),
            "n_targets_scored": int(len(cols)), "targets": tset["label"],
            "target_analysis": tset["provenance"], "fold_buffer": True, "folds": fold_info,
            "n_params": n_params,
            "git_commit": git_commit(),
            "versions": {"tensorflow": tf.__version__, "keras": keras.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    fam = tg["family"].to_numpy()
    lines = [f"Full-information MLP (mlp.FullInfoMLP, D3): {run_id}",
             f"Split: {args.split_file}; folds run: {run_folds}"
             + ("  [PARTIAL]" if partial else "") + "; PUMA-grouped folds with fold buffers (D14)",
             f"Input: {args.input_label}; hidden {hidden}; no "
             f"bottleneck; lr {args.lr:g}, weight decay {args.weight_decay:g}, batch "
             f"{args.batch_size}, dropout {args.dropout:g}, seed {args.seed}",
             f"Training targets: {tset['variant']} ({int((u > 0).sum())} targets with "
             "loss weight > 0)",
             f"Scored: {tset['label']}; report weights {args.weights}",
             "", "Validation R^2 of the model's own predictions (weighted mean pooled R^2 over "
                 "the scored training targets"
             + ("" if partial else ", +- jackknife SE over folds") + "):",
             f"  {summ['r2']:.4f}" + ("" if partial else f" +- {summ['se_jackknife']:.4f}")
             + f"  ({summ['n_targets_scored']} targets)"
             + (f"; headline {summ['r2_headline_mean']:.4f}"
                if np.isfinite(summ["r2_headline_mean"]) else ""),
             "", "By family (scored training targets):"]
    for fm in sorted(set(fam[is_tr])):
        msk = (fam == fm) & is_tr
        lines.append(f"  {fm}: {R.weighted_mean(r2[msk], w_rep[msk]):.4f} ({int(msk.sum())} targets)")
    lines += ["", "Training (fit / early-stopping sets from the split file):"]
    for fi in fold_info:
        lines.append(f"  fold {fi['fold']}: {fi['epochs']} epochs, best {fi['best_epoch']}, "
                     f"{fi['seconds']:.0f}s; fit {fi['n_fit']:,}, early stopping "
                     f"{fi['n_stop']:,}, validation {fi['n_val']:,}, fold buffer {fi['n_gap']:,}")
    lines += ["", "Compare with ridge on full MIND and the Matryoshka probes: ceiling_check.py",
              f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
