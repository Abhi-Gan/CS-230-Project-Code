#!/usr/bin/env python3
"""
run_coordinate_baseline.py -- the coordinate-only baseline (D8, issue #48): inverse-
distance weighting (IDW) on each tract's (lat, lon) alone, no MIND. Measures what MIND
adds beyond raw location, scored the same way as run_ridge_baseline.py so the two
tables compare directly.

Usage:
    python run_coordinate_baseline.py --split-file ../../data/processed/splits/splits.parquet

    # fast iteration
    python run_coordinate_baseline.py --split-file ../../data/processed-small/splits/splits.parquet \\
        --tracts ../../data/processed-small/ACS/acs_tracts_filtered.parquet \\
        --cache ../../data/processed-small/mind_embeddings/mind_cache.npz --allow-incomplete-build

For each fold f, with the split file's roles (D14): each held-out tract is predicted by
the inverse-distance-weighted (great-circle, power 1, D8) average of its k nearest
*fit* tracts -- the same fit set run_mlp.py/run_ridge_baseline.py use (not fold f's own
tracts, and never the fold buffer: "gap" tracts are excluded exactly as for ridge).
Missing targets among the neighbors are dropped and the remaining weights renormalized,
never imputed, the same convention as ridge_cp.py. k is tuned per target, two ways
(ridge_cp.select): on all folds (optimistic) and per fold on the other folds (honest,
reported) -- reusing ridge_cp.py's scoring/selection code with k standing in for ridge's
alpha, since both are "the one hyperparameter picked per target on held-out folds."

Which targets are scored: the evaluation set (run_common.py), same as every other
baseline. Only training-pool tracts (role "train") are used.

Also reports a training-side number: each fit tract predicted leave-one-out from its k
nearest *other* fit tracts (never itself), scored against its own true value -- not
something a parametric model like ridge needs (it has no "fit the model" step to
leave out), but the natural analog here, and it's what lets you tell whether a gap
between this number and validation reflects a real geographic-transfer problem or just
IDW's general ceiling.

Output, in data/runs/<run id>/artifacts/ (run id: UTC time, "idw", a random suffix):
    report.txt       the summary, human-readable, for both validation and training
    summary.csv      one row per (role, k): weighted mean pooled R^2, targets scored;
                     role is "val" or "train" (leave-one-out within the fit pool)
    per_target.csv   one row per target: pooled R^2 and selected k, for both roles
    scores.npz       SSE/SST/n_val (validation) and SSE_train/SST_train/n_train
                     (leave-one-out), k_values, target ids, eval_only and headline
                     flags, weights and folds
    run_info.json    provenance: command, inputs and their hashes, git commit, versions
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
from run_ridge_baseline import git_commit, parse_list  # noqa: E402

EARTH_KM = 6371.0


def to_xyz(lat, lon):
    """Unit-sphere xyz for great-circle nearest-neighbor search (tract_geo.py's approach)."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def idw_predict(Y_fit, nbr_idx, km, power, k, chunk=500):
    """Inverse-distance-weighted prediction at neighbor count k, for every (row, target)
    in nbr_idx/km (n_val, k_max), processed in row chunks to bound memory. Missing
    targets among the k nearest neighbors are dropped and the remaining weights
    renormalized (never imputed); NaN where none of the k neighbors has it observed.
    Returns P (n_val, V)."""
    n_val, V = nbr_idx.shape[0], Y_fit.shape[1]
    P = np.full((n_val, V), np.nan)
    w_k = 1.0 / np.maximum(km[:, :k], 1e-6) ** power
    for a in range(0, n_val, chunk):
        b = slice(a, min(a + chunk, n_val))
        yv = Y_fit[nbr_idx[b, :k]]                     # (chunk, k, V)
        obs = np.isfinite(yv)
        ww = w_k[b, :, None] * obs                     # (chunk, k, V)
        denom = ww.sum(axis=1)                          # (chunk, V)
        num = np.nansum(ww * np.where(obs, yv, 0.0), axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            P[b] = np.where(denom > 0, num / denom, np.nan)
    return P


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True,
                   help="C4 split file (build_splits.py; see data.py for format)")
    p.add_argument("--k-values", default="10,20,50,100,200",
                   help="comma-separated neighbor counts to try; the honest (held-out-fold) "
                        "best is picked per target, as ridge_cp.select does for alpha")
    p.add_argument("--power", type=float, default=1.0, help="inverse-distance power (D8: 1)")
    p.add_argument("--weights", choices=["uniform", "table"], default="uniform",
                   help="how targets are averaged in the report (D12: uniform)")
    p.add_argument("--exclude-family", action="append", default=[],
                   help="leave out a target family (the held-out family of a rotation)")
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=D.DEFAULT_CACHE)
    p.add_argument("--allow-incomplete-build", action="store_true",
                   help="accept a SUBSET or missing BUILD_INFO.txt (fast-iteration runs)")
    p.add_argument("--out-root", type=Path, default=D.REPO_ROOT / "data" / "runs")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan; write nothing")
    C.add_target_args(p)
    args = p.parse_args()

    k_values = sorted(set(parse_list(args.k_values, int)))
    if any(k < 1 for k in k_values):
        sys.exit("--k-values must be positive")
    k_max = max(k_values)

    t_start = time.time()
    ds = D.load_dataset(args.split_file, tracts_path=args.tracts, variables_path=args.variables,
                        cache_path=args.cache, exclude_families=args.exclude_family,
                        weights=args.weights, allow_incomplete_build=args.allow_incomplete_build)
    rows = ds.rows("train")
    if not (ds.tracts["role"].to_numpy()[rows] == "train").all():
        sys.exit("internal error: non-train tracts in the training pool; nothing was run")
    tset = C.target_setup(ds, args)
    cols = tset["cols"]
    Y = ds.Y[rows][:, cols]
    tg = ds.targets.iloc[cols].reset_index(drop=True)
    folds = ds.tracts["cv_fold"].to_numpy()[rows]
    fs = C.fold_setup(ds, rows)
    gap = fs["gap"]
    latlon = ds.tracts[["lat", "lon"]].to_numpy()[rows]
    K = int(folds.max()) + 1

    print(f"Split: {args.split_file}")
    print(f"Tracts by role: {ds.info['n_tracts_by_role']}; {K} PUMA-grouped folds with fold buffers")
    print(f"Targets: {tset['label']}")
    print(f"{len(cols)} targets scored ({args.weights} weights); k values: {k_values}; "
          f"inverse-distance power {args.power:g}")

    if args.dry_run:
        print(f"Would run {K} folds x {len(k_values)} k values on {len(rows):,} training-pool "
              f"tracts. Dry run: nothing written.")
        return

    from scipy.spatial import cKDTree

    SSE = np.full((K, 1, len(k_values), len(cols)), np.nan)
    SST = np.full((K, len(cols)), np.nan)
    n_val = np.zeros((K, len(cols)), dtype=int)
    SSE_tr = np.full((K, 1, len(k_values), len(cols)), np.nan)
    SST_tr = np.full((K, len(cols)), np.nan)
    n_tr = np.zeros((K, len(cols)), dtype=int)
    t0 = time.time()
    for f in range(K):
        fit_pos = np.flatnonzero((folds != f) & ~gap[f])
        val_pos = np.flatnonzero(folds == f)
        tree = cKDTree(to_xyz(latlon[fit_pos, 0], latlon[fit_pos, 1]))
        chord, nbr = tree.query(to_xyz(latlon[val_pos, 0], latlon[val_pos, 1]), k=k_max)
        km = 2 * EARTH_KM * np.arcsin(np.minimum(chord / 2, 1.0))
        # leave-one-out within the fit pool: query the same tree with the fit points
        # themselves (k_max+1, then drop the self-match at distance 0) -- how well IDW
        # explains the training population's own structure, the "train error" analog
        chord_tr, nbr_tr = tree.query(to_xyz(latlon[fit_pos, 0], latlon[fit_pos, 1]), k=k_max + 1)
        chord_tr, nbr_tr = chord_tr[:, 1:], nbr_tr[:, 1:]
        km_tr = 2 * EARTH_KM * np.arcsin(np.minimum(chord_tr / 2, 1.0))
        Y_fit, Y_val = Y[fit_pos], Y[val_pos]
        obs_val, obs_tr = np.isfinite(Y_val), np.isfinite(Y_fit)
        n_val[f], n_tr[f] = obs_val.sum(axis=0), obs_tr.sum(axis=0)
        ybar = np.where(obs_val, Y_val, 0.0).sum(axis=0) / np.maximum(n_val[f], 1)
        ybar_tr = np.where(obs_tr, Y_fit, 0.0).sum(axis=0) / np.maximum(n_tr[f], 1)
        SST[f] = np.where(n_val[f] >= 2,
                          np.where(obs_val, (Y_val - ybar) ** 2, 0.0).sum(axis=0), np.nan)
        SST_tr[f] = np.where(n_tr[f] >= 2,
                             np.where(obs_tr, (Y_fit - ybar_tr) ** 2, 0.0).sum(axis=0), np.nan)
        for ki, k in enumerate(k_values):
            P = idw_predict(Y_fit, nbr, km, args.power, k)
            sse = np.where(obs_val, (P - np.where(obs_val, Y_val, 0.0)) ** 2, 0.0).sum(axis=0)
            SSE[f, 0, ki] = np.where(n_val[f] >= 2, sse, np.nan)
            P_tr = idw_predict(Y_fit, nbr_tr, km_tr, args.power, k)
            sse_tr = np.where(obs_tr, (P_tr - np.where(obs_tr, Y_fit, 0.0)) ** 2, 0.0).sum(axis=0)
            SSE_tr[f, 0, ki] = np.where(n_tr[f] >= 2, sse_tr, np.nan)
        print(f"  fold {f + 1}/{K}: {len(val_pos):,} val, {len(fit_pos):,} fit "
              f"(fold buffer drops {int(gap[f].sum()):,}); {time.time() - t0:.0f}s elapsed",
              flush=True)

    sel = R.select(SSE, SST)
    sel_tr = R.select(SSE_tr, SST_tr)
    w = tset["weights"]
    is_tr = tg["is_training"].to_numpy(bool)

    summary = []
    for role, SSEr, SSTr, selr in (("val", SSE, SST, sel), ("train", SSE_tr, SST_tr, sel_tr)):
        for ki, k in enumerate(k_values):
            r2 = R.pooled_r2(np.nansum(np.where(np.isfinite(SSEr[:, 0, ki]), SSEr[:, 0, ki], 0.0), axis=0),
                             np.nansum(np.where(np.isfinite(SSTr), SSTr, 0.0), axis=0))
            summary.append({"role": role, "k": k, "r2_all_fold_selection": R.weighted_mean(r2, w),
                            "n_targets_scored": int(np.isfinite(r2[is_tr]).sum())})
        summary.append({"role": role, "k": "selected (held-out-fold, per target)",
                        "r2_all_fold_selection": R.weighted_mean(selr["r2_heldout_fold"][0], w),
                        "n_targets_scored": int(np.isfinite(selr["r2_heldout_fold"][0][is_tr]).sum())})
    se = R.jackknife_se(sel["heldout_sse"][:, 0], sel["heldout_sst"][:, 0], w)
    se_tr = R.jackknife_se(sel_tr["heldout_sse"][:, 0], sel_tr["heldout_sst"][:, 0], w)
    r2_headline = C.headline_mean(sel["r2_heldout_fold"][0], tset)
    r2_main = R.weighted_mean(sel["r2_heldout_fold"][0], w)
    r2_tr_main = R.weighted_mean(sel_tr["r2_heldout_fold"][0], w)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-idw-" + uuid.uuid4().hex[:6]
    out = args.out_root / run_id / "artifacts"
    out.mkdir(parents=True)
    np.savez(out / "scores.npz", SSE=SSE, SST=SST, n_val=n_val, SSE_train=SSE_tr,
             SST_train=SST_tr, n_train=n_tr, k_values=np.array(k_values),
             power=args.power, target_ids=tset["ids"], eval_only=tset["eval_only"],
             headline=tset["headline"], weights=w, folds=folds)
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader(); wr.writerows(summary)
    with open(out / "per_target.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable_id", "table", "family", "weight", "eval_only", "headline",
                    "r2_val_selected_k", "selected_k_val",
                    "r2_train_loo_selected_k", "selected_k_train"])
        for v, row in tg.iterrows():
            kidx = sel["best_alpha_index"][0, v]
            kidx_tr = sel_tr["best_alpha_index"][0, v]
            wr.writerow([row["variable_id"], row["table"], row["family"], f"{w[v]:.6g}",
                        not row["is_training"], bool(row["is_headline"]),
                        f"{sel['r2_heldout_fold'][0, v]:.6g}",
                        k_values[kidx] if kidx >= 0 else "",
                        f"{sel_tr['r2_heldout_fold'][0, v]:.6g}",
                        k_values[kidx_tr] if kidx_tr >= 0 else ""])

    import pandas as pd
    import scipy
    info = {"run_id": run_id, "command": sys.argv, "n_folds": K, "fold_buffer": True,
            "k_values": k_values, "power": args.power, "targets": tset["label"],
            "target_analysis": tset["provenance"], "git_commit": git_commit(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "python": sys.version.split()[0]},
            "seconds": round(time.time() - t_start, 1), "data": ds.info}
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")

    val_summary = [s for s in summary if s["role"] == "val"]
    tr_summary = [s for s in summary if s["role"] == "train"]
    lines = [f"Coordinate-only baseline: inverse-distance weighting on (lat, lon) (D8, #48): {run_id}",
             f"Split file: {args.split_file}; {K} PUMA-grouped folds with fold buffers (D14), "
             f"over {len(rows):,} training-pool tracts",
             f"Targets: {tset['label']}; {args.weights} weights over the training targets",
             f"Inverse-distance power {args.power:g}; k values tried: {k_values}",
             "", "Validation (held-out fold), k chosen per target on the other folds "
                 "(ridge_cp.select, the same way ridge picks alpha):",
             f"  {r2_main:.4f} +- {se:.4f}  ({val_summary[-1]['n_targets_scored']} targets)"
             + (f"; headline mean {r2_headline:.4f}" if np.isfinite(r2_headline) else ""),
             "  each single fixed k (all-fold selection, optimistic):"]
    for s in val_summary[:-1]:
        lines.append(f"    k {s['k']:>4}: {s['r2_all_fold_selection']:.4f} "
                     f"({s['n_targets_scored']} targets)")
    lines += ["", "Training (leave-one-out within the fit pool -- each fit tract predicted from "
                  "its k nearest *other* fit tracts, never itself):",
             f"  {r2_tr_main:.4f} +- {se_tr:.4f}  ({tr_summary[-1]['n_targets_scored']} targets)"]
    for s in tr_summary[:-1]:
        lines.append(f"    k {s['k']:>4}: {s['r2_all_fold_selection']:.4f} "
                     f"({s['n_targets_scored']} targets)")
    fam = tg["family"].to_numpy()
    lines += ["", "By family, at the held-out-fold-selected k (validation):"]
    for fm in sorted(set(fam[is_tr])):
        m = (fam == fm) & is_tr
        lines.append(f"  {fm}: {R.weighted_mean(sel['r2_heldout_fold'][0][m], w[m]):.4f} "
                     f"({int(m.sum())} targets)")
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
