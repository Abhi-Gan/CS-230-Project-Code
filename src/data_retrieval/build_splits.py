#!/usr/bin/env python3
"""
build_splits.py -- builds the train/validation/test split files (data inventory C4).

Two nested splits (see issue #4 and issue #34 for the full reasoning -- the team moved
away from locked test states after a preliminary ridge baseline showed poor geographic
generalization; socioeconomic data is tied to state policy in a way a purely geographic
embedding has no reason to capture, so the project now evaluates representation quality
via held-out PUMAs instead of extrapolation to unseen states):

  1. Held-out PUMAs + buffer (U4): the held-out evaluation set. About
     `--puma-holdout-frac` of PUMAs (out of ALL filtered tracts) are held out, and any
     training tract among the `--buffer-k` nearest neighbors (out of ALL tracts, not
     just training tracts) of a held-out tract is also dropped, so no training tract
     sits next to an evaluation tract.
  2. PUMA-grouped cross-validation folds (U3): over whatever training tracts are
     left, `--n-folds` folds, each built from whole PUMAs (never split a PUMA across
     folds), balanced by Census region and tract count.

--buffer-k: U4 picks k from a residual correlogram of the chunked-penalty ridge
baseline on MIND (issue #28, src/modeling/buffer_correlogram.py). The default, 9, is
that analysis's result over all filtered tracts (docs/buffer-k-correlogram-results.txt);
rerun it and pass the new k if the tracts, targets or MIND cache change.

Usage:
    # quick check first
    python build_splits.py --dry-run

    # against the small subset (build_small_subset.py) for fast iteration
    python build_splits.py --filtered-parquet data/processed-small/ACS/acs_tracts_filtered.parquet \
        --all-parquet data/processed-small/ACS/acs_tracts_all.parquet \
        --out-dir data/processed-small/splits

    # full run
    python build_splits.py

Output (in --out-dir, default data/processed/splits/; DRY RUN goes to
data/processed/splits_dryrun/):
    splits.parquet       one row per filtered tract: GEOID, state_fips, region,
                          puma_id, split (train/held_out_puma/buffer),
                          cv_fold (0-indexed, 0..--n-folds-1 for split == train, -1
                          otherwise)
    split_report.txt      counts per split category, per fold, and training data
                          lost to the PUMA holdout + buffer
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # src/data_retrieval -> src -> repo root

TUNED_BUFFER_K = 9  # U4's correlogram (docs/buffer-k-correlogram-results.txt)


def build_kdtree(all_points: pd.DataFrame) -> tuple[cKDTree, np.ndarray]:
    """Unit-sphere KD-tree over every tract's representative point (same approach as
    tract_geo.py's TractGeo._kdtree), built from an explicit path rather than
    TractGeo's hardcoded <data_dir>/processed/ACS/... convention, so this also works
    against a subset tree like data/processed-small/."""
    pts = all_points.dropna(subset=["lat", "lon"])
    la, lo = np.radians(pts["lat"].to_numpy()), np.radians(pts["lon"].to_numpy())
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return cKDTree(xyz), pts.index.to_numpy()


def pick_held_out_pumas(candidates: pd.DataFrame, frac: float,
                         rng: np.random.Generator) -> set[str]:
    pumas = candidates["puma_id"].unique()
    n_hold = max(1, round(len(pumas) * frac))
    return set(rng.choice(pumas, size=n_hold, replace=False).tolist())


def buffer_geoids(tree: cKDTree, ids: np.ndarray, all_points: pd.DataFrame,
                   held_out_geoids: pd.Index, k: int) -> set[str]:
    """GEOIDs among the k nearest neighbors (out of ALL tracts) of any held-out
    tract, batched against the shared KD-tree built over the all-tracts file."""
    pts = all_points.loc[all_points.index.intersection(held_out_geoids)].dropna(subset=["lat", "lon"])
    if pts.empty:
        return set()
    la, lo = np.radians(pts["lat"].to_numpy()), np.radians(pts["lon"].to_numpy())
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    _, idx = tree.query(xyz, k=k + 1)  # +1 since a held-out tract is its own nearest neighbor
    neighbor_geoids = set(ids[idx.ravel()])
    return neighbor_geoids - set(held_out_geoids)


def assign_cv_folds(train: pd.DataFrame, n_folds: int, rng: np.random.Generator) -> dict:
    """Greedy, region-balanced fold assignment (U3): sort PUMAs by tract count
    descending, add each to the fold that most needs its region and, among ties, has
    the fewest tracts so far. The RNG only breaks ties.
    Returns {puma_id: fold_index (0-based)}."""
    by_group = train.groupby("puma_id").agg(n_tracts=("GEOID", "size"), region=("region", "first"))
    by_group = by_group.sort_values("n_tracts", ascending=False)

    fold_tracts = [0] * n_folds
    fold_regions: list[set[str]] = [set() for _ in range(n_folds)]
    assignment: dict = {}

    for group, row in by_group.iterrows():
        region = row["region"]
        needs_region = [f for f in range(n_folds) if region not in fold_regions[f]]
        candidates = needs_region if needs_region else list(range(n_folds))
        min_tracts = min(fold_tracts[f] for f in candidates)
        tied = [f for f in candidates if fold_tracts[f] == min_tracts]
        fold = tied[rng.integers(len(tied))]
        assignment[group] = fold
        fold_tracts[fold] += row["n_tracts"]
        fold_regions[fold].add(region)

    return assignment


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--filtered-parquet", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet")
    p.add_argument("--all-parquet", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_all.parquet",
                   help="the all-tracts file, for the buffer's nearest-neighbor search "
                        "(excluded tracts still count as neighbors, per C4)")
    p.add_argument("--puma-holdout-frac", type=float, default=0.10)
    p.add_argument("--buffer-k", type=int, default=None,
                   help=f"buffer size (U4); default {TUNED_BUFFER_K}, from "
                        "src/modeling/buffer_correlogram.py")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: data/processed/splits (or .../splits_dryrun with --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="write to a DO-NOT-USE dryrun output dir")
    args = p.parse_args()
    buffer_k_tuned = args.buffer_k is None
    if buffer_k_tuned:
        args.buffer_k = TUNED_BUFFER_K
    if args.buffer_k < 1:
        p.error("--buffer-k must be at least 1")

    out_dir = args.out_dir
    if out_dir is None:
        name = "splits_dryrun" if args.dry_run else "splits"
        out_dir = REPO_ROOT / "data" / "processed" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    filtered = pd.read_parquet(args.filtered_parquet,
                                columns=["GEOID", "state_fips", "region", "puma_id"])
    filtered["split"] = "train"
    n_total = len(filtered)

    held_out_pumas = pick_held_out_pumas(filtered, args.puma_holdout_frac, rng)
    is_held_out_puma = filtered["puma_id"].isin(held_out_pumas)
    held_out_geoids = filtered.loc[is_held_out_puma, "GEOID"]
    filtered.loc[held_out_geoids.index, "split"] = "held_out_puma"

    all_points = pd.read_parquet(args.all_parquet, columns=["GEOID", "lat", "lon"]).set_index("GEOID")
    tree, ids = build_kdtree(all_points)
    buffer_ids = buffer_geoids(tree, ids, all_points, pd.Index(held_out_geoids), args.buffer_k)
    train_mask = filtered["split"] == "train"
    is_buffer = train_mask & filtered["GEOID"].isin(buffer_ids)
    filtered.loc[is_buffer, "split"] = "buffer"

    train = filtered[filtered["split"] == "train"]
    fold_of_puma = assign_cv_folds(train, args.n_folds, rng)
    filtered["cv_fold"] = -1
    filtered.loc[train.index, "cv_fold"] = train["puma_id"].map(fold_of_puma)
    filtered["cv_fold"] = filtered["cv_fold"].astype(int)

    splits_path = out_dir / "splits.parquet"
    filtered.to_parquet(splits_path, index=False)

    counts = filtered["split"].value_counts()
    fold_counts = filtered.loc[filtered["split"] == "train"].groupby("cv_fold").agg(
        n_tracts=("GEOID", "size"), n_states=("state_fips", "nunique"),
        n_pumas=("puma_id", "nunique"))
    fold_counts.index = fold_counts.index + 1  # stored 0-indexed; shown 1-indexed
    fold_counts.index.name = "fold (1-indexed; stored as 0-indexed)"
    lines = [
        f"Split build{' (DRY RUN -- do not use)' if args.dry_run else ''}",
        f"seed={args.seed}  puma_holdout_frac={args.puma_holdout_frac}  "
        f"buffer_k={args.buffer_k} ({'tuned, U4 correlogram' if buffer_k_tuned else 'given'})  n_folds={args.n_folds}",
        "",
        "tracts per split:",
        counts.to_string(),
        "",
        f"training data lost to PUMA holdout + buffer: "
        f"{counts.get('held_out_puma', 0) + counts.get('buffer', 0)} of "
        f"{n_total} filtered tracts "
        f"({100 * (counts.get('held_out_puma', 0) + counts.get('buffer', 0)) / n_total:.1f}%)",
        "",
        "CV folds (training tracts only):",
        fold_counts.to_string(),
    ]
    report = "\n".join(lines) + "\n"
    (out_dir / "split_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
