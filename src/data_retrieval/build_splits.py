#!/usr/bin/env python3
"""
build_splits.py -- builds the train/validation/test split files (data inventory C4).

Three nested splits, from biggest geographic gap to smallest (see issue #4 and
docs/design-decisions.md D9-D10 for the full reasoning):

  1. Locked test states: entire states held out, touched once at the end (D9's
     headline "geographic generalization" result). PLACEHOLDER for now -- the real
     list is issue #16, still open. Pass --test-states once it's locked; until then
     this script picks `--n-test-states` states uniformly at random.
  2. Held-out PUMAs + buffer (U4), inside the non-test states: an "in-distribution"
     evaluation set. About `--puma-holdout-frac` of PUMAs are held out, and any
     training tract among the `--buffer-k` nearest neighbors (out of ALL tracts,
     not just training tracts) of a held-out tract is also dropped, so no training
     tract sits next to an evaluation tract.
  3. State-grouped cross-validation folds (U3), over whatever training tracts are
     left: `--n-folds` folds, each built from whole states (never split a state
     across folds), balanced by Census region and tract count.

--buffer-k: U4 picks k from a residual correlogram of the chunked-penalty ridge
baseline on MIND (issue #28): run src/modeling/buffer_correlogram.py on the locked test
states and pass the k it reports. Without --buffer-k, k = 10, a PLACEHOLDER, and the
report says so.

Usage:
    # quick check against a handful of states first
    python build_splits.py --dry-run

    # against the small subset (build_small_subset.py) for fast iteration
    python build_splits.py --filtered-parquet data/processed-small/ACS/acs_tracts_filtered.parquet \
        --all-parquet data/processed-small/ACS/acs_tracts_all.parquet \
        --out-dir data/processed-small/splits

    # full run, once #16 is locked
    python build_splits.py --test-states 06,48,36,17,12 --n-test-states 0

Output (in --out-dir, default data/processed/splits/; DRY RUN goes to
data/processed/splits_dryrun/):
    splits.parquet       one row per filtered tract: GEOID, state_fips, region,
                          puma_id, split (train/held_out_puma/buffer/test_state),
                          cv_fold (0-indexed, 0..--n-folds-1 for split == train, -1
                          otherwise)
    test_states.txt       the state FIPS codes used, one per line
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

# States that must land in different CV folds when neither is a test state
# (U3: "California and Texas, the two largest states, go in different folds").
CA, TX = "06", "48"
PLACEHOLDER_BUFFER_K = 10  # used only without --buffer-k; see buffer_correlogram.py


def build_kdtree(all_points: pd.DataFrame) -> tuple[cKDTree, np.ndarray]:
    """Unit-sphere KD-tree over every tract's representative point (same approach as
    tract_geo.py's TractGeo._kdtree), built from an explicit path rather than
    TractGeo's hardcoded <data_dir>/processed/ACS/... convention, so this also works
    against a subset tree like data/processed-small/."""
    pts = all_points.dropna(subset=["lat", "lon"])
    la, lo = np.radians(pts["lat"].to_numpy()), np.radians(pts["lon"].to_numpy())
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return cKDTree(xyz), pts.index.to_numpy()


def pick_test_states(filtered: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    states = sorted(filtered["state_fips"].unique())
    return sorted(rng.choice(states, size=n, replace=False).tolist())


def pick_held_out_pumas(train_candidates: pd.DataFrame, frac: float,
                         rng: np.random.Generator) -> set[str]:
    pumas = train_candidates["puma_id"].unique()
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


def assign_cv_folds(train: pd.DataFrame, n_folds: int, rng: np.random.Generator) -> dict[str, int]:
    """Greedy, region-balanced state-to-fold assignment (U3): sort states by tract
    count descending, add each to the fold that most needs its region and, among
    ties, has the fewest tracts so far. The RNG only breaks ties.
    Returns {state_fips: fold_index (0-based)}."""
    by_state = train.groupby("state_fips").agg(n_tracts=("GEOID", "size"), region=("region", "first"))
    by_state = by_state.sort_values("n_tracts", ascending=False)

    fold_tracts = [0] * n_folds
    fold_regions: list[set[str]] = [set() for _ in range(n_folds)]
    assignment: dict[str, int] = {}

    for state, row in by_state.iterrows():
        region = row["region"]
        needs_region = [f for f in range(n_folds) if region not in fold_regions[f]]
        candidates = needs_region if needs_region else list(range(n_folds))
        min_tracts = min(fold_tracts[f] for f in candidates)
        tied = [f for f in candidates if fold_tracts[f] == min_tracts]
        fold = tied[rng.integers(len(tied))]
        assignment[state] = fold
        fold_tracts[fold] += row["n_tracts"]
        fold_regions[fold].add(region)

    # U3: keep CA and TX apart if both are training states and ended up together.
    if CA in assignment and TX in assignment and assignment[CA] == assignment[TX]:
        ca_fold = assignment[CA]
        other = min((f for f in range(n_folds) if f != ca_fold), key=lambda f: fold_tracts[f])
        fold_tracts[ca_fold] -= by_state.loc[TX, "n_tracts"]
        fold_tracts[other] += by_state.loc[TX, "n_tracts"]
        assignment[TX] = other

    return assignment


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--filtered-parquet", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet")
    p.add_argument("--all-parquet", type=Path,
                   default=REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_all.parquet",
                   help="the all-tracts file, for the buffer's nearest-neighbor search "
                        "(excluded tracts still count as neighbors, per C4)")
    p.add_argument("--test-states", type=str, default=None,
                   help="comma-separated state FIPS codes, or a path to a file of them; "
                        "PLACEHOLDER if omitted -- picks --n-test-states states at random")
    p.add_argument("--n-test-states", type=int, default=5)
    p.add_argument("--puma-holdout-frac", type=float, default=0.10)
    p.add_argument("--buffer-k", type=int, default=None,
                   help="buffer size from src/modeling/buffer_correlogram.py (U4); omitted: "
                        f"{PLACEHOLDER_BUFFER_K}, a PLACEHOLDER")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: data/processed/splits (or .../splits_dryrun with --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="write to a DO-NOT-USE dryrun output dir")
    args = p.parse_args()
    buffer_k_placeholder = args.buffer_k is None
    if buffer_k_placeholder:
        args.buffer_k = PLACEHOLDER_BUFFER_K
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

    test_states_placeholder = args.test_states is None
    if args.test_states:
        path = Path(args.test_states)
        text = path.read_text() if path.exists() else args.test_states
        test_states = sorted({s.strip().zfill(2) for s in text.replace("\n", ",").split(",") if s.strip()})
    else:
        test_states = pick_test_states(filtered, args.n_test_states, rng)

    filtered["split"] = np.where(filtered["state_fips"].isin(test_states), "test_state", "train")

    non_test = filtered[filtered["split"] == "train"]
    held_out_pumas = pick_held_out_pumas(non_test, args.puma_holdout_frac, rng)
    is_held_out_puma = non_test["puma_id"].isin(held_out_pumas)
    held_out_geoids = non_test.loc[is_held_out_puma, "GEOID"]
    filtered.loc[held_out_geoids.index, "split"] = "held_out_puma"

    all_points = pd.read_parquet(args.all_parquet, columns=["GEOID", "lat", "lon"]).set_index("GEOID")
    tree, ids = build_kdtree(all_points)
    buffer_ids = buffer_geoids(tree, ids, all_points, pd.Index(held_out_geoids), args.buffer_k)
    train_mask = filtered["split"] == "train"
    is_buffer = train_mask & filtered["GEOID"].isin(buffer_ids)
    filtered.loc[is_buffer, "split"] = "buffer"

    train = filtered[filtered["split"] == "train"]
    fold_of_state = assign_cv_folds(train, args.n_folds, rng)
    filtered["cv_fold"] = -1
    filtered.loc[train.index, "cv_fold"] = train["state_fips"].map(fold_of_state)
    filtered["cv_fold"] = filtered["cv_fold"].astype(int)

    splits_path = out_dir / "splits.parquet"
    filtered.to_parquet(splits_path, index=False)
    (out_dir / "test_states.txt").write_text(
        "\n".join(test_states) + ("\n# PLACEHOLDER (random) -- see issue #16\n" if test_states_placeholder else "\n")
    )

    counts = filtered["split"].value_counts()
    fold_counts = filtered.loc[filtered["split"] == "train"].groupby("cv_fold").agg(
        n_tracts=("GEOID", "size"), n_states=("state_fips", "nunique"))
    fold_counts.index = fold_counts.index + 1  # stored 0-indexed; shown 1-indexed
    fold_counts.index.name = "fold (1-indexed; stored as 0-indexed)"
    lines = [
        f"Split build{' (DRY RUN -- do not use)' if args.dry_run else ''}",
        f"seed={args.seed}  puma_holdout_frac={args.puma_holdout_frac}  "
        f"buffer_k={args.buffer_k} ({'PLACEHOLDER' if buffer_k_placeholder else 'given'})  n_folds={args.n_folds}",
        "",
        f"test states ({'PLACEHOLDER random' if test_states_placeholder else 'provided'}): "
        + ", ".join(test_states),
        "",
        "tracts per split:",
        counts.to_string(),
        "",
        f"training data lost to PUMA holdout + buffer: "
        f"{counts.get('held_out_puma', 0) + counts.get('buffer', 0)} of "
        f"{len(non_test)} non-test-state tracts "
        f"({100 * (counts.get('held_out_puma', 0) + counts.get('buffer', 0)) / len(non_test):.1f}%)",
        "",
        "CV folds (training tracts only):",
        fold_counts.to_string(),
    ]
    report = "\n".join(lines) + "\n"
    (out_dir / "split_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
