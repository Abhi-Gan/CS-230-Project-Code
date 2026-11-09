#!/usr/bin/env python3
"""
build_small_subset.py -- subsets the full data/processed/ tree down to a small,
fast dataset, mirroring the same file layout under data/processed-small/.

This does NOT re-run the pipeline (no Census API calls, no re-embedding) -- it just
filters rows out of the already-built full files, so it's fast (seconds, not the
~30-90 min of a full acs_national.py run or the ~2 min MIND cache build). The point
is a small, consistent dataset every script can point at for end-to-end smoke
testing (build a tiny set of splits, embed a tiny MIND cache, train a toy model)
without waiting on full-scale runs each time.

Three subsetting modes:
  - Default (neither flag given): a random 5% of all tracts, across ALL states.
    Every state/region stays represented (just sparser), which matters for
    build_splits.py's state-grouped CV folds and test-state selection -- picking
    whole states instead would leave too few training states for --n-folds (5 by
    default), silently producing empty folds.
  - `--states` alone: every tract in those states, no sampling. Use this if you
    specifically want to test with only those states present (e.g. to exercise
    acs_slice.py-style per-state logic). build_splits.py may need a smaller
    --n-folds in this mode if you pick fewer states than folds.
  - `--states` + `--frac`: a random `--frac` of tracts, but only within those
    states -- e.g. a tiny slice of just CA and TX.

Every other script already takes its input paths as CLI flags, so "choosing" small
vs. full is just pointing those flags at data/processed-small/ instead of
data/processed/ -- e.g.:

    python build_mind_cache.py --points-csv data/processed-small/ACS/tract_points.csv \\
        --out-dir data/processed-small/mind_embeddings
    python build_splits.py --filtered-parquet data/processed-small/ACS/acs_tracts_filtered.parquet \\
        --all-parquet data/processed-small/ACS/acs_tracts_all.parquet \\
        --out-dir data/processed-small/splits
    python select_variables.py --only-states <small states> ...

Usage:
    # 5% of all tracts, across all states (default), fixed seed
    python build_small_subset.py

    # explicit whole states instead
    python build_small_subset.py --states 06,25,56

Output (in --out-dir, default data/processed-small/):
    ACS/acs_tracts_all.parquet, acs_tracts_filtered.parquet, tract_points.csv
        -- same columns as the full files, rows filtered to the chosen tracts/states
    ACS/variables.csv -- copied unchanged (not tract-level, nothing to subset)
    mind_embeddings/mind_cache.npz -- same two arrays (geoid, embedding), filtered
        to the small GEOID set; skipped with a warning if the full cache isn't
        built locally yet
    SUBSET_INFO.txt -- mode, how many tracts/states, and the seed used
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # src/data_retrieval -> src -> repo root


def parse_states(arg: str) -> list[str]:
    path = Path(arg)
    text = path.read_text() if path.exists() else arg
    return sorted({s.strip().zfill(2) for s in text.replace("\n", ",").split(",") if s.strip()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed-small")
    p.add_argument("--states", type=str, default=None,
                   help="comma-separated state FIPS codes, or a path to a file of them. "
                        "Alone, keeps every tract in those states; combined with --frac, "
                        "samples that fraction of tracts within those states instead")
    p.add_argument("--frac", type=float, default=None,
                   help="fraction of tracts to keep -- of all tracts if --states is "
                        "omitted, or within --states if given (default 0.05 if neither "
                        "--states nor --frac is passed)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    all_df = pd.read_parquet(args.full_dir / "ACS" / "acs_tracts_all.parquet")
    rng = np.random.default_rng(args.seed)

    candidates = all_df
    if args.states:
        states_filter = parse_states(args.states)
        candidates = all_df[all_df["state_fips"].isin(states_filter)]

    frac = args.frac if args.frac is not None else (None if args.states else 0.05)
    if frac is not None:
        mode = f"random tracts (frac={frac})" + (" within --states" if args.states else "")
        n = round(frac * len(candidates))
        small_all = candidates.iloc[rng.choice(len(candidates), size=n, replace=False)]
    else:
        mode = "states (all tracts)"
        small_all = candidates
    states = sorted(small_all["state_fips"].unique().tolist())

    out_acs = args.out_dir / "ACS"
    out_acs.mkdir(parents=True, exist_ok=True)

    small_all.to_parquet(out_acs / "acs_tracts_all.parquet", index=False)
    geoids = set(small_all["GEOID"])

    filtered_df = pd.read_parquet(args.full_dir / "ACS" / "acs_tracts_filtered.parquet")
    small_filtered = filtered_df[filtered_df["GEOID"].isin(geoids)]
    small_filtered.to_parquet(out_acs / "acs_tracts_filtered.parquet", index=False)

    points_df = pd.read_csv(args.full_dir / "ACS" / "tract_points.csv", dtype={"GEOID": str})
    points_df[points_df["GEOID"].isin(geoids)].to_csv(out_acs / "tract_points.csv", index=False)

    shutil.copy(args.full_dir / "ACS" / "variables.csv", out_acs / "variables.csv")

    mind_src = args.full_dir / "mind_embeddings" / "mind_cache.npz"
    mind_note = "skipped -- full MIND cache not found locally"
    if mind_src.exists():
        cache = np.load(mind_src)
        keep = np.isin(cache["geoid"], list(geoids))
        out_mind = args.out_dir / "mind_embeddings"
        out_mind.mkdir(parents=True, exist_ok=True)
        np.savez(out_mind / "mind_cache.npz",
                  geoid=cache["geoid"][keep], embedding=cache["embedding"][keep])
        mind_note = f"{int(keep.sum())} tracts"

    report = (
        f"Small subset built from {args.full_dir}\n"
        f"mode: {mode}\n"
        f"states represented ({len(states)}): {', '.join(states)}\n"
        f"seed: {args.seed}\n"
        f"tracts: {len(small_all)} (all), {len(small_filtered)} (filtered)\n"
        f"mind cache: {mind_note}\n"
    )
    (args.out_dir / "SUBSET_INFO.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
