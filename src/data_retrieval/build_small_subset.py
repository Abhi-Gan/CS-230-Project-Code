#!/usr/bin/env python3
"""
build_small_subset.py -- subsets data/processed/ into a small, fast mirror under
data/processed-small/, for end-to-end smoke testing without full-scale runs.

Filters rows out of the already-built full files (no Census API calls, no
re-embedding), so it's fast: seconds, not the ~30-90 min full acs_national.py run
or the ~2 min MIND cache build.

Three modes:
  - Default (no flags): a random 5% of all tracts, across ALL states -- every
    state/region stays represented, which matters for build_splits.py's
    region-balanced CV folds.
  - `--states` alone: every tract in those states, no sampling.
  - `--states` + `--frac`: a random `--frac` of tracts within those states.

Any other script's input paths are CLI flags, so "choosing" small vs. full is just
pointing those flags at data/processed-small/ instead of data/processed/, e.g.:

    python build_mind_cache.py --points-csv data/processed-small/ACS/tract_points.csv \\
        --out-dir data/processed-small/mind_embeddings

Usage:
    python build_small_subset.py                    # 5% of all tracts (default)
    python build_small_subset.py --states 06,25,56   # whole states instead

Output (in --out-dir, default data/processed-small/):
    ACS/acs_tracts_all.parquet, acs_tracts_filtered.parquet, tract_points.csv,
        variables.csv (copied unchanged) -- same schema as the full files
    mind_embeddings/mind_cache.npz -- filtered to the small GEOID set; skipped
        with a warning if the full cache isn't built locally
    SUBSET_INFO.txt -- mode, tract/state counts, and seed used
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
