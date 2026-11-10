#!/usr/bin/env python3
"""
check_splits.py -- read-only checks of build_splits.py's output. Writes nothing.

    python check_splits.py            # the shared split
    python check_splits.py --split ../../data/processed-small/splits/splits.parquet \
        --all-parquet ../../data/processed-small/ACS/acs_tracts_all.parquet

Prints:
  1. PUMA IDs: whether each is state FIPS + PUMA code (PUMA codes repeat across states,
     so a bare 5-digit code would merge unrelated PUMAs into one group).
  2. The buffer guarantee: no held-out tract has a training tract among its k nearest.
  3. The fold buffers (D14): per fold, validation tracts with a tract ridge fits on (fit,
     stop or stop_gap) among their k nearest [want 0], and, for reference, the same
     share if the fold buffer were ignored (the leak it removes).
  4. The MLP's early-stopping sets: stop tracts with a tract the MLP fits on among
     their k nearest [want 0]; each fold's stop set is whole PUMAs of its eligible
     tracts; roles agree with cv_fold.
  5. What the fold buffers cost: the share of the other folds' tracts each fold drops.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_splits import TUNED_BUFFER_K  # noqa: E402


def built_k(split: Path):
    """The buffer k the split was built with, from build_splits.py's split_report.txt next
    to it; None if there is no report."""
    rep = split.parent / "split_report.txt"
    m = re.search(r"buffer_k=(\d+)", rep.read_text()) if rep.exists() else None
    return int(m.group(1)) if m else None


def unit_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", type=Path,
                   default=REPO_ROOT / "data/processed/splits/splits.parquet")
    p.add_argument("--all-parquet", type=Path,
                   default=REPO_ROOT / "data/processed/ACS/acs_tracts_all.parquet")
    p.add_argument("--k", type=int, default=None,
                   help="the split's --buffer-k (default: read from split_report.txt next to "
                        f"the split, else build_splits.py's TUNED_BUFFER_K = {TUNED_BUFFER_K})")
    a = p.parse_args()
    if a.k is None:
        a.k = built_k(a.split) or TUNED_BUFFER_K
        print(f"buffer k = {a.k} (" + ("from split_report.txt" if built_k(a.split) else
                                       "TUNED_BUFFER_K; no split_report.txt found") + ")")

    sp = pd.read_parquet(a.split)
    sp["GEOID"] = sp["GEOID"].astype(str)
    pid = sp["puma_id"].astype(str)
    prefixed = pid.str.len().eq(7) & pid.str[:2].eq(sp["state_fips"].astype(str).str.zfill(2))
    states_per_puma = sp.groupby("puma_id")["state_fips"].nunique()
    print(f"1. PUMA IDs: {prefixed.mean():.1%} are state FIPS + 5-digit PUMA; "
          f"{int((states_per_puma > 1).sum())} PUMA IDs span more than one state "
          f"({sp['puma_id'].nunique():,} PUMAs)  [want 100% and 0]")

    allt = pd.read_parquet(a.all_parquet, columns=["GEOID", "lat", "lon"]).dropna()
    allt["GEOID"] = allt["GEOID"].astype(str)
    s = sp.set_index("GEOID")
    role = allt["GEOID"].map(s["split"]).fillna("excluded").to_numpy()
    fold = allt["GEOID"].map(s["cv_fold"]).fillna(-1).astype(int).to_numpy()
    _, nn = cKDTree(unit_xyz(allt["lat"].to_numpy(), allt["lon"].to_numpy())).query(
        unit_xyz(allt["lat"].to_numpy(), allt["lon"].to_numpy()), k=a.k + 1)
    nn = nn[:, 1:]

    ho = np.flatnonzero(role == "held_out_puma")
    bad = int((role[nn[ho]] == "train").any(axis=1).sum())
    print(f"2. held-out tracts with a training tract among their {a.k} nearest: {bad} of "
          f"{len(ho):,}  [want 0]")

    tr = np.flatnonzero(role == "train")
    fcols = sorted((c for c in sp.columns if re.fullmatch(r"fold\d+", c)), key=lambda c: int(c[4:]))
    if not fcols:
        print("3-5. no per-fold roles in this split (built by an older build_splits.py): no "
              "fold buffers; rebuild it")
        return
    K = len(fcols)
    roles = {c: allt["GEOID"].map(s[c]).fillna("out").to_numpy() for c in fcols}
    bad3, ref3, bad4, whole, agree, cost = [], [], [], True, True, []
    for f, c in enumerate(fcols):
        r = roles[c]
        val = np.flatnonzero(r == "val")
        ridge_fit = np.isin(r, ["fit", "stop", "stop_gap"])
        bad3.append(ridge_fit[nn[val]].any(axis=1).mean() if len(val) else 0.0)
        ref3.append((ridge_fit | (r == "gap"))[nn[val]].any(axis=1).mean() if len(val) else 0.0)
        stop = np.flatnonzero(r == "stop")
        bad4.append(int((r[nn[stop]] == "fit").any(axis=1).sum()))
        agree &= bool(((r == "val") == ((role == "train") & (fold == f))).all()
                      and ((r == "out") == (role != "train")).all())
        t = sp[sp["split"] == "train"]
        elig = t[t[c].isin(["stop", "stop_gap", "fit"])]
        frac_stop = elig.groupby("puma_id")[c].apply(lambda x: (x == "stop").mean())
        whole &= bool(frac_stop.isin([0.0, 1.0]).all())
        cost.append((t[c] == "gap").sum() / max((t["cv_fold"] != f).sum(), 1))
    print(f"3. validation tracts with a ridge-fitting tract among their {a.k} nearest, per fold: "
          + ", ".join(f"{x:.0%}" for x in bad3) + "  [want 0%]; without the fold buffer it "
          "would be " + ", ".join(f"{x:.0%}" for x in ref3))
    print(f"4. early-stopping tracts with an MLP-fitting tract among their {a.k} nearest: "
          + ", ".join(str(x) for x in bad4) + "  [want 0]; stop sets are whole PUMAs: "
          + ("yes" if whole else "NO") + "; roles agree with cv_fold: " + ("yes" if agree else "NO"))
    print("5. the fold buffer drops this share of the other folds' tracts: "
          + ", ".join(f"{x:.1%}" for x in cost))
    counts = sp["split"].value_counts()
    print(f"   tracts: {counts.to_dict()}; {counts.get('buffer', 0) / max(counts.get('held_out_puma', 1), 1):.2f} "
          "buffer tracts per held-out tract")


if __name__ == "__main__":
    main()
