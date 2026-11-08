#!/usr/bin/env python3
"""
select_variables.py -- headline-variable selection (Unaddressed decision U1).

Applies the U1 rules, in order, to the candidates in variables.csv, using only
the filtered tracts of the NON-TEST states:

  1. Missingness  <= --max-missing      (default 0.05)
  2. Reliability  >= --min-reliability  (default 0.7); 1 - mean(SE^2)/Var(y),
     on the transformed scale (log for medians and density)
  3. Non-redundancy within each family: complete-linkage clustering on
     1 - |Spearman rho|, cut so every pair in a cluster has |rho| >= --corr-cut
     (default 0.8); keep the most reliable variable per cluster
  4. Spatial spread: Moran's I (k-nearest-neighbor weights, --moran-k, default 8);
     tertiles over all survivors; each family picks round-robin across the
     tertiles (most reliable eligible survivor each time; ties by variable ID)
  5. Coverage: --per-family picks per family (default 7), at most
     --max-per-table from any one table (default 2), and never a subtotal
     together with one of its own cells

Usage:
    # final run, once the team has locked test states and families
    python select_variables.py --test-states 04,13,27,36,41

    # code test only (writes to selection_dryrun/, marked DO NOT USE)
    python select_variables.py --dry-run --only-states 06,48 --test-states 48

Outputs (in --out-dir, default data/processed/selection/; DRY RUN goes to
data/processed/selection_dryrun/):
    candidates.csv            every candidate, its statistics and the rule that dropped it
    headline_variables.csv    the selected headline variables
    selection_report.txt      parameters, counts per rule and family, picks
With --write-variables (final runs only), is_headline in variables.csv is updated
in place after saving a backup copy.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # src/data_retrieval -> src -> repo root


def parse_states(arg: str) -> list[str]:
    p = Path(arg)
    text = p.read_text() if p.exists() else arg
    return sorted({s.strip().zfill(2) for s in text.replace("\n", ",").split(",") if s.strip()})


def transformed(df, row):
    """Value and SE on the scale the model sees (log for log-transformed variables)."""
    v = df[row.variable_id].astype(float)
    se = df[row.variable_id + "_se"].astype(float) if row.variable_id + "_se" in df else None
    if row.transform == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            se = se / v if se is not None else None
            v = np.log(v.where(v > 0))
    return v, se


def reliability(v, se):
    """1 - mean(SE^2) / Var(y), over tracts where both value and SE are known."""
    if se is None:
        return np.nan
    ok = v.notna() & se.notna()
    if ok.sum() < 30:
        return np.nan
    var = v[ok].var()
    return float(1 - (se[ok] ** 2).mean() / var) if var > 0 else np.nan


def knn_index(lat, lon, k):
    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    _, idx = cKDTree(xyz).query(xyz, k=k + 1)
    return idx[:, 1:]  # drop self


def morans_i(v, nbrs):
    """Moran's I with row-standardized kNN weights; neighbors with missing values are skipped."""
    z = v - np.nanmean(v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # tracts whose neighbors are all missing
        lag = np.nanmean(z[nbrs], axis=1)
    ok = ~np.isnan(z) & ~np.isnan(lag)
    den = np.sum(z[ok] ** 2)
    return float(np.sum(z[ok] * lag[ok]) / den) if den > 0 else np.nan


def spearman_pairwise(df):
    """Spearman correlation on pairwise-complete tracts, computed with matrix products.
    Uses each column's ranks over all its non-missing tracts (pandas re-ranks per pair);
    the difference is about 0.001 at 5% missingness, and it is ~80x faster."""
    R = df.rank().to_numpy(dtype=float)
    M = ~np.isnan(R)
    X, Mf = np.where(M, R, 0.0), M.astype(float)
    N, Sx, Sxx, Sxy = Mf.T @ Mf, X.T @ Mf, (X * X).T @ Mf, X.T @ X
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (Sxy - Sx * Sx.T / N) / np.sqrt((Sxx - Sx ** 2 / N) * (Sxx.T - Sx.T ** 2 / N))
    np.fill_diagonal(rho, 1.0)
    return pd.DataFrame(rho, index=df.columns, columns=df.columns)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-states", required=True,
                    help="locked test states: comma-separated FIPS codes, or a file of them")
    ap.add_argument("--tracts", default=str(REPO_ROOT / "data/processed/ACS/acs_tracts_filtered.parquet"))
    ap.add_argument("--variables", default=str(REPO_ROOT / "data/processed/ACS/variables.csv"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-missing", type=float, default=0.05)
    ap.add_argument("--min-reliability", type=float, default=0.7)
    ap.add_argument("--corr-cut", type=float, default=0.8)
    ap.add_argument("--moran-k", type=int, default=8)
    ap.add_argument("--per-family", type=int, default=7)
    ap.add_argument("--max-per-table", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true",
                    help="code test: writes to selection_dryrun/, results must not be used")
    ap.add_argument("--only-states", default=None,
                    help="with --dry-run: restrict the data to these states for a quick test")
    ap.add_argument("--write-variables", action="store_true",
                    help="final runs only: set is_headline in variables.csv (backup kept)")
    args = ap.parse_args()

    if args.only_states and not args.dry_run:
        sys.exit("--only-states is for code tests; use it together with --dry-run.")
    if args.write_variables and args.dry_run:
        sys.exit("--write-variables cannot be used with --dry-run.")
    out = Path(args.out_dir) if args.out_dir else \
        REPO_ROOT / ("data/processed/selection_dryrun" if args.dry_run else "data/processed/selection")
    out.mkdir(parents=True, exist_ok=True)

    test_states = parse_states(args.test_states)
    variables = pd.read_csv(args.variables, dtype={"variable_id": str, "table": str})
    tracts = pd.read_parquet(args.tracts)
    tracts["state_fips"] = tracts["state_fips"].astype(str).str.zfill(2)
    if args.only_states:
        tracts = tracts[tracts["state_fips"].isin(parse_states(args.only_states))]
    data = tracts[~tracts["state_fips"].isin(test_states)].reset_index(drop=True)
    if len(data) == 0:
        sys.exit("No non-test tracts left; check --test-states / --only-states.")

    # Candidates (U1): rates (leaves and subtotals), medians, population density.
    cand = variables[variables["kind"].isin(["rate", "median"]) |
                     (variables["variable_id"] == "pop_density")].copy()
    cand = cand[cand["variable_id"].isin(data.columns)].reset_index(drop=True)
    tbd = sorted(cand.loc[cand["family"].astype(str).str.contains("TBD"), "table"].unique())
    if tbd and not args.dry_run:
        sys.exit(f"Families are still provisional for tables {tbd}. Fix the families in "
                 "acs_slice.py, rebuild with acs_national.py, then rerun this script.")

    # Rules 1 and 2 -------------------------------------------------------
    vals = {}
    for i, row in cand.iterrows():
        v, se = transformed(data, row)
        vals[row.variable_id] = v
        cand.loc[i, "missing_share"] = float(v.isna().mean())
        cand.loc[i, "reliability"] = reliability(v, se)
        coded = row.variable_id + "_coded"
        cand.loc[i, "coded_share"] = float(data[coded].mean()) if coded in data else 0.0
    cand["dropped_at"] = ""
    cand.loc[cand["missing_share"] > args.max_missing, "dropped_at"] = "1 missingness"
    rel_bad = (cand["dropped_at"] == "") & ~(cand["reliability"] >= args.min_reliability)
    cand.loc[rel_bad, "dropped_at"] = "2 reliability"

    # Rule 3: within-family clustering --------------------------------------
    cand["cluster"] = np.nan
    cut = 1 - args.corr_cut
    for fam, grp in cand[cand["dropped_at"] == ""].groupby("family"):
        ids = grp["variable_id"].tolist()
        if len(ids) == 1:
            cand.loc[grp.index, "cluster"] = 1
            continue
        rho = spearman_pairwise(pd.DataFrame({v: vals[v] for v in ids})).abs()
        dist = (1 - rho.fillna(0)).clip(0, 1).to_numpy(copy=True)
        np.fill_diagonal(dist, 0)
        labels = fcluster(linkage(squareform(dist, checks=False), method="complete"),
                          t=cut, criterion="distance")
        cand.loc[grp.index, "cluster"] = labels
        for lab in np.unique(labels):
            members = grp.index[labels == lab]
            best = cand.loc[members].sort_values(["reliability", "variable_id"],
                                                 ascending=[False, True]).index[0]
            cand.loc[[m for m in members if m != best], "dropped_at"] = "3 redundancy"

    # Rule 4: Moran's I and tertiles over all survivors ---------------------
    survivors = cand.index[cand["dropped_at"] == ""]
    nbrs = knn_index(data["lat"].to_numpy(), data["lon"].to_numpy(), args.moran_k)
    for i in survivors:
        cand.loc[i, "morans_i"] = morans_i(vals[cand.loc[i, "variable_id"]].to_numpy(), nbrs)
    q1, q2 = np.nanquantile(cand.loc[survivors, "morans_i"], [1 / 3, 2 / 3])
    cand["moran_tertile"] = pd.cut(cand["morans_i"], [-np.inf, q1, q2, np.inf],
                                   labels=["low", "medium", "high"]).astype(object)

    # Rules 4-5: picks per family -------------------------------------------
    # Round-robin over the Moran's I tertiles (low, medium, high, low, ...), taking the
    # most reliable eligible survivor each time, so every family spans the full range of
    # spatial smoothness. Eligible = its table has fewer than --max-per-table picks and it
    # is not nested with an existing pick (a subtotal and one of its own cells).
    cand["selected"] = False
    notes = []

    def nested(i, j):
        if cand.loc[i, "table"] != cand.loc[j, "table"]:
            return False
        a, b = str(cand.loc[i, "label"]), str(cand.loc[j, "label"])
        return b.startswith(a + " > ") or a.startswith(b + " > ")

    for fam, grp in cand.loc[survivors].groupby("family"):
        order = grp.sort_values(["reliability", "variable_id"], ascending=[False, True]).index
        picks, per_table = [], Counter()

        def eligible(i):
            return (i not in picks and per_table[cand.loc[i, "table"]] < args.max_per_table
                    and not any(nested(i, j) for j in picks))

        tiers = ["low", "medium", "high"]
        for tert in tiers:
            if not any(cand.loc[i, "moran_tertile"] == tert for i in order):
                notes.append(f"{fam}: no survivor in the {tert} Moran's I tertile")
        t = 0
        while len(picks) < args.per_family:
            pool = [i for i in order if eligible(i)]
            if not pool:
                break
            for _ in range(len(tiers)):  # next tertile that still has an eligible survivor
                hit = [i for i in pool if cand.loc[i, "moran_tertile"] == tiers[t % 3]]
                t += 1
                if hit:
                    break
            pick = hit[0] if hit else pool[0]  # pool[0]: survivors with no Moran's I value
            picks.append(pick)
            per_table[cand.loc[pick, "table"]] += 1
        if len(picks) < args.per_family:
            notes.append(f"{fam}: only {len(picks)} picks (fewer eligible survivors than "
                         f"--per-family {args.per_family})")
        cand.loc[picks, "selected"] = True
    cand.loc[(cand["dropped_at"] == "") & ~cand["selected"], "dropped_at"] = "5 not picked"
    cand.loc[cand["selected"], "dropped_at"] = "kept: selected"

    # Outputs ----------------------------------------------------------------
    cols = ["variable_id", "family", "table", "label", "kind", "transform", "missing_share",
            "reliability", "coded_share", "cluster", "morans_i", "moran_tertile",
            "dropped_at", "selected"]
    cand[cols].to_csv(out / "candidates.csv", index=False)
    head = cand[cand["selected"]].sort_values(["family", "morans_i"])
    head[cols[:-2]].to_csv(out / "headline_variables.csv", index=False)

    banner = ["*** DRY RUN: CODE TEST ONLY. DO NOT USE THESE RESULTS. ***", ""] if args.dry_run else []
    rep = banner + [
        f"Headline-variable selection (U1), {datetime.now():%Y-%m-%d %H:%M}",
        "=" * 72,
        f"Test states (excluded): {', '.join(test_states)}",
        f"Tracts used: {len(data)} filtered tracts in {data['state_fips'].nunique()} states"
        + (f" (restricted to {args.only_states})" if args.only_states else ""),
        f"Rules: missing <= {args.max_missing}, reliability >= {args.min_reliability}, "
        f"|rho| cut {args.corr_cut} within family, Moran's I k = {args.moran_k}, "
        f"{args.per_family} per family, <= {args.max_per_table} per table",
        f"Moran's I tertile cut points over survivors: {q1:.3f}, {q2:.3f}",
        "", "Counts by family (candidates -> after each rule)",
        f"  {'family':<22}{'cand':>6}{'miss':>6}{'rel':>6}{'red':>6}{'picked':>8}"]
    for fam, g in cand.groupby("family"):
        n = len(g)
        a1 = n - (g["dropped_at"] == "1 missingness").sum()
        a2 = a1 - (g["dropped_at"] == "2 reliability").sum()
        a3 = a2 - (g["dropped_at"] == "3 redundancy").sum()
        rep.append(f"  {fam:<22}{n:>6}{a1:>6}{a2:>6}{a3:>6}{int(g['selected'].sum()):>8}")
    rep += ["", "Notes"] + ([f"  {x}" for x in notes] or ["  none"])
    rep += ["", "Selected headline variables"]
    for _, r in head.iterrows():
        rep.append(f"  [{r.family}] {r.variable_id}: {r.label} | rel {r.reliability:.2f}, "
                   f"I {r.morans_i:.2f} ({r.moran_tertile}), missing {r.missing_share:.1%}"
                   + (f", coded {r.coded_share:.1%}" if r.coded_share > 0 else ""))
    rep += ["", "Outputs", f"  {out / 'candidates.csv'}", f"  {out / 'headline_variables.csv'}"]

    if args.write_variables:
        backup = Path(args.variables).with_suffix(".before_selection.csv")
        shutil.copyfile(args.variables, backup)
        variables["is_headline"] = variables["variable_id"].isin(head["variable_id"])
        variables.to_csv(args.variables, index=False)
        rep.append(f"  {args.variables} updated (is_headline); backup at {backup}")

    text = "\n".join(rep)
    (out / "selection_report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
