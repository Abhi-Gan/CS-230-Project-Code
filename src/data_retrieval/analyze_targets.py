#!/usr/bin/env python3
"""
analyze_targets.py -- describes the training targets, with no models, on training tracts
only (split == "train" in build_splits.py's file; held-out PUMAs and buffers never enter).

Two parts:

A. Training-target variants (D12(b); the pruning comparison). For every target:
   reliability (exactly U1's statistic, imported from select_variables.py), missingness,
   mean, and share of exact zeros; then the fixed rules
       prune       reliability < --prune-reliability (default 0.3), or rare: a rate
                   with mean < --rare-mean (default 0.01) and more than --rare-zero-share
                   (default 0.5) of tracts exactly zero
       reliability weight   clip(reliability, 0, 1); 1 where it can't be computed
   The MLP's variants then differ only in its target weights u (src/modeling/
   target_variants.py reads this file): pruned u = 0 for pruned targets, else 1 (the
   MAIN design, D12(b)); all u = 1; reliability u = the weight above.
   Main design and evaluation set, fixed here (D12(b)): the main design is "pruned"
   unless pruning would leave fewer training targets than the embedding width
   --embed-dim (D = 128; D2: prefixes beyond the number of targets are unconstrained),
   in which case it falls back to "all". The evaluation set (column in_evaluation_set)
   is the kept targets, or all of them under the fallback; pruned targets are never
   scored, in validation or test, in any variant.
   Also reported: the rule recomputed without each CV fold (targets whose flag would
   change), training targets left per family rotation (the family split is deferred, so
   only "none held out" applies for now), each table's share of the loss under each
   variant, and, if headline_variables.csv exists, any headline variable the rule would
   prune (headline selection, which runs after this, refuses pruned targets).
   Moran's I of every target (U1's statistic: --moran-k nearest neighbors among the
   training tracts, on the transformed scale), for D16's analysis of dimensions needed
   against spatial smoothness, which uses the kept targets.

B. Family robustness check. Option B (the ACS Data Profiles) is the decision, whatever
   this shows. The 26 tables are clustered by how their targets correlate across
   training tracts: RV coefficient between tables (size-fair: ||C_AB||^2 /
   (||C_AA|| ||C_BB||), C the pairwise-complete correlations of the transformed targets),
   distance 1 - RV, average linkage, cut at as many clusters as there are families.
   Agreement with Option B: adjusted Rand index (1 = identical, ~0 = chance), against a
   permutation reference (Option B's labels shuffled across tables, group sizes kept).
   Also: which tables the clustering places outside their Option B family, each table's
   nearest table, and two sensitivity versions fixed in advance (reliable targets only,
   since sampling noise weakens a noisy table's correlations with everything; complete
   linkage). How to read it, also fixed in advance: clear agreement -> one sentence of
   support in the report; disagreement -> report which tables move, and read the
   held-out-family results as transfer across topic groups, not uncorrelated groups.

Order: after the split (build_splits.py) and BEFORE headline selection
(select_variables.py, which reads the pruning list) and every model run (which read the
main design and the evaluation set).

Usage:
    python analyze_targets.py                     # shared split and national files
    python analyze_targets.py --dry-run           # writes to target_analysis_dryrun/

Outputs (in --out-dir, default data/processed/target_analysis/; DRY RUN goes to
data/processed/target_analysis_dryrun/):
    targets.csv               one row per target: statistics, flags, variant weights
    table_clusters.csv        one row per table: family, clusters, nearest table
    rv_matrix.csv             table-by-table RV coefficients
    report.txt                both parts, human-readable
    target_analysis_info.json inputs and their SHA-256 (the split's is checked by
                              target_variants.py), settings, counts

Time and memory at full scale (389 targets and their SEs, ~83k tracts): about 15 s and 2 GB.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import select_variables as S  # noqa: E402  (U1's reliability, so both use one definition)

PROCESSED = REPO_ROOT / "data" / "processed"


def counts(s: pd.Series, sort_index=False) -> dict:
    vc = s.value_counts()
    return {(k.item() if hasattr(k, "item") else k): int(v)
            for k, v in (vc.sort_index() if sort_index else vc).items()}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# A. per-target statistics and the pruning rule
# --------------------------------------------------------------------------------------
def target_stats(data: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Reliability (U1's), missingness, mean and zero share of each target on `data`."""
    out = []
    for row in targets.itertuples(index=False):
        v, se = S.transformed(data, row)
        obs = v.notna()
        rate = row.kind == "rate"
        out.append({"n_obs": int(obs.sum()), "missing_share": float(1 - obs.mean()),
                    "reliability": S.reliability(v, se),
                    "mean": float(v[obs].mean()) if rate and obs.any() else np.nan,
                    "zero_share": float((v[obs] == 0).mean()) if rate and obs.any() else np.nan})
    return pd.DataFrame(out, index=targets.index)


def prune_flags(st: pd.DataFrame, kinds: pd.Series, a) -> pd.DataFrame:
    low = st["reliability"] < a.prune_reliability            # NaN reliability: not low
    rare = (kinds == "rate") & (st["mean"] < a.rare_mean) & (st["zero_share"] > a.rare_zero_share)
    reason = np.where(low & rare, "low reliability; rare",
                      np.where(low, "low reliability", np.where(rare, "rare", "")))
    return pd.DataFrame({"low_reliability": low, "rare": rare, "prune": low | rare,
                         "prune_reason": reason}, index=st.index)


def reliability_weight(rel: pd.Series) -> pd.Series:
    """clip(reliability, 0, 1); 1 where it can't be computed (no SEs)."""
    return rel.clip(0, 1).fillna(1.0)


# --------------------------------------------------------------------------------------
# B. table clustering
# --------------------------------------------------------------------------------------
def standardized(data: pd.DataFrame, targets: pd.DataFrame):
    """Transformed targets standardized over their observed training tracts; missing = 0,
    with the observed mask."""
    Z = np.zeros((len(data), len(targets)))
    M = np.zeros_like(Z)
    for j, row in enumerate(targets.itertuples(index=False)):
        v, _ = S.transformed(data, row)
        v = v.to_numpy(dtype=float)
        ok = np.isfinite(v)
        sd = v[ok].std() if ok.sum() > 1 else 0.0
        if sd > 0:
            Z[ok, j] = (v[ok] - v[ok].mean()) / sd
        M[ok, j] = 1.0
    return Z, M


def pairwise_corr(Z, M):
    """Correlations over each pair's commonly observed tracts (global standardization)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        C = (Z.T @ Z) / (M.T @ M)
    return np.nan_to_num(C)


def rv_matrix(C: np.ndarray, groups: list) -> np.ndarray:
    """RV coefficient between every pair of target groups (tables)."""
    norm = [np.linalg.norm(C[np.ix_(g, g)]) for g in groups]
    T = len(groups)
    R = np.eye(T)
    for i, j in itertools.combinations(range(T), 2):
        den = norm[i] * norm[j]
        R[i, j] = R[j, i] = np.sum(C[np.ix_(groups[i], groups[j])] ** 2) / den if den > 0 else 0.0
    return R


def cluster(R: np.ndarray, k: int, method: str) -> np.ndarray:
    D = np.clip(1 - R, 0, 1)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), method=method), t=k, criterion="maxclust")


def ari(a, b) -> float:
    """Adjusted Rand index of two labelings."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    n = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(n, (ai, bi), 1)
    c2 = lambda x: x * (x - 1) / 2  # noqa: E731
    s_ij, s_a, s_b, tot = c2(n).sum(), c2(n.sum(1)).sum(), c2(n.sum(0)).sum(), c2(len(a))
    exp = s_a * s_b / tot if tot > 0 else 0.0
    mx = (s_a + s_b) / 2
    return float((s_ij - exp) / (mx - exp)) if mx != exp else 1.0


def permutation_p(labels, fams, n_perm: int, seed: int = 0):
    """Share of label shuffles (group sizes kept) with ARI >= the observed one."""
    obs = ari(labels, fams)
    rng = np.random.default_rng(seed)
    fams = np.asarray(fams)
    null = np.array([ari(labels, rng.permutation(fams)) for _ in range(n_perm)])
    return obs, float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)), null


def best_mapping(labels, fams):
    """Cluster -> family, choosing the one-to-one mapping with the most tables in
    agreement (every permutation; there are only a few families)."""
    cl, fm = sorted(set(labels)), sorted(set(fams))
    best, best_n = {}, -1
    for perm in itertools.permutations(fm, min(len(cl), len(fm))):
        m = dict(zip(cl, perm))
        n = sum(m.get(c) == f for c, f in zip(labels, fams))
        if n > best_n:
            best, best_n = m, n
    return best


# --------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracts", type=Path, default=PROCESSED / "ACS" / "acs_tracts_filtered.parquet")
    p.add_argument("--variables", type=Path, default=PROCESSED / "ACS" / "variables.csv")
    p.add_argument("--split-file", type=Path, default=PROCESSED / "splits" / "splits.parquet")
    p.add_argument("--headline", type=Path,
                   default=PROCESSED / "selection" / "headline_variables.csv",
                   help="headline_variables.csv, to check none would be pruned (skipped if absent)")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--prune-reliability", type=float, default=0.3)
    p.add_argument("--rare-mean", type=float, default=0.01)
    p.add_argument("--rare-zero-share", type=float, default=0.5)
    p.add_argument("--embed-dim", type=int, default=128,
                   help="D (D2): the main design falls back to all targets if pruning leaves fewer")
    p.add_argument("--moran-k", type=int, default=8, help="Moran's I neighbors (as U1)")
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--dry-run", action="store_true",
                   help="code test: writes to target_analysis_dryrun/, results must not be used")
    a = p.parse_args()

    out = a.out_dir or PROCESSED / ("target_analysis_dryrun" if a.dry_run else "target_analysis")
    variables = pd.read_csv(a.variables, dtype={"variable_id": str, "table": str})
    is_t = variables["is_target"].astype(str).str.lower().eq("true")
    targets = variables.loc[is_t, ["variable_id", "table", "family", "kind", "label",
                                   "transform"]].reset_index(drop=True)
    tbd = sorted(targets.loc[targets["family"].astype(str).str.contains("TBD"), "table"].unique())
    if tbd and not a.dry_run:
        sys.exit(f"Families are still provisional for tables {tbd}: install the Option B "
                 "acs_slice.py, rebuild with acs_national.py, then rerun.")

    cols = ["GEOID", "state_fips", "lat", "lon"] + [c for v in targets["variable_id"]
                                                   for c in (v, v + "_se")]
    have = set(pq.ParquetFile(a.tracts).schema.names)
    missing = [c for c in cols if c not in have and not c.endswith("_se")]
    if missing:
        sys.exit(f"{a.tracts.name} lacks columns {missing[:5]}")
    tracts = pd.read_parquet(a.tracts, columns=[c for c in cols if c in have])
    tracts["GEOID"] = tracts["GEOID"].astype(str)
    role = S.read_train_split(a.split_file, tracts["GEOID"])
    split = pd.read_parquet(a.split_file) if a.split_file.suffix == ".parquet" else \
        pd.read_csv(a.split_file, dtype={"GEOID": str})
    split["GEOID"] = split["GEOID"].astype(str)
    fold = tracts["GEOID"].map(split.set_index("GEOID")["cv_fold"]).to_numpy()
    train = (role == "train").to_numpy()
    data = tracts[train].reset_index(drop=True)
    fold = fold[train].astype(int)
    print(f"{len(data):,} training tracts ({counts(role)}); {len(targets)} targets")

    # ---- A. statistics, flags, weights ------------------------------------------------
    st = target_stats(data, targets)
    fl = prune_flags(st, targets["kind"], a)
    res = pd.concat([targets, st, fl], axis=1)
    res["weight_reliability"] = reliability_weight(res["reliability"])
    changes = np.zeros(len(res), dtype=int)
    for f in sorted(set(fold)):
        flf = prune_flags(target_stats(data[fold != f], targets), targets["kind"], a)
        changes += (flf["prune"] != fl["prune"]).to_numpy().astype(int)
    res["folds_where_flag_differs"] = changes
    nbrs = S.knn_index(data["lat"].to_numpy(), data["lon"].to_numpy(), a.moran_k)
    res["morans_i"] = [S.morans_i(S.transformed(data, row)[0].to_numpy(dtype=float), nbrs)
                       for row in targets.itertuples(index=False)]
    n_kept = int((~res["prune"]).sum())
    main_design = "pruned" if n_kept >= a.embed_dim else "all"
    res["in_evaluation_set"] = ~res["prune"] if main_design == "pruned" else True

    fams = sorted(res["family"].unique())
    rot = []
    for fam in ["(none held out)"] + fams:
        tr = res if fam == "(none held out)" else res[res["family"] != fam]
        rot.append((fam, len(tr), int((~tr["prune"]).sum())))
    tab = res.groupby("table").agg(family=("family", "first"), n=("variable_id", "size"),
                                   kept=("prune", lambda x: int((~x).sum())),
                                   relw=("weight_reliability", "sum"))
    tab["share_all"] = tab["n"] / tab["n"].sum()
    tab["share_pruned"] = tab["kept"] / tab["kept"].sum()
    tab["share_reliability"] = tab["relw"] / tab["relw"].sum()
    tab = tab.sort_values("n", ascending=False)

    head_note = ["  no headline_variables.csv yet (headline selection runs after this and "
                 "refuses pruned targets as candidates)"]
    if a.headline.exists():
        hv = set(pd.read_csv(a.headline, dtype={"variable_id": str})["variable_id"])
        hit = res[res["variable_id"].isin(hv) & res["prune"]]
        n_ht = int(res["variable_id"].isin(hv).sum())
        head_note = [f"  {len(hv)} headline variables, {n_ht} of them training targets; "
                     f"pruned by the rule: {len(hit)}"]
        head_note += [f"    {r.variable_id} ({r.prune_reason}): {r.label}" for r in hit.itertuples()]

    # ---- B. clustering -----------------------------------------------------------------
    Z, M = standardized(data, targets)
    C = pairwise_corr(Z, M)
    del Z, M
    tables = list(dict.fromkeys(res["table"]))  # first-appearance order
    tfam = [res.loc[res["table"] == t, "family"].iloc[0] for t in tables]
    k = len(set(tfam))

    def run(keep_mask, method):
        tb = [t for t in tables if (keep_mask & (res["table"] == t)).any()]
        groups = [np.flatnonzero(keep_mask & (res["table"] == t).to_numpy()) for t in tb]
        R = rv_matrix(C, groups)
        lab = cluster(R, k, method)
        fm = [tfam[tables.index(t)] for t in tb]
        obs, pval, null = permutation_p(lab, fm, a.permutations)
        return tb, R, lab, fm, obs, pval, null

    allm = np.ones(len(res), bool)
    tb, R, lab, fm, obs, pval, null = run(allm, "average")
    tb_r, _, lab_r, fm_r, obs_r, p_r, _ = run(~res["prune"].to_numpy(), "average")
    _, _, lab_c, _, obs_c, p_c, _ = run(allm, "complete")
    mp = best_mapping(lab, fm)
    moved = [(t, f, mp.get(c)) for t, f, c in zip(tb, fm, lab) if mp.get(c) != f]
    R_off = R - np.eye(len(tb))
    near = R_off.argmax(axis=1)
    tc = pd.DataFrame({"table": tb, "family": fm, "n_targets": [int((res["table"] == t).sum()) for t in tb],
                       "cluster": lab, "cluster_family": [mp.get(c, "") for c in lab],
                       "cluster_complete_linkage": lab_c,
                       "cluster_reliable_only": [dict(zip(tb_r, lab_r)).get(t, np.nan) for t in tb],
                       "nearest_table": [tb[j] for j in near],
                       "nearest_family": [fm[j] for j in near],
                       "nearest_rv": [R_off[i, j] for i, j in enumerate(near)]})

    # ---- outputs -----------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "targets.csv", index=False)
    tc.to_csv(out / "table_clusters.csv", index=False)
    pd.DataFrame(R, index=tb, columns=tb).round(4).to_csv(out / "rv_matrix.csv")
    info = {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dry_run": a.dry_run, "command": sys.argv,
            "inputs": {"tracts": str(a.tracts), "variables": str(a.variables),
                       "split_file": str(a.split_file)},
            "sha256": {"tracts": sha256_file(a.tracts), "variables": sha256_file(a.variables),
                       "split_file": sha256_file(a.split_file)},
            "settings": {"prune_reliability": a.prune_reliability, "rare_mean": a.rare_mean,
                         "rare_zero_share": a.rare_zero_share, "embed_dim": a.embed_dim,
                         "permutations": a.permutations, "linkage": "average",
                         "similarity": "RV of pairwise-complete correlations"},
            "n_training_tracts": int(len(data)), "n_targets": int(len(res)),
            "n_pruned": int(res["prune"].sum()), "n_kept": n_kept,
            "main_design": main_design, "moran_k": a.moran_k,
            "ari_option_b": obs, "ari_permutation_p": pval}
    (out / "target_analysis_info.json").write_text(json.dumps(info, indent=1) + "\n")

    n_low, n_rare = int(res["low_reliability"].sum()), int(res["rare"].sum())
    nan_rel = res[res["reliability"].isna()]
    L = (["*** DRY RUN: CODE TEST ONLY. DO NOT USE THESE RESULTS. ***", ""] if a.dry_run else [])
    L += [f"Training-target analysis (no models), {datetime.now():%Y-%m-%d %H:%M}", "=" * 78,
          f"Split: {a.split_file} (sha256 {info['sha256']['split_file'][:12]}...); "
          f"{len(data):,} training tracts; held-out PUMAs and buffers not used",
          f"Targets: {len(res)}; families {counts(res['family'])}", "",
          "A. TRAINING-TARGET VARIANTS",
          f"Rule (fixed in advance): reliability < {a.prune_reliability}, or a rate with mean < "
          f"{a.rare_mean} and > {a.rare_zero_share:.0%} of tracts zero",
          f"  would prune {int(res['prune'].sum())} of {len(res)} targets "
          f"({n_low} low reliability, {n_rare} rare, {int((res['low_reliability'] & res['rare']).sum())} both)",
          f"  MAIN DESIGN: {main_design}"
          + (f" ({n_kept} kept targets >= D = {a.embed_dim}); evaluation set: the {n_kept} kept "
             "targets (pruned targets are never scored)" if main_design == "pruned" else
             f" -- FALLBACK: pruning would leave {n_kept} < D = {a.embed_dim} targets, so the "
             "main design trains on all targets and the evaluation set is all of them (D12(b))"),
          f"  reliability quartiles: "
          + ", ".join(f"{q:.2f}" for q in res["reliability"].quantile([.25, .5, .75])),
          f"  no reliability (no SEs; kept, weight 1): "
          + (", ".join(nan_rel["variable_id"]) if len(nan_rel) else "none"),
          f"  targets whose flag changes when a CV fold is left out: "
          f"{int((res['folds_where_flag_differs'] > 0).sum())}"
          + (" (" + ", ".join(res.loc[res['folds_where_flag_differs'] > 0, 'variable_id'].head(12)) + ")"
             if (res['folds_where_flag_differs'] > 0).any() else "")
          + " -- few or none means one list, computed once, is safe",
          "", f"Training targets per family rotation (D2: the embedding width D = {a.embed_dim} "
              "should not exceed them; the family split is deferred, so only the first row "
              "applies now):",
          f"  {'held out':<18}{'all targets':>12}{'after pruning':>15}"]
    for fam, n_all, n_left in rot:
        L.append(f"  {fam:<18}{n_all:>12}{n_left:>15}"
                 + ("   <-- below D" if n_left < a.embed_dim else ""))
    L += ["", "Each table's share of the loss (D12: uniform weights over targets):",
          f"  {'table':<10}{'family':<14}{'targets':>8}{'pruned':>8}"
          f"{'all':>8}{'pruned':>8}{'reliab.':>8}"]
    for t, r in tab.iterrows():
        L.append(f"  {t:<10}{r.family:<14}{r.n:>8}{r.n - r.kept:>8}{r.share_all:>8.1%}"
                 f"{r.share_pruned:>8.1%}{r.share_reliability:>8.1%}")
    L += ["  (a large shift between columns means a variant also rebalances tables, not just noise)",
          "", "Headline variables:"] + head_note
    L += ["", "B. FAMILY ROBUSTNESS CHECK (Option B stays the decision whatever this shows)",
          f"Tables clustered by RV coefficient, average linkage, into {k} clusters",
          f"  adjusted Rand index with Option B: {obs:.3f}; permutation p = {pval:.4f} "
          f"(shuffled families: median ARI {np.median(null):.3f}, 95th percentile "
          f"{np.quantile(null, 0.95):.3f})",
          f"  sensitivity, fixed in advance: reliable targets only {obs_r:.3f} (p = {p_r:.4f}); "
          f"complete linkage {obs_c:.3f} (p = {p_c:.4f})",
          f"  cluster sizes: {counts(pd.Series(lab), sort_index=True)} "
          "(one giant cluster means the tables share one dominant factor rather than topics)",
          "  clusters (mapped to the best-matching family):"]
    for c in sorted(set(lab)):
        members = [f"{t}({f[:4]})" for t, f, l in zip(tb, fm, lab) if l == c]
        L.append(f"    {c} -> {mp.get(c, '(no family)')}: {', '.join(members)}")
    L += ["  tables placed outside their Option B family: "
          + (", ".join(f"{t} ({f} -> {g or 'unmatched cluster'})" for t, f, g in moved) if moved else "none"),
          "  nearest table to each table (RV): see table_clusters.csv",
          "  how to read it (fixed in advance): clear agreement -> one sentence of support; "
          "disagreement -> report the tables that move, and read held-out-family results as "
          "transfer across topic groups",
          "", f"Outputs: {out}"]
    text = "\n".join(L)
    (out / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
