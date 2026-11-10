#!/usr/bin/env python3
"""
test_target_analysis.py -- offline tests for analyze_targets.py, select_variables.py's
--split-file, and src/modeling/target_variants.py, on a synthetic repo whose structure
is planted: three families, each driven by its own latent factor, one very noisy cell,
one rare cell.

Checks that: only split == "train" tracts enter any statistic (the others are poisoned
with garbage, and every output must be unchanged); reliability is U1's statistic; the
planted noisy and rare targets are the ones pruned; the clustering recovers the planted
families (ARI 1, small permutation p) and names a planted moved table; the rotation check
flags a too-small rotation; provisional families, mismatched splits and dry-run analyses
are refused; the variant weights match the analysis.

Run from anywhere (about a minute): python src/data_retrieval/test_target_analysis.py
Exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "modeling"))
import analyze_targets as A  # noqa: E402
import select_variables as S  # noqa: E402

RESULTS = []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail) != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2500:])


def softmax(L):
    e = np.exp(L - L.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def make_repo(root: Path, moved=False, n=3000, seed=0):
    """Synthetic filtered tracts, variables.csv and split. Family f's tables are driven by
    factor f. With moved=True, table TC2 (labeled housing) is driven by the economic
    factor instead."""
    rng = np.random.default_rng(seed)
    acs = root / "data" / "processed" / "ACS"; acs.mkdir(parents=True)
    spl = root / "data" / "processed" / "splits"; spl.mkdir(parents=True)
    puma = np.arange(n) // 30
    tr = pd.DataFrame({"GEOID": [f"{6 + p % 6:02d}{i:09d}" for i, p in enumerate(puma)],
                       "state_fips": [f"{6 + p % 6:02d}" for p in puma],
                       "puma_id": [f"{6 + p % 6:02d}{p:05d}" for p in puma],
                       "lat": 35 + rng.uniform(0, 5, n), "lon": -110 + rng.uniform(0, 10, n)})
    F = rng.standard_normal((n, 3))
    fams = ["demographics", "economic", "housing"]
    rows, cols = [], {}
    loadings = {4: [1.0, 0.0, -1.0, 0.5], 3: [1.0, -0.5, -1.0]}
    spec = [("TA1", 0, 4), ("TA2", 0, 3), ("TB1", 1, 4), ("TB2", 1, 3), ("TC1", 2, 4),
            ("TC2", 2, 3)]
    for table, f, k in spec:
        drive = 1 if (moved and table == "TC2") else f
        L = 1.5 * F[:, [drive]] * np.array(loadings[k]) + 0.3 * rng.standard_normal((n, k))
        P = softmax(L)
        if table == "TB1":                       # cell 4: rare -- mostly exactly zero
            P[:, 3] = np.where(rng.uniform(size=n) < 0.8, 0.0, rng.uniform(0, 0.02, n))
        for j in range(k):
            v = f"{table}_{j + 2:03d}"
            se = 0.2 * P[:, j].std() * np.ones(n)
            if table == "TA2" and j == 2:        # very noisy cell: SE twice its spread
                se = 2.0 * P[:, j].std() * np.ones(n)
            cols[v], cols[v + "_se"] = P[:, j], se
            rows.append(dict(variable_id=v, table=table, family=fams[f], kind="rate",
                             label=f"Total: > cell {j}", transform="rate", is_target=True))
    for table, f, coded_share in (("MA", 0, 0.03), ("MB", 1, 0.08)):
        v = f"{table}_001"
        val = np.exp(10 + 0.6 * F[:, f] + 0.1 * rng.standard_normal(n))
        coded = rng.uniform(size=n) < coded_share     # top-coded: value is a floor, no SE
        cols[v], cols[v + "_se"] = val, np.where(coded, np.nan, 0.05 * val)
        cols[v + "_coded"] = coded
        rows.append(dict(variable_id=v, table=table, family=fams[f], kind="median",
                         label="Median", transform="log", is_target=True))
    dens = np.exp(5 + 0.8 * F[:, 2] + 0.1 * rng.standard_normal(n))
    cols["pop_density"], cols["pop_density_se"] = dens, 0.02 * dens
    rows.append(dict(variable_id="pop_density", table="derived", family="housing",
                     kind="derived", label="Density", transform="log", is_target=True))
    tr = pd.concat([tr, pd.DataFrame(cols)], axis=1)
    var = pd.DataFrame(rows)
    var["is_headline"] = False
    sp = tr[["GEOID", "state_fips", "puma_id"]].copy()
    sp["split"] = np.where(puma < 10, "held_out_puma", np.where(puma < 15, "buffer", "train"))
    sp["cv_fold"] = np.where(sp["split"] == "train", puma % 5, -1)
    paths = {"tracts": acs / "acs_tracts_filtered.parquet", "variables": acs / "variables.csv",
             "split": spl / "splits.parquet"}
    tr.to_parquet(paths["tracts"], index=False)
    var.to_csv(paths["variables"], index=False)
    sp.to_parquet(paths["split"], index=False)
    return tr, var, sp, paths


def poison(tr, sp, path):
    """Garbage in every non-train tract's targets and SEs."""
    bad = tr.copy()
    non = (sp["split"] != "train").to_numpy()
    for c in bad.columns:
        if c.endswith("_coded"):
            bad.loc[non, c] = True                    # every non-train tract "coded"
        elif c not in ("GEOID", "state_fips", "puma_id", "lat", "lon"):
            bad.loc[non, c] = 1e6 if not c.endswith("_se") else 1e9
    bad.to_parquet(path, index=False)


def run(script, *args, cwd=HERE):
    r = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], cwd=cwd,
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def analyze(paths, out, *extra, tracts=None):
    # --embed-dim 10: the 24 synthetic targets leave 22 after pruning, so the main design is
    # "pruned", as it will be with the real 389 (a test can override it: the last flag wins)
    return run("analyze_targets.py", "--tracts", tracts or paths["tracts"],
               "--variables", paths["variables"], "--split-file", paths["split"],
               "--out-dir", out, "--permutations", "2000", "--embed-dim", "10", *extra)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="target_analysis_test_"))
    try:
        tr, var, sp, P = make_repo(tmp / "a")
        out = tmp / "out_a"
        rc, log = analyze(P, out)
        ok("T1 analyze_targets runs and writes every output", rc == 0 and all(
            (out / f).exists() for f in ("targets.csv", "table_clusters.csv", "rv_matrix.csv",
                                         "report.txt", "target_analysis_info.json")), log)
        res = pd.read_csv(out / "targets.csv", dtype={"variable_id": str}).set_index("variable_id")
        rep = (out / "report.txt").read_text()

        train = tr[(sp["split"] == "train").to_numpy()].reset_index(drop=True)
        y = np.log(train["MA_001"]); s_ = train["MA_001_se"] / train["MA_001"]  # log scale
        has = s_.notna()                                  # coded tracts have no SE
        direct = 1 - (s_[has] ** 2).mean() / y[has].var()
        raw = 1 - (train["MA_001_se"][has] ** 2).mean() / train["MA_001"][has].var()
        ok("T2 reliability is U1's statistic, on the log scale for a median, training tracts "
           "only (computed here by hand)",
           np.isclose(res.loc["MA_001", "reliability"], direct) and not np.isclose(direct, raw)
           and res["n_obs"].eq(len(train)).all(), (res.loc["MA_001", "reliability"], direct, raw))

        pruned = set(res.index[res["prune"].astype(bool)])
        ok("T3 exactly the planted noisy cell (low reliability) and rare cell are pruned",
           pruned == {"TA2_004", "TB1_005"}
           and res.loc["TA2_004", "prune_reason"] == "low reliability"
           and "rare" in res.loc["TB1_005", "prune_reason"], res[["reliability", "mean",
                                                                  "zero_share", "prune"]])
        ok("T4 reliability weights: clip(reliability, 0, 1)",
           res.loc["TA2_004", "weight_reliability"] == 0.0
           and np.isclose(res.loc["TA1_002", "weight_reliability"], res.loc["TA1_002", "reliability"]))
        ok("T5 the fold-stability check runs; the clear-cut planted flags never change",
           res["folds_where_flag_differs"].eq(0).all()
           and "flag changes when a CV fold is left out: 0" in rep, rep)

        poison(tr, sp, tmp / "poisoned.parquet")
        out_p = tmp / "out_p"
        rc, log = analyze(P, out_p, tracts=tmp / "poisoned.parquet")
        same = rc == 0 and all(
            pd.read_csv(out / f).equals(pd.read_csv(out_p / f))
            for f in ("targets.csv", "table_clusters.csv", "rv_matrix.csv"))
        ok("T6 held-out-PUMA and buffer tracts never enter: garbage in them changes nothing",
           same, log)

        tc = pd.read_csv(out / "table_clusters.csv")
        info = json.loads((out / "target_analysis_info.json").read_text())
        ok(f"T7 the clustering recovers the planted families: ARI {info['ari_option_b']:.2f} "
           f"(want 1), permutation p {info['ari_permutation_p']:.4f} (want < 0.01)",
           np.isclose(info["ari_option_b"], 1.0) and info["ari_permutation_p"] < 0.01
           and "placed outside their Option B family: none" in rep, tc)

        tr2, var2, sp2, P2 = make_repo(tmp / "b", moved=True)
        out_b = tmp / "out_b"
        rc, log = analyze(P2, out_b)
        rep_b = (out_b / "report.txt").read_text() if rc == 0 else log
        tc_b = pd.read_csv(out_b / "table_clusters.csv") if rc == 0 else None
        ok("T8 a planted moved table is named (TC2, driven by the economic factor, labeled "
           "housing), and agreement drops below 1",
           rc == 0 and "TC2 (housing -> economic)" in rep_b
           and json.loads((out_b / "target_analysis_info.json").read_text())["ari_option_b"] < 1
           and tc_b.set_index("table").loc["TC2", "nearest_family"] == "economic", rep_b)

        out_d = tmp / "out_d"
        rc, log = analyze(P, out_d, "--embed-dim", "15")
        rep_d = (out_d / "report.txt").read_text() if rc == 0 else log
        ok("T9 the rotation check flags a rotation left with fewer targets than D",
           rc == 0 and "<-- below D" in rep_d and "(none held out)" in rep_d
           and "MAIN DESIGN: pruned" in rep_d, rep_d)
        info_d = json.loads((out_d / "target_analysis_info.json").read_text()) if rc == 0 else {}
        out_fb = tmp / "out_fb"
        rc, log = analyze(P, out_fb, "--embed-dim", "23")
        fb = pd.read_csv(out_fb / "targets.csv") if rc == 0 else None
        ok("T9b main design: pruned when the kept targets reach D (22 >= 15), and the fallback "
           "to all targets below it (22 < 23): evaluation set = kept targets, or all of them",
           rc == 0 and info_d.get("main_design") == "pruned" and info_d.get("n_kept") == 22
           and json.loads((out_fb / "target_analysis_info.json").read_text())["main_design"] == "all"
           and fb["in_evaluation_set"].all() and "FALLBACK" in (out_fb / "report.txt").read_text()
           and (res["in_evaluation_set"] == ~res["prune"]).all(), log)
        ok_m = rc == 0
        if ok_m:
            nbrs = S.knn_index(train["lat"].to_numpy(), train["lon"].to_numpy(), 8)
            for vid in ("TA1_002", "MA_001", "pop_density"):
                row = var.set_index("variable_id").loc[vid]
                vv = S.transformed(train, pd.Series({"variable_id": vid, "transform": row["transform"]}))[0]
                ok_m &= np.isclose(res.loc[vid, "morans_i"], S.morans_i(vv.to_numpy(dtype=float), nbrs))
        ok("T13 Moran's I of every target is U1's statistic (8 nearest training tracts, "
           "transformed scale), for D16's analysis", ok_m and res["morans_i"].notna().all())

        bad_var = tmp / "variables_tbd.csv"
        v2 = var.copy(); v2.loc[v2["table"] == "TC1", "family"] = "housing_costs_TBD"
        v2.to_csv(bad_var, index=False)
        rc1, log1 = run("analyze_targets.py", "--tracts", P["tracts"], "--variables", bad_var,
                        "--split-file", P["split"], "--out-dir", tmp / "x1")
        rc2, log2 = run("analyze_targets.py", "--tracts", P["tracts"], "--variables", bad_var,
                        "--split-file", P["split"], "--out-dir", tmp / "x2", "--dry-run",
                        "--permutations", "200")
        ok("T10 provisional (TBD) families are refused, except in a dry run, which is marked",
           rc1 != 0 and "provisional" in log1 and rc2 == 0
           and "DRY RUN" in (tmp / "x2" / "report.txt").read_text(), log1 + log2)

        short = tmp / "short_split.parquet"
        sp.iloc[:-5].to_parquet(short, index=False)
        rc, log = run("analyze_targets.py", "--tracts", P["tracts"], "--variables",
                      P["variables"], "--split-file", short, "--out-dir", tmp / "x3")
        ok("T11 a split file that misses filtered tracts is refused (another build)",
           rc != 0 and "have no split" in log, log)

        ok("T12 adjusted Rand index against hand computations",
           np.isclose(A.ari([0, 0, 1, 1], [5, 5, 2, 2]), 1.0)
           and np.isclose(A.ari([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2]), 0.8 / 3.3))

        # select_variables --split-file
        sel_args = ["--variables", P["variables"], "--per-family", "2",
                    "--min-reliability", "0.5", "--max-per-table", "2", "--target-analysis", out]
        rc_a, log_a = run("select_variables.py", "--tracts", P["tracts"], "--split-file",
                          P["split"], "--out-dir", tmp / "sel_a", *sel_args)
        rc_b, log_b = run("select_variables.py", "--tracts", tmp / "poisoned.parquet",
                          "--split-file", P["split"], "--out-dir", tmp / "sel_b", *sel_args)
        n_train = int((sp["split"] == "train").sum())
        ok("S1 select_variables --split-file uses only train tracts (garbage elsewhere "
           "changes nothing) and says so in the report",
           rc_a == 0 and rc_b == 0
           and pd.read_csv(tmp / "sel_a" / "candidates.csv").equals(
               pd.read_csv(tmp / "sel_b" / "candidates.csv"))
           and f"Tracts used: {n_train} filtered tracts" in log_a
           and "only 'train' tracts used" in log_a, log_a[-1500:] + log_b[-800:])
        cand = pd.read_csv(tmp / "sel_a" / "candidates.csv", dtype={"variable_id": str})
        cand = cand.set_index("variable_id")
        ok("S3 headline selection computes medians and density on the log scale (regression: "
           "row.transform on an iterrows() row was pandas' method, so the log was skipped)",
           rc_a == 0 and np.isclose(cand.loc["MA_001", "reliability"], direct)
           and np.isclose(cand.loc["pop_density", "reliability"], res.loc["pop_density", "reliability"]),
           cand.loc[["MA_001", "pop_density"], "reliability"] if rc_a == 0 else log_a)
        mo = cand["missing_or_coded_share"]
        ok("S4 rule 1 counts a median's coded tracts as missing (U1 option c): 8% coded fails "
           "at 5%, 3% coded passes; both shares are reported",
           cand.loc["MB_001", "dropped_at"] == "1 missingness"
           and cand.loc["MB_001", "missing_share"] == 0 and 0.06 < mo["MB_001"] < 0.10
           and cand.loc["MA_001", "dropped_at"] != "1 missingness" and 0.01 < mo["MA_001"] < 0.05
           and np.isclose(mo["MB_001"], cand.loc["MB_001", "coded_share"])
           and "coded tracts count as missing" in log_a,
           cand[["missing_share", "coded_share", "missing_or_coded_share", "dropped_at"]])
        ok("S5 rule 0: training targets the analysis prunes are dropped before any other rule, "
           "including a rare cell that is reliable (TB1_005) and would otherwise be a candidate",
           cand.loc["TB1_005", "dropped_at"] == "0 pruned (D12)"
           and cand.loc["TA2_004", "dropped_at"] == "0 pruned (D12)"
           and res.loc["TB1_005", "reliability"] > 0.7 and "Rule 0" in log_a,
           cand.loc[["TB1_005", "TA2_004"], "dropped_at"])
        other_sp = sp.copy()
        tr_ = other_sp.index[other_sp["split"] == "train"]
        other_sp.loc[tr_[0], "cv_fold"] = (other_sp.loc[tr_[0], "cv_fold"] + 1) % 5
        other_sp.to_parquet(tmp / "other_split.parquet", index=False)
        rc_e, log_e = run("select_variables.py", "--tracts", P["tracts"], "--split-file",
                          tmp / "other_split.parquet", "--out-dir", tmp / "sel_e", *sel_args)
        rc_f, log_f = run("select_variables.py", "--tracts", P["tracts"], "--split-file", P["split"],
                          "--out-dir", tmp / "sel_f", *sel_args[:-2], "--target-analysis", tmp / "none")
        ok("S5b a final selection refuses a target analysis from another split, and a missing one",
           rc_e != 0 and "different split" in log_e and rc_f != 0 and "no target analysis" in log_f,
           log_e[-500:] + log_f[-500:])
        rc_g, log_g = run("select_variables.py", "--tracts", P["tracts"], "--split-file", P["split"],
                          "--out-dir", tmp / "sel_g", "--variables", P["variables"],
                          "--min-reliability", "0.5", "--corr-cut", "0.999",
                          "--target-analysis", out, "--per-family", "3")
        rc_h, log_h = run("select_variables.py", "--tracts", P["tracts"], "--split-file", P["split"],
                          "--out-dir", tmp / "sel_h", "--variables", P["variables"],
                          "--min-reliability", "0.5", "--target-analysis", out)
        distinct = False
        if rc_g == 0:
            hg = pd.read_csv(tmp / "sel_g" / "headline_variables.csv")
            cg = pd.read_csv(tmp / "sel_g" / "candidates.csv")
            avail = cg[cg["dropped_at"].isin(["kept: selected", "5 not picked"])].groupby("family")["table"].nunique()
            distinct = all(g["table"].nunique() == min(len(g), avail[f]) and len(g) == 3
                           for f, g in hg.groupby("family"))
        ok("S6 breadth-first: with 3 picks per family, the picks cover as many different tables "
           "as have eligible survivors (a second pick from a table only when no other can fill "
           "the slot); the default is 6 per family (18 in all)",
           distinct and rc_h == 0 and "6 per family, breadth-first" in log_h,
           (hg if rc_g == 0 else log_g[-800:]))
        g = pd.DataFrame({"variable_id": ["A1", "A2", "A3", "B1", "C1", "C2"],
                          "table": ["A", "A", "A", "B", "C", "C"],
                          "label": ["Total: > x", "Total: > y", "Total: > z", "Total: > w",
                                    "Total: > u", "Total: > u > v"],
                          "reliability": [0.99, 0.98, 0.97, 0.80, 0.95, 0.94],
                          "moran_tertile": ["low"] * 4 + ["medium"] * 2})
        pk, nt = S.pick_family(g, 4, 2)
        names = list(g.loc[pk, "variable_id"])
        ok("S6b breadth-first on a hand-built family: the second low pick goes to table B "
           "(less reliable) rather than a second A; C's subtotal and its own cell are never "
           "both picked; a family short of survivors keeps fewer picks and says so",
           names[:3] == ["A1", "C1", "B1"] and "C2" not in names and len(names) == 4
           and names[3] == "A2" and S.pick_family(g.iloc[:2], 4, 2)[1][-1].startswith("only 2"),
           (names, nt))
        rc_c, log_c = run("select_variables.py", "--tracts", P["tracts"], "--split-file", short,
                          "--out-dir", tmp / "sel_c", *sel_args)
        rc_d, log_d = run("select_variables.py", "--tracts", P["tracts"], "--out-dir",
                          tmp / "sel_d", *sel_args)
        ok("S2 select_variables refuses a split missing tracts, and needs a split source",
           rc_c != 0 and "have no split" in log_c and rc_d != 0
           and "--split-file" in log_d, log_c[-600:] + log_d[-600:])

        # target_variants
        import target_variants as TV
        ids = list(res.index)
        an = TV.load_analysis(out, split_file=P["split"])
        u_all = TV.variant_weights(ids, "all", None)
        u_main = TV.variant_weights(ids, "main", an)
        u_pr = TV.variant_weights(ids, "pruned", an)
        u_rel = TV.variant_weights(ids, "reliability", an)
        ev = TV.evaluation_mask(ids, an)
        ids_e = ids + ["SUB_HL"]; eo = np.array([False] * len(ids) + [True])
        u_e = TV.variant_weights(ids_e, "main", an, eval_only=eo)
        ok("V1 variant weights: main resolves to the analysis's main design (pruned); pruned = 0 "
           "exactly for pruned targets; all = ones; reliability = the analysis's weights; the "
           "evaluation set leaves pruned targets out; an evaluation-only target gets loss weight 0 "
           "and is scored",
           TV.resolve("main", an) == "pruned" and np.array_equal(u_main, u_pr)
           and (u_all == 1).all() and set(np.array(ids)[u_pr == 0]) == pruned
           and np.allclose(u_rel, res["weight_reliability"].to_numpy())
           and set(np.array(ids)[~ev]) == pruned
           and u_e[-1] == 0 and TV.evaluation_mask(ids_e, an, eval_only=eo)[-1])
        ok("V1b under the fallback the main design is all, and every target is scored",
           TV.resolve("main", TV.load_analysis(out_fb)) == "all"
           and TV.evaluation_mask(ids, TV.load_analysis(out_fb)).all())

        def refuses(fn, text):
            try:
                fn()
            except TV.VariantError as e:
                return text in str(e)
            return False
        ok("V2 refuses an analysis from another split, a dry-run analysis, and unknown training "
           "targets",
           refuses(lambda: TV.load_analysis(out, split_file=short), "different split")
           and refuses(lambda: TV.load_analysis(tmp / "x2"), "DRY RUN")
           and refuses(lambda: TV.variant_weights(ids + ["NEW_001"], "pruned", an), "no row"))
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
