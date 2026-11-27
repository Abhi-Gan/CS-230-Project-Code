#!/usr/bin/env python3
"""
reliability_ceiling.py -- how much R^2 is there to win? ACS tract estimates are survey
estimates: each value is the tract's true value plus sampling error with a published
standard error (acs_slice.py: SE = MOE / 1.645). No model can predict the sampling error,
so even a model that knew every tract's true value exactly would score below R^2 = 1.

    python reliability_ceiling.py --split-file ../../data/processed/splits/splits.parquet \\
        --run ../../data/runs/<mlp run> [--run ../../data/runs/<ridge or full-info run> ...]

The ceiling. For each target and validation fold, with the same rows and the same SST as
the runs' scores (observed validation tracts, variance around the fold's own mean):

    noise[f, v] = sum over those tracts of SE_i^2      (the expected SSE of a model that
                                                       predicts every true value exactly)
    ceiling_v   = 1 - sum_f noise[f, v] / sum_f SST[f, v]

i.e. the pooled R^2 the run scores use, with the oracle's expected SSE in place of the
model's. It is U1's reliability (1 - mean SE^2 / Var y) on the scored validation folds.
SEs are on the model's scale: a logged target's SE is SE / value (the delta method, as
select_variables.transformed). A tract with a value but no SE (e.g. an open-ended median)
gets the fold's mean SE^2 over the tracts with one; the report gives how many. A target
whose SE covers under half its scored tracts gets no ceiling.

What it bounds. Sampling noise only: the ceiling is an upper bound for ANY model, from
any input; what MIND can't see (anything not visible from above, or not tied to place)
lowers the reachable R^2 further, and this doesn't measure that. The D6 metric's ceiling
is the same number (R^2 at every prefix width m has the same ceiling).

Summaries use the runs' report weights (D12: uniform over the scored training targets;
evaluation-only headline subtotals have their own line). For each --run: its weighted
mean R^2 (Matryoshka: at the largest probe width; ridge: its best configuration;
full-info: its predictions), the gap to the ceiling with a paired jackknife SE over folds,
the share of the ceiling reached, and the Spearman correlation between targets' R^2 and
their ceilings (high: noisy targets explain most of the spread in R^2).

The evaluation set and weights come from the first --run (every run must match it);
without --run, from --target-analysis as in run_mlp.py. Each run's SST must equal the one
recomputed here (same split file, data and targets), or the script stops.

Outputs (--out-dir, default data/runs/<UTC>-reliability-ceiling/): per_target.csv (each
target's ceiling, SE coverage and each run's R^2), report.txt, summary.json, and with
--run ceiling_vs_r2.svg (each target's R^2 against its ceiling).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ceiling_check as CC  # noqa: E402
import data as D  # noqa: E402
import ridge_cp as R  # noqa: E402

REPO_ROOT = HERE.parents[1]
MIN_SE_COVERAGE = 0.5


class CeilingError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
# the ceiling
# --------------------------------------------------------------------------------------
def target_se(tracts_path: Path, geoids: np.ndarray, targets: pd.DataFrame,
              Y: np.ndarray) -> np.ndarray:
    """SE of each target on the model's scale, aligned to `geoids`; NaN where unknown
    (or the target has no SE column)."""
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(tracts_path).schema.names)
    cols = [v + "_se" for v in targets["variable_id"] if v + "_se" in names]
    raw = pd.read_parquet(tracts_path, columns=["GEOID"] + cols)
    raw["GEOID"] = raw["GEOID"].astype(str)
    raw = raw.set_index("GEOID").reindex(pd.Index(geoids, dtype=str))
    SE = np.full(Y.shape, np.nan)
    for j, (v, tr) in enumerate(zip(targets["variable_id"], targets["transform"])):
        if v + "_se" not in raw.columns:
            continue
        se = pd.to_numeric(raw[v + "_se"], errors="coerce").to_numpy(dtype=float)
        if tr == "log":
            with np.errstate(over="ignore", invalid="ignore"):
                se = se / np.exp(Y[:, j])         # SE of log(value) ~ SE / value
        SE[:, j] = np.where(np.isfinite(Y[:, j]), se, np.nan)
    return SE


def fold_noise(Y: np.ndarray, SE: np.ndarray, folds: np.ndarray, K: int) -> dict:
    """Per fold and target: SST (around the fold's own mean, as the scores), the oracle's
    expected SSE (sum of SE^2, missing SEs at the fold's mean SE^2), and SE coverage.
    Y, SE: (n, V) over the training pool; folds: (n,) validation fold of each row."""
    V = Y.shape[1]
    SST, NOISE = np.full((K, V), np.nan), np.full((K, V), np.nan)
    n_obs, n_se = np.zeros((K, V), int), np.zeros((K, V), int)
    for f in range(K):
        y, s2 = Y[folds == f], SE[folds == f] ** 2
        obs = np.isfinite(y)
        has = obs & np.isfinite(s2)
        n_obs[f], n_se[f] = obs.sum(0), has.sum(0)
        for v in range(V):
            o = obs[:, v]
            if o.sum() < 2:
                continue
            yy = y[o, v]
            SST[f, v] = max(float(((yy - yy.mean()) ** 2).sum()), 0.0)
            if has[:, v].any():
                s = s2[has[:, v], v]
                NOISE[f, v] = s.sum() + (o.sum() - len(s)) * s.mean()
    return {"sst": SST, "noise": NOISE, "n_obs": n_obs, "n_se": n_se}


def ceilings(fn: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-target ceiling (pooled over folds) and SE coverage; NaN below MIN_SE_COVERAGE."""
    K = fn["sst"].shape[0]
    cov = fn["n_se"].sum(0) / np.maximum(fn["n_obs"].sum(0), 1)
    c = CC.pooled(fn["noise"], fn["sst"], np.ones(K, bool))
    return np.where(cov >= MIN_SE_COVERAGE, c, np.nan), cov


# --------------------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------------------
def load_run(path: Path) -> dict:
    """ceiling_check.load for any kind of run, with the one configuration reported and
    the run's raw SST (for the consistency check)."""
    p = Path(path)
    art = p / "artifacts" if (p / "artifacts" / "scores.npz").exists() else p
    if not (art / "scores.npz").exists():
        raise CeilingError(f"no scores.npz in {path}")
    files = np.load(art / "scores.npz").files
    kind = ("ridge" if "configs" in files else "full-info" if "full_info" in files
            else "matryoshka")
    try:
        run = CC.load(path, kind)
    except CC.CheckError as e:
        raise CeilingError(str(e)) from e
    run["kind"], run["raw_sst"] = kind, np.load(art / "scores.npz")["SST"]
    w = np.where(run["eval_only"], 0.0, run["weights"])
    if kind == "ridge":
        ci = int(np.nanargmax([R.weighted_mean(run["r2"][c], w) for c in range(len(run["labels"]))]))
    elif kind == "full-info":
        ci = 0
    else:
        ci = int(np.argmax(run["widths"]))
    run["ci"], run["config"] = ci, run["labels"][ci]
    run["name"] = Path(path).name + f" ({kind}, {run['config']})"
    return run


def check_sst(run: dict, sst: np.ndarray) -> None:
    a, b = run["raw_sst"], sst
    ok = np.isfinite(a) & np.isfinite(b)
    if (np.isfinite(a) != np.isfinite(b)).any() or not np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-9):
        raise CeilingError(f"{run['path']}: its SST differs from the one recomputed here; it "
                           "was scored on another split file, data build or target set")


# --------------------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------------------
def svg_scatter(ceil, runs_r2, names, w, path: Path) -> None:
    W, H, L, B, T, Rm = 560, 440, 60, 50, 20, 150
    pw, ph = W - L - Rm, H - B - T
    lo = min(0.0, float(np.nanmin([np.nanmin(r) for r in runs_r2])))
    sx = lambda x: L + x * pw                                  # noqa: E731
    sy = lambda y: T + (1 - (y - lo) / (1 - lo)) * ph          # noqa: E731
    colors = ["#2a6fdb", "#d9822b", "#3a9d5d", "#9b59b6"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'font-family="sans-serif" font-size="11">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" stroke="#999" '
           'stroke-dasharray="4 3"/>',
           f'<text x="{sx(0.62)}" y="{sy(0.70)}" fill="#777">R^2 = ceiling</text>']
    for t in np.linspace(0, 1, 6):
        out.append(f'<line x1="{sx(t)}" y1="{sy(lo)}" x2="{sx(t)}" y2="{sy(lo) + 4}" stroke="#333"/>'
                   f'<text x="{sx(t)}" y="{sy(lo) + 16}" text-anchor="middle">{t:.1f}</text>')
    for t in np.arange(np.ceil(lo * 5) / 5, 1.0001, 0.2):
        out.append(f'<line x1="{L - 4}" y1="{sy(t)}" x2="{L}" y2="{sy(t)}" stroke="#333"/>'
                   f'<text x="{L - 7}" y="{sy(t) + 4}" text-anchor="end">{t:.1f}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="none" stroke="#333"/>')
    out.append(f'<text x="{L + pw / 2}" y="{H - 12}" text-anchor="middle">reliability ceiling '
               '(per target)</text>')
    out.append(f'<text transform="translate(16,{T + ph / 2}) rotate(-90)" '
               'text-anchor="middle">validation R^2</text>')
    for k, (r2, n) in enumerate(zip(runs_r2, names)):
        c = colors[k % len(colors)]
        for x, y, ww in zip(ceil, r2, w):
            if np.isfinite(x) and np.isfinite(y) and ww > 0:
                out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.4" fill="{c}" '
                           'fill-opacity="0.55"/>')
        out.append(f'<circle cx="{L + pw + 14}" cy="{T + 10 + 18 * k}" r="4" fill="{c}"/>'
                   f'<text x="{L + pw + 22}" y="{T + 14 + 18 * k}">{n[:22]}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--run", type=Path, action="append", default=[],
                   help="a run to set against the ceiling (any kind; repeatable)")
    p.add_argument("--target-analysis", type=Path, default=None,
                   help="without --run: analyze_targets.py's output (the evaluation set)")
    p.add_argument("--all-targets", action="store_true",
                   help="without --run, DEVELOPMENT ONLY: every training target")
    p.add_argument("--tracts", type=Path, default=D.DEFAULT_TRACTS)
    p.add_argument("--variables", type=Path, default=D.DEFAULT_VARIABLES)
    p.add_argument("--cache", type=Path, default=D.DEFAULT_CACHE)
    p.add_argument("--allow-incomplete-build", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--top", type=int, default=10, help="targets listed at each end")
    args = p.parse_args(argv)

    try:
        runs = [load_run(r) for r in args.run]
        for r in runs[1:]:
            CC.check_same(runs[0], r)
    except (CeilingError, CC.CheckError) as e:
        sys.exit(f"reliability_ceiling: {e}")

    ds = D.load_dataset(args.split_file, tracts_path=args.tracts, variables_path=args.variables,
                        cache_path=args.cache, allow_incomplete_build=args.allow_incomplete_build,
                        hash_inputs=False)
    rows = ds.rows("train")
    folds = ds.tracts["cv_fold"].to_numpy()[rows].astype(int)
    K = int(folds.max()) + 1
    ids_all = ds.targets["variable_id"].to_numpy(dtype=str)
    if runs:
        ids = runs[0]["ids"]
        missing = sorted(set(ids) - set(ids_all))
        if missing:
            sys.exit(f"reliability_ceiling: the run scores targets not in {args.variables}: "
                     f"{missing[:5]}")
        if not np.array_equal(runs[0]["folds"], folds):
            sys.exit("reliability_ceiling: the run's CV folds differ from the split file's")
        pos = {v: i for i, v in enumerate(ids_all)}
        cols = np.array([pos[v] for v in ids])
        eval_only, headline = runs[0]["eval_only"], runs[0]["headline"]
        w = np.where(eval_only, 0.0, runs[0]["weights"])
        source = f"the run {runs[0]['path']}"
    else:
        import run_common as C
        import target_variants as TV
        ns = SimpleNamespace(target_analysis=args.target_analysis or TV.DEFAULT_DIR,
                             all_targets=args.all_targets, split_file=args.split_file)
        t = C.target_setup(ds, ns)
        cols, ids, eval_only, headline = t["cols"], t["ids"], t["eval_only"], t["headline"]
        w = np.where(eval_only, 0.0, t["weights"])
        source = t["label"]
    tg = ds.targets.iloc[cols].reset_index(drop=True)
    Y = ds.Y[rows][:, cols]
    SE = target_se(args.tracts, ds.tracts["GEOID"].to_numpy(dtype=str)[rows], tg, Y)
    fn = fold_noise(Y, SE, folds, K)
    try:
        for r in runs:
            check_sst(r, fn["sst"])
    except CeilingError as e:
        sys.exit(f"reliability_ceiling: {e}")
    ceil, cov = ceilings(fn)
    tr = ~eval_only
    has = np.isfinite(ceil)
    wc = np.where(has, w, 0.0)                     # targets with a ceiling
    keep = np.ones(K, bool)
    noise_m = np.where(has, fn["noise"], np.nan)
    c_mean, c_se = R.weighted_mean(ceil, wc), R.jackknife_se(noise_m, fn["sst"], wc)

    out = args.out_dir or (REPO_ROOT / "data" / "runs" /
                           (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                            + "-reliability-ceiling"))
    out.mkdir(parents=True, exist_ok=True)

    n_tr, n_tr_c = int(tr.sum()), int((tr & has).sum())
    hl_c = ceil[headline & has]
    L = ["Reliability ceiling: the R^2 of a model that knows every tract's true value",
         "(sampling noise from the ACS standard errors is all it misses)",
         f"Split: {args.split_file}; {len(rows):,} training-pool tracts, {K} validation folds",
         f"Targets: {source}",
         f"{n_tr_c} of {n_tr} scored training targets have a ceiling (SEs on at least "
         f"{MIN_SE_COVERAGE:.0%} of their scored tracts); "
         f"{(fn['n_obs'] - fn['n_se'])[:, tr & has].sum():,} tract values used the fold's "
         "mean SE^2 (no SE of their own)", ""]
    if n_tr_c < n_tr:
        L.append("  no ceiling: " + ", ".join(ids[tr & ~has]))
    L += [f"Weighted mean ceiling (report weights over those {n_tr_c}): {c_mean:.4f} +- "
          f"{c_se:.4f} (jackknife over folds)",
          f"  median target {np.nanmedian(ceil[tr]):.3f}; quartiles "
          + ", ".join(f"{q:.3f}" for q in np.nanquantile(ceil[tr], [.25, .75]))]
    if len(hl_c):
        L.append(f"  headline variables ({len(hl_c)}, equal weight): {hl_c.mean():.4f}")
    L += ["", "By family (equal weight within family):"]
    for fam, g in tg[tr].groupby("family"):
        idx = g.index.to_numpy()
        L.append(f"  {fam:<24} {np.nanmean(ceil[idx]):.3f}  ({np.isfinite(ceil[idx]).sum()} targets)")

    summary = {"split_file": str(args.split_file), "n_targets": n_tr, "n_with_ceiling": n_tr_c,
               "ceiling_mean": c_mean, "ceiling_se": c_se,
               "ceiling_headline_mean": float(hl_c.mean()) if len(hl_c) else None,
               "runs": []}
    per = pd.DataFrame({"variable_id": ids, "table": tg["table"], "family": tg["family"],
                        "transform": tg["transform"], "weight": w, "eval_only": eval_only,
                        "headline": headline, "ceiling": ceil, "se_coverage": cov})
    runs_r2, names = [], []
    if runs:
        L += ["", "Runs against the ceiling (same targets, both over the targets with a "
                  "ceiling; paired jackknife SE of the gap):"]
    for r in runs:
        sse, sst = r["sse"][:, r["ci"]], r["sst"][:, r["ci"]]
        r2 = CC.pooled(sse, sst, keep)
        m = R.weighted_mean(np.where(has, r2, np.nan), wc)
        gap, gse, _, _, _ = CC.paired((noise_m, fn["sst"]), (np.where(has[None], sse, np.nan), sst), wc)
        frac = r2 / ceil
        okf = tr & has & (ceil > 0.1) & np.isfinite(r2)
        rho = spearman(np.where(tr, r2, np.nan), np.where(tr, ceil, np.nan))
        L += [f"  {r['name']}",
              f"    R^2 {m:.4f}; ceiling - R^2 {gap:+.4f} +- {gse:.4f}; reaches "
              f"{m / c_mean:.1%} of the ceiling",
              f"    per target R^2 / ceiling (ceiling > 0.1, {int(okf.sum())} targets): median "
              f"{np.median(frac[okf]):.2f}, quartiles "
              + ", ".join(f"{q:.2f}" for q in np.quantile(frac[okf], [.25, .75])),
              f"    Spearman(R^2, ceiling) over targets: {rho:+.2f}"]
        col = "r2_" + Path(r["path"]).name
        per[col] = r2
        runs_r2.append(r2[tr])
        names.append(Path(r["path"]).name.split("-split-")[-1])
        summary["runs"].append({"path": r["path"], "kind": r["kind"], "config": r["config"],
                                "r2": m, "gap": gap, "gap_se": gse, "share": m / c_mean,
                                "median_target_share": float(np.median(frac[okf])),
                                "spearman": rho})
    if runs:
        r0 = per.columns[-len(runs)]
        lo = per[tr & has].assign(share=lambda d: d[r0] / d["ceiling"])
        L += ["", f"Lowest ceilings (noisiest scored targets), with {r0}:"]
        for _, x in lo.nsmallest(args.top, "ceiling").iterrows():
            L.append(f"  {x.variable_id:<22} {x.family:<20} ceiling {x.ceiling:.3f}  R^2 {x[r0]:.3f}")
        L += ["", f"Highest ceilings, with {r0}:"]
        for _, x in lo.nlargest(args.top, "ceiling").iterrows():
            L.append(f"  {x.variable_id:<22} {x.family:<20} ceiling {x.ceiling:.3f}  R^2 {x[r0]:.3f}")
        svg_scatter(ceil[tr], runs_r2, names, w[tr], out / "ceiling_vs_r2.svg")

    per.to_csv(out / "per_target.csv", index=False, float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = "\n".join(L)
    (out / "report.txt").write_text(text + "\n")
    print(text)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
