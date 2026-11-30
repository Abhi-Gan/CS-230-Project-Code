#!/usr/bin/env python3
"""
dims_to_90.py -- how many embedding dimensions each variable needs, whether that is stable
across seeds (#52, success criterion (iii)), and whether it follows spatial smoothness
(#47, D16, RQ1).

    python dims_to_90.py --split-file ../../data/processed/splits/splits.parquet \\
        --run ../../data/runs/<mlp run, seed 0> --run ../../data/runs/<same, seed 1>

Dims-to-90% of a variable: the smallest probe width m whose pooled validation R^2 reaches
90% of that variable's best R^2 over every m the run scored (run_mlp.py --probe-widths all
scores m = 1..D). Read from each run's scores.npz, the held-out-fold alpha selection, the
same R^2 every other report uses. Variables whose best R^2 is <= 0 have no 90% point and
are excluded (D16), and the count is reported.

Variables: the run's scored training targets (the kept targets of the D12 evaluation set;
evaluation-only subtotals are left out, D16). Moran's I and reliability come from the
target analysis the runs trained with (src/data_retrieval/analyze_targets.py on the same
split).

What it reports:
  1. Seed stability (#52): Kendall tau-b between every pair of runs' dims-to-90% over the
     variables both score, with a 95% interval from resampling whole ACS tables (cells of
     one table share a denominator, so they aren't independent). Fixed in #20: the ranking
     is trusted if tau >= 0.6.
  2. Dims-to-90% vs smoothness (#47, D16): Spearman(dims-to-90%, Moran's I) and the
     partial Spearman controlling for reliability, each with a table-resampling 95%
     interval. With several runs, dims-to-90% is averaged over them on the log2 scale
     (the geometric mean). Expected: negative (smooth variables need fewer dimensions).
  3. The autocorrelation control proposed in #20 for criterion (iii): regress log2
     dims-to-90% on Moran's I across variables; the residual SD across variables should
     exceed the seed-to-seed SD (the SD of one run's log2 dims-to-90% about the runs'
     mean, pooled over variables). Reported as a ratio. #20's wording is still a proposal:
     the team confirms it before the held-out-PUMA evaluation.

Refuses: runs scoring different targets, folds or report weights (ceiling_check's check),
ridge or full-info runs (no prefix probes), partial runs, held-out-family runs (D16 uses
the all-families model), runs whose settings, input cache or training-target variant
differ in anything but the seed, two runs
with the same seed, a target analysis other than the one the runs trained with, and a run
probed on the ladder only (dims-to-90% needs every m; warned, not refused, if
--allow-ladder).

Outputs (--out-dir, default data/runs/<UTC>-dims-to-90/): per_target.csv (each variable's
best R^2 and dims-to-90% per run, Moran's I, reliability, table, family), report.txt,
summary.json, dims_vs_moran.svg. Reads only the runs and the analysis; writes only there.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ceiling_check as CC  # noqa: E402
import ridge_cp as R  # noqa: E402
import target_variants as TV  # noqa: E402

REPO_ROOT = HERE.parents[1]
FRACTION = 0.9
TAU_BAR = 0.6          # #20, criterion (iii)
N_BOOT = 2000


class DimsError(RuntimeError):
    pass


# ---- the statistic ------------------------------------------------------------------

def dims_to_frac(r2: np.ndarray, widths, frac: float = FRACTION):
    """r2: (nW, V) pooled R^2 per probe width (widths ascending). Returns (dims, best):
    the smallest width reaching frac * best, NaN where best <= 0 or nothing is scored."""
    widths = np.asarray(widths)
    if np.any(np.diff(widths) <= 0):
        raise DimsError("probe widths must be strictly increasing")
    filled = np.where(np.isfinite(r2), r2, -np.inf)
    best = filled.max(axis=0)
    best = np.where(np.isfinite(best), best, np.nan)
    reach = filled >= frac * np.where(best > 0, best, np.inf)[None, :]
    first = np.argmax(reach, axis=0)
    dims = np.where((best > 0) & reach.any(axis=0), widths[first].astype(float), np.nan)
    return dims, best


def kendall(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(stats.kendalltau(a[ok], b[ok], variant="b").statistic)


def spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(stats.spearmanr(a[ok], b[ok]).statistic)


def partial_spearman(x, y, z) -> float:
    """Spearman(x, y | z): Pearson correlation of the ranks of x and y after each is
    regressed (linearly) on the ranks of z."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 4:
        return float("nan")
    rx, ry, rz = (stats.rankdata(v[ok]) for v in (x, y, z))
    Z = np.column_stack([np.ones(ok.sum()), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def table_bootstrap(fn, tables, n_boot=N_BOOT, seed=0):
    """95% percentile interval of fn(index array) under resampling whole tables with
    replacement. tables: each variable's table, aligned with fn's arrays."""
    tables = np.asarray(tables).astype(str)
    uniq = np.unique(tables)
    groups = [np.flatnonzero(tables == t) for t in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(fn(np.concatenate([groups[i] for i in pick])))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < n_boot // 2:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def autocorr_control(log_dims: np.ndarray, moran: np.ndarray):
    """#20's proposed control. log_dims: (nRuns, V) log2 dims-to-90%; moran: (V,). Over
    variables with every value finite: OLS of the runs' mean log2 dims on Moran's I; the
    residual SD across variables, and the seed-to-seed SD (each run's deviation from the
    runs' mean, pooled over variables, with nRuns - 1 degrees of freedom per variable)."""
    ok = np.isfinite(log_dims).all(axis=0) & np.isfinite(moran)
    n_runs = log_dims.shape[0]
    if ok.sum() < 4 or n_runs < 2:
        return {"n": int(ok.sum()), "residual_sd": float("nan"), "seed_sd": float("nan"),
                "ratio": float("nan"), "slope": float("nan")}
    L, m = log_dims[:, ok], moran[ok]
    mean = L.mean(axis=0)
    X = np.column_stack([np.ones(len(m)), m])
    coef = np.linalg.lstsq(X, mean, rcond=None)[0]
    resid = mean - X @ coef
    resid_sd = float(np.sqrt(np.sum(resid ** 2) / (len(m) - 2)))
    seed_sd = float(np.sqrt(np.sum((L - mean) ** 2) / (L.shape[1] * (n_runs - 1))))
    return {"n": int(ok.sum()), "residual_sd": resid_sd, "seed_sd": seed_sd,
            "ratio": resid_sd / seed_sd if seed_sd > 0 else float("inf"),
            "slope": float(coef[1])}


# ---- runs ---------------------------------------------------------------------------

def load_run(path: Path) -> dict:
    try:
        run = CC.load(path, "matryoshka")
    except CC.CheckError as e:
        raise DimsError(str(e)) from None
    if run["holdout_family"]:
        raise DimsError(f"{path} holds out family {run['holdout_family']}; D16 uses the "
                        "all-families model")
    settings = dict((run["info"].get("settings") or {}))
    run["seed"] = settings.pop("seed", None)
    run["settings_wo_seed"] = settings
    run["probe_widths"] = run["info"].get("probe_widths")
    return run


def check_runs(runs: list) -> None:
    for r in runs[1:]:
        try:
            CC.check_same(runs[0], r)
        except CC.CheckError as e:
            raise DimsError(str(e)) from None
        if not np.array_equal(r["widths"], runs[0]["widths"]):
            raise DimsError(f"{r['path']} and {runs[0]['path']} scored different probe widths")
        a, b = runs[0]["settings_wo_seed"], r["settings_wo_seed"]
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            raise DimsError(f"{r['path']} and {runs[0]['path']} differ in {diff}, not only the "
                            "seed: a seed-stability check needs the same configuration")
        ia, ib = runs[0]["info"], r["info"]
        if ia.get("train_targets") != ib.get("train_targets"):
            raise DimsError(f"{r['path']} and {runs[0]['path']} trained different target "
                            f"variants ({ia.get('train_targets')} vs {ib.get('train_targets')})")
        ca = ((ia.get("data") or {}).get("sha256") or {}).get("cache")
        cb = ((ib.get("data") or {}).get("sha256") or {}).get("cache")
        if ca and cb and ca != cb:
            raise DimsError(f"{r['path']} and {runs[0]['path']} used different input caches")
    seeds = [r["seed"] for r in runs]
    if len(runs) > 1 and len(set(seeds)) < len(seeds):
        raise DimsError(f"two runs share a seed ({seeds}); seed stability needs different seeds")


def check_analysis(runs: list, a: dict) -> None:
    for r in runs:
        prov = r["info"].get("target_analysis") or {}
        sha = prov.get("targets_csv_sha256")
        if sha and sha != a["targets_csv_sha256"]:
            raise DimsError(f"{r['path']} trained with a different target analysis "
                            f"({prov.get('dir')}) than {a['dir']}")


# ---- plot ---------------------------------------------------------------------------

def svg_scatter(x, y, fam, xlabel, ylabel, title) -> str:
    W, H, L, B, T, Rm = 640, 440, 64, 52, 36, 20
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, fam = x[ok], y[ok], np.asarray(fam)[ok]
    x0, x1 = (float(x.min()), float(x.max())) if len(x) else (0.0, 1.0)
    pad = 0.05 * (x1 - x0 or 1)
    x0, x1 = x0 - pad, x1 + pad
    y0, y1 = 0.0, 7.2                                   # log2 m: 1 .. 128
    pw, ph = W - L - Rm, H - T - B
    sx = lambda v: L + (v - x0) / (x1 - x0) * pw
    sy = lambda v: T + ph - (v - y0) / (y1 - y0) * ph
    colors = ["#2f6db3", "#c2562b", "#3b8f4a", "#8a5ab8", "#9a7b1c", "#555"]
    fams = list(dict.fromkeys(fam))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
           'font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{W / 2}" y="20" text-anchor="middle" font-size="14">{title}</text>',
           f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="#333"/>',
           f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T + ph}" stroke="#333"/>']
    for k in range(0, 8):
        out.append(f'<text x="{L - 6}" y="{sy(k) + 4}" text-anchor="end">{2 ** k}</text>')
        out.append(f'<line x1="{L}" y1="{sy(k)}" x2="{L + pw}" y2="{sy(k)}" stroke="#eee"/>')
    for t in np.linspace(x0, x1, 5):
        out.append(f'<text x="{sx(t)}" y="{T + ph + 16}" text-anchor="middle">{t:.2f}</text>')
    rng = np.random.default_rng(0)
    for xi, yi, f in zip(x, y, fam):
        c = colors[fams.index(f) % len(colors)]
        jit = rng.uniform(-0.08, 0.08)
        out.append(f'<circle cx="{sx(xi):.1f}" cy="{sy(yi + jit):.1f}" r="3" fill="{c}" '
                   'fill-opacity="0.6"/>')
    for i, f in enumerate(fams):
        out.append(f'<rect x="{L + 10}" y="{T + 6 + 16 * i}" width="10" height="10" '
                   f'fill="{colors[i % len(colors)]}"/>'
                   f'<text x="{L + 26}" y="{T + 15 + 16 * i}">{f}</text>')
    out.append(f'<text x="{L + pw / 2}" y="{H - 12}" text-anchor="middle">{xlabel}</text>')
    out.append(f'<text x="16" y="{T + ph / 2}" text-anchor="middle" '
               f'transform="rotate(-90 16 {T + ph / 2})">{ylabel}</text>')
    out.append("</svg>")
    return "\n".join(out)


# ---- main ---------------------------------------------------------------------------

def fmt_ci(v, ci):
    return f"{v:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--run", type=Path, action="append", required=True,
                   help="run_mlp.py run (repeat: one per seed, same configuration)")
    p.add_argument("--target-analysis", type=Path, default=TV.DEFAULT_DIR)
    p.add_argument("--fraction", type=float, default=FRACTION)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--allow-ladder", action="store_true",
                   help="accept runs probed on the ladder widths only (coarse dims-to-90%%)")
    p.add_argument("--out-dir", type=Path)
    args = p.parse_args(argv)
    try:
        runs = [load_run(r) for r in args.run]
        check_runs(runs)
        a = TV.load_analysis(args.target_analysis, split_file=args.split_file)
        check_analysis(runs, a)
    except (DimsError, TV.VariantError) as e:
        sys.exit(f"dims_to_90: {e}")
    ladder_only = [r["path"] for r in runs if r["probe_widths"] == "ladder"]
    if ladder_only and not args.allow_ladder:
        sys.exit(f"dims_to_90: {ladder_only[0]} was probed on the ladder widths only; "
                 "dims-to-90% needs --probe-widths all (or pass --allow-ladder)")

    ref = runs[0]
    widths = ref["widths"]
    tr = ~ref["eval_only"]
    ids = ref["ids"][tr]
    tab = a["table"]
    missing = [v for v in ids if v not in tab.index]
    if missing:
        sys.exit(f"dims_to_90: {len(missing)} scored targets have no row in {args.target_analysis} "
                 f"(e.g. {missing[0]})")
    t = tab.loc[ids]
    moran = t["morans_i"].to_numpy(float)
    rel = t["reliability"].to_numpy(float)
    tables = t["table"].astype(str).to_numpy()
    family = t["family"].astype(str).to_numpy()

    dims, best = [], []
    for r in runs:
        d, b = dims_to_frac(r["r2"][:, tr], widths, args.fraction)
        dims.append(d); best.append(b)
    dims, best = np.array(dims), np.array(best)
    logd = np.log2(dims)
    valid_all = np.isfinite(logd).all(axis=0)
    mean_logd = np.where(valid_all, logd.mean(axis=0), np.nan)
    n_runs, V = dims.shape
    tag = lambda r: f"seed {r['seed']}" if r["seed"] is not None else Path(r["path"]).name

    summary = {"runs": [r["path"] for r in runs], "seeds": [r["seed"] for r in runs],
               "fraction": args.fraction, "n_targets": int(V),
               "n_excluded_best_le_0": [int((~np.isfinite(d)).sum()) for d in dims],
               "n_valid_all_runs": int(valid_all.sum()), "widths": [int(widths[0]), int(widths[-1])],
               "n_widths": int(len(widths)), "tau_bar": TAU_BAR}
    L = [f"Dims-to-{args.fraction:.0%}: probe width each variable needs, its seed stability "
         "and its relation to spatial smoothness",
         *[f"  run ({tag(r)}): {r['path']}" for r in runs],
         f"  target analysis: {a['dir']}",
         f"{V} scored training targets; probe widths {int(widths[0])}..{int(widths[-1])} "
         f"({len(widths)} scored); validation folds, held-out-fold alpha selection",
         *[f"  {tag(r)}: {int(np.isfinite(dims[i]).sum())} with a 90% point, "
           f"{int((~np.isfinite(dims[i])).sum())} excluded (best R^2 <= 0); median dims-to-90% "
           f"{np.nanmedian(dims[i]):g}" for i, r in enumerate(runs)],
         f"  in every run: {int(valid_all.sum())}", ""]
    if ladder_only:
        L.append("  WARNING: ladder-only probes; dims-to-90% takes only the ladder's values\n")

    # 1. seed stability
    pairs = []
    if n_runs >= 2:
        L.append(f"1. Seed stability (#52): Kendall tau-b of dims-to-90% between runs, 95% "
                 f"interval from resampling tables ({args.n_boot}x); trusted if tau >= {TAU_BAR}")
        for i, j in combinations(range(n_runs), 2):
            tau = kendall(dims[i], dims[j])
            ci = table_bootstrap(lambda ix: kendall(dims[i][ix], dims[j][ix]), tables, args.n_boot)
            n = int((np.isfinite(dims[i]) & np.isfinite(dims[j])).sum())
            exact = float(np.mean(dims[i][valid_all] == dims[j][valid_all])) if valid_all.any() else float("nan")
            verdict = "meets" if tau >= TAU_BAR else "does NOT meet"
            L.append(f"   {tag(runs[i])} vs {tag(runs[j])}: tau {fmt_ci(tau, ci)} over {n} "
                     f"variables; same m for {exact:.0%}; {verdict} the bar")
            pairs.append({"a": runs[i]["seed"], "b": runs[j]["seed"], "tau": tau, "ci": ci,
                          "n": n, "share_identical": exact, "meets_bar": bool(tau >= TAU_BAR)})
    else:
        L.append("1. Seed stability (#52): needs two or more runs (one per seed); skipped")
    summary["seed_stability"] = pairs

    # 2. dims vs smoothness
    y = mean_logd
    rho = spearman(y, moran)
    rho_ci = table_bootstrap(lambda ix: spearman(y[ix], moran[ix]), tables, args.n_boot)
    prho = partial_spearman(y, moran, rel)
    prho_ci = table_bootstrap(lambda ix: partial_spearman(y[ix], moran[ix], rel[ix]), tables,
                              args.n_boot)
    n2 = int((np.isfinite(y) & np.isfinite(moran)).sum())
    L += ["", f"2. Dims-to-90% vs Moran's I (#47, D16){' (geometric mean over runs)' if n_runs > 1 else ''}, "
          f"{n2} variables; expected negative",
          f"   Spearman                         {fmt_ci(rho, rho_ci)}",
          f"   partial Spearman | reliability   {fmt_ci(prho, prho_ci)}"]
    per_run = []
    for i, r in enumerate(runs):
        rr = spearman(np.log2(dims[i]), moran)
        per_run.append(rr)
        if n_runs > 1:
            L.append(f"   {tag(r)} alone: Spearman {rr:+.3f}")
    by_fam = {}
    for f in dict.fromkeys(family):
        m = family == f
        by_fam[f] = {"n": int((m & np.isfinite(y)).sum()), "spearman": spearman(y[m], moran[m])}
        L.append(f"   within {f}: Spearman {by_fam[f]['spearman']:+.3f} ({by_fam[f]['n']} variables)")
    summary["smoothness"] = {"n": n2, "spearman": rho, "ci": rho_ci, "partial_spearman": prho,
                             "partial_ci": prho_ci, "per_run_spearman": per_run, "by_family": by_fam}

    # 3. #20's proposed control
    ac = autocorr_control(logd, moran)
    summary["autocorrelation_control"] = ac
    L += ["", "3. Autocorrelation control proposed in #20 (criterion (iii); team to confirm): "
          "residual SD of log2 dims-to-90% after regressing on Moran's I, against the "
          "seed-to-seed SD"]
    if n_runs >= 2:
        L.append(f"   {ac['n']} variables: residual SD {ac['residual_sd']:.3f}, seed-to-seed SD "
                 f"{ac['seed_sd']:.3f}, ratio {ac['ratio']:.2f} "
                 f"({'exceeds' if ac['ratio'] > 1 else 'does NOT exceed'} 1); slope "
                 f"{ac['slope']:+.2f} log2 m per unit Moran's I")
    else:
        L.append("   needs two or more runs; skipped")
    L += ["", "Reading: tau below the bar means the per-variable ordering is mostly fit noise and "
          "section 2 can't be read as a property of the embedding. Intervals resample tables, "
          "not tracts; the folds' own uncertainty is not included. Validation folds only."]

    out = args.out_dir or (REPO_ROOT / "data" / "runs" /
                           (datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-dims-to-90"))
    out.mkdir(parents=True, exist_ok=True)
    per = pd.DataFrame({"variable_id": ids, "table": tables, "family": family,
                        "morans_i": moran, "reliability": rel})
    for i, r in enumerate(runs):
        s = r["seed"] if r["seed"] is not None else i
        per[f"best_r2_seed{s}"] = best[i]
        per[f"dims90_seed{s}"] = dims[i]
    per["dims90_geomean"] = 2 ** mean_logd
    per.to_csv(out / "per_target.csv", index=False)
    (out / "report.txt").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    (out / "dims_vs_moran.svg").write_text(svg_scatter(
        moran, y, family, "Moran's I (8 nearest training tracts)", "dims-to-90% (log scale)",
        f"Dims-to-90% vs smoothness: Spearman {rho:+.2f}"))
    print("\n".join(L))
    print(f"\nwrote {out}")
    return summary


if __name__ == "__main__":
    main()
