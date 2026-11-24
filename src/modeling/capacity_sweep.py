#!/usr/bin/env python3
"""
capacity_sweep.py -- selects the MLP architecture from a capacity sweep by the 1-SE rule,
the same rule D6 uses for the input configuration.

    python capacity_sweep.py ../../data/runs/<run 1> ../../data/runs/<run 2> ...
    python capacity_sweep.py --glob '../../data/runs/*-mlp-split-*'   # every matching run

Each run is a run_mlp.py run (Matryoshka, all folds) that differs from the others only in
its hidden layers (--hidden); everything else (split and folds, targets, report weights,
input width and gamma, embedding width, ladder, learning rate, weight decay, dropout,
batch, epochs, patience, seed) must match, or the runs are refused.

For each architecture:
    metric   D6's: the area under the weighted-mean R^2 vs log2(m) curve over the ladder,
             divided by its length (run_mlp.py's "D6 metric"), with per-target alpha
             chosen on the other folds, on the PUMA-grouped validation folds with fold
             buffers. Recomputed here from scores.npz and checked against run_info.json.
    SE       jackknife over folds: leave each fold out, recompute the metric from the
             other folds' pooled R^2, SE = sqrt((K-1)/K * sum (theta_g - mean)^2).
    size     trainable parameters (run_info.json's n_params, recorded by run_mlp.py).

Selection (fixed in advance): among the architectures whose metric is within 1 SE of
the best (metric >= best - SE of the best, as in D6), take the one with the fewest
parameters; ties go to the higher metric. The report states the rule in words for the
write-up: "selected by the 1-SE rule, consistent with D6's input-width selection".

Output (--out-dir; default data/runs/<UTC time>-capacity-sweep/):
    capacity_sweep.csv   one row per architecture: hidden, n_params, metric, SE,
                         within_1se, selected, run
    capacity_sweep.svg   metric +- SE against parameters (log scale), the 1-SE band,
                         best and selected marked (plain SVG; no plotting library)
    report.txt           the table, the rule and the selection
Reads only the runs' artifacts.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ceiling_check as CC  # noqa: E402
import ridge_cp as R  # noqa: E402

REPO_ROOT = HERE.parents[1]
# settings that may differ between the runs of a capacity sweep; everything else must match
VARIES = {"hidden"}


class SweepError(RuntimeError):
    pass


def d6_metric(sse, sst, w, widths, ladder, keep):
    """D6 metric from per-fold SSE/SST (K, nW, V) over the folds in `keep`."""
    pos = {m: i for i, m in enumerate(widths)}
    ys = []
    for m in ladder:
        r2 = CC.pooled(sse[:, pos[m]], sst[:, pos[m]], keep)
        ys.append(R.weighted_mean(r2, w))
    ys = np.array(ys, float)
    if not np.isfinite(ys).all():
        return float("nan")
    xs = np.log2(np.array(ladder, float))
    if len(xs) == 1:
        return float(ys[0])
    return float(np.sum((ys[1:] + ys[:-1]) / 2 * np.diff(xs)) / (xs[-1] - xs[0]))


def score_run(run: dict):
    """(metric, jackknife SE) for one loaded run."""
    K = run["sse"].shape[0]
    w = np.where(run["eval_only"], 0.0, run["weights"])
    widths = [int(m) for m in run["widths"]]
    ladder = [m for m in widths if m & (m - 1) == 0]
    full = d6_metric(run["sse"], run["sst"], w, widths, ladder, np.ones(K, bool))
    theta = np.array([d6_metric(run["sse"], run["sst"], w, widths, ladder, np.arange(K) != g)
                      for g in range(K)])
    se = (float(np.sqrt((K - 1) / K * np.sum((theta - theta.mean()) ** 2)))
          if K > 1 and np.isfinite(theta).all() else float("nan"))
    return full, se


def select_1se(metric, se, n_params):
    """Index chosen by the 1-SE rule: fewest parameters among those within 1 SE of the
    best (SE of the best); ties go to the higher metric. Returns (chosen, best, eligible)."""
    metric, se, n_params = map(np.asarray, (metric, se, n_params))
    best = int(np.nanargmax(metric))
    eligible = metric >= metric[best] - se[best]
    cand = np.flatnonzero(eligible)
    chosen = int(min(cand, key=lambda i: (n_params[i], -metric[i])))
    return chosen, best, eligible


def svg_plot(rows, chosen, best, path: Path):
    """metric +- SE against parameters (log scale), with the 1-SE band."""
    W, H, L, Rm, T, Bm = 720, 440, 80, 30, 50, 70
    x = np.log10([r["n_params"] for r in rows])
    y = np.array([r["metric"] for r in rows]); e = np.array([r["se"] for r in rows])
    thr = y[best] - e[best]
    xlo, xhi = x.min() - 0.15, x.max() + 0.15
    ylo, yhi = min((y - e).min(), thr), max((y + e).max(), y[best])
    pad = (yhi - ylo) * 0.15 or 0.01
    ylo, yhi = ylo - pad, yhi + pad
    px = lambda v: L + (v - xlo) / (xhi - xlo) * (W - L - Rm)  # noqa: E731
    py = lambda v: T + (yhi - v) / (yhi - ylo) * (H - T - Bm)  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{W / 2}" y="24" text-anchor="middle" font-size="15">Capacity sweep: '
           'D6 metric vs model size (jackknife SE over folds)</text>',
           f'<rect x="{L}" y="{py(y[best]):.1f}" width="{W - L - Rm}" '
           f'height="{py(thr) - py(y[best]):.1f}" fill="#4c78a8" fill-opacity="0.12"/>',
           f'<line x1="{L}" x2="{W - Rm}" y1="{py(thr):.1f}" y2="{py(thr):.1f}" '
           'stroke="#4c78a8" stroke-dasharray="5 4"/>',
           # left end, just inside the band: point labels sit to the right of their points
           f'<text x="{L + 6}" y="{py(thr) - 6:.1f}" text-anchor="start" fill="#4c78a8" '
           'font-size="11">best - 1 SE</text>',
           f'<line x1="{L}" x2="{L}" y1="{T}" y2="{H - Bm}" stroke="#333"/>',
           f'<line x1="{L}" x2="{W - Rm}" y1="{H - Bm}" y2="{H - Bm}" stroke="#333"/>']
    for t in np.linspace(ylo, yhi, 5):
        out.append(f'<text x="{L - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{t:.3f}</text>')
        out.append(f'<line x1="{L - 4}" x2="{L}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="#333"/>')
    for k in range(int(np.floor(xlo)), int(np.ceil(xhi)) + 1):
        for mult in (1, 2, 5):
            v = k + np.log10(mult)
            if xlo <= v <= xhi:
                lab = f"{mult * 10 ** k / 1e6:g}M" if 10 ** k >= 1e6 else f"{mult * 10 ** k / 1e3:g}k"
                out.append(f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{H - Bm}" '
                           f'y2="{H - Bm + 4}" stroke="#333"/>')
                out.append(f'<text x="{px(v):.1f}" y="{H - Bm + 18}" text-anchor="middle">{lab}</text>')
    out.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 22}" text-anchor="middle">trainable '
               'parameters (log scale)</text>')
    out.append(f'<text x="18" y="{(T + H - Bm) / 2}" text-anchor="middle" '
               f'transform="rotate(-90 18 {(T + H - Bm) / 2})">D6 metric (mean R^2 over log2 m)</text>')
    for i, r in enumerate(rows):
        cx, cy = px(x[i]), py(y[i])
        col = "#e45756" if i == chosen else ("#333" if i == best else "#4c78a8")
        out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{py(y[i] - e[i]):.1f}" '
                   f'y2="{py(y[i] + e[i]):.1f}" stroke="{col}" stroke-width="1.5"/>')
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{6 if i in (chosen, best) else 4}" '
                   f'fill="{col}"/>')
        tag = {(True, True): " (best, selected)", (True, False): " (selected)",
               (False, True): " (best)"}.get((i == chosen, i == best), "")
        dy = -8 if i % 2 == 0 else 16          # alternate above / below so labels don't collide
        out.append(f'<text x="{cx + 8:.1f}" y="{cy + dy:.1f}" fill="{col}">{r["hidden"]}{tag}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def load_runs(paths):
    runs = []
    for p in paths:
        try:
            run = CC.load(Path(p), "matryoshka")
        except CC.CheckError as e:
            raise SweepError(str(e))
        info = run["info"]
        if "n_params" not in info:
            raise SweepError(f"{p}: run_info.json has no n_params (a run from before "
                             "run_mlp.py recorded it); rerun it")
        runs.append(run)
    if len(runs) < 2:
        raise SweepError("a sweep needs at least two runs")
    ref = runs[0]
    for r in runs[1:]:
        try:
            CC.check_same(ref, r)
        except CC.CheckError as e:
            raise SweepError(str(e))
        diff = {k for k in set(ref["info"]["settings"]) | set(r["info"]["settings"])
                if ref["info"]["settings"].get(k) != r["info"]["settings"].get(k)} - VARIES
        for k in ("train_targets", "report_weights"):
            if ref["info"].get(k) != r["info"].get(k):
                diff.add(k)
        if diff:
            raise SweepError(f"{r['path']} differs from {ref['path']} in {sorted(diff)}, not "
                             f"only in {sorted(VARIES)}; a capacity sweep varies the "
                             "architecture alone")
    hid = [tuple(r["info"]["settings"]["hidden"]) for r in runs]
    if len(set(hid)) < len(hid):
        raise SweepError("two runs have the same hidden layers; pass each architecture once")
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run_mlp.py run folders")
    p.add_argument("--glob", help="a glob of run folders, instead of listing them")
    p.add_argument("--out-dir", type=Path)
    args = p.parse_args(argv)
    paths = list(args.runs) + (sorted(Path(g) for g in glob.glob(args.glob)) if args.glob else [])
    try:
        runs = load_runs(paths)
    except SweepError as e:
        sys.exit(f"capacity_sweep: {e}")

    rows = []
    for r in runs:
        metric, se = score_run(r)
        logged = r["info"].get("d6_auc")
        if logged is not None and np.isfinite(logged) and not np.isclose(metric, logged, atol=1e-6):
            sys.exit(f"capacity_sweep: {r['path']}: recomputed D6 metric {metric:.6f} differs "
                     f"from run_info.json's {logged:.6f}")
        rows.append({"hidden": ",".join(map(str, r["info"]["settings"]["hidden"])),
                     "n_params": int(r["info"]["n_params"]), "metric": metric, "se": se,
                     "run": r["path"]})
    order = np.argsort([r["n_params"] for r in rows], kind="stable")
    rows = [rows[i] for i in order]
    chosen, best, eligible = select_1se([r["metric"] for r in rows], [r["se"] for r in rows],
                                        [r["n_params"] for r in rows])
    for i, r in enumerate(rows):
        r["within_1se"] = bool(eligible[i]); r["selected"] = i == chosen

    out = args.out_dir or (REPO_ROOT / "data" / "runs" / (
        datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-capacity-sweep"))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "capacity_sweep.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["hidden", "n_params", "metric", "se", "within_1se",
                                            "selected", "run"])
        wr.writeheader(); wr.writerows(rows)
    svg_plot(rows, chosen, best, out / "capacity_sweep.svg")

    b, c = rows[best], rows[chosen]
    s0 = runs[0]["info"]["settings"]
    lines = ["Capacity sweep: Matryoshka MLP architectures, selected by the 1-SE rule (D6's rule)",
             f"Fixed: MIND width {s0['width']}, gamma {s0['gamma']:g}, embedding {s0['dim']}, "
             f"lr {s0['lr']:g}, weight decay {s0['weight_decay']:g}, dropout {s0['dropout']:g}, "
             f"batch {s0['batch_size']}, seed {s0['seed']}; {runs[0]['sse'].shape[0]} "
             "PUMA-grouped folds with fold buffers",
             "Metric: D6's (mean R^2 over log2 m on the ladder; alpha per target chosen on the "
             "other folds); SE: jackknife over folds", "",
             f"  {'hidden':<22}{'params':>12}{'metric':>9}{'SE':>8}  within 1 SE"]
    for i, r in enumerate(rows):
        lines.append(f"  {r['hidden']:<22}{r['n_params']:>12,}{r['metric']:>9.4f}{r['se']:>8.4f}  "
                     f"{'yes' if r['within_1se'] else 'no '}"
                     + ("  <- best" if i == best else "") + ("  <- SELECTED" if i == chosen else ""))
    lines += ["",
              f"Best: {b['hidden']} at {b['metric']:.4f} +- {b['se']:.4f}; 1-SE threshold "
              f"{b['metric'] - b['se']:.4f}.",
              f"Selected: {c['hidden']} ({c['n_params']:,} parameters, {c['metric']:.4f}), the "
              "fewest parameters within 1 SE of the best.",
              "For the write-up: the architecture was selected by the 1-SE rule on the "
              "validation folds, consistent with D6's input-width selection.",
              "", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
