#!/usr/bin/env python3
"""
capacity_sweep.py -- selects one MLP setting from a sweep of run_mlp.py runs by a rule
fixed in advance: the 1-SE rule D6 uses for the input configuration, or (learning rate)
the best. The capacity sweep (hidden layers) was its first use; --vary picks the setting.

    python capacity_sweep.py ../../data/runs/<run 1> ../../data/runs/<run 2> ...
    python capacity_sweep.py --vary lr <runs ...>
    python capacity_sweep.py --glob '../../data/runs/*-mlp-split-*'   # every matching run

Each run is a run_mlp.py run (Matryoshka, all folds) that differs from the others only in
the setting being swept; everything else (split and folds, targets, report weights, the
other hyperparameters, seed) must match, or the runs are refused.

For each run:
    metric   D6's: the area under the weighted-mean R^2 vs log2(m) curve over the ladder,
             divided by its length (run_mlp.py's "D6 metric"), with per-target alpha
             chosen on the other folds, on the PUMA-grouped validation folds with fold
             buffers. Recomputed here from scores.npz and checked against run_info.json.
    SE       jackknife over folds: leave each fold out, recompute the metric from the
             other folds' pooled R^2, SE = sqrt((K-1)/K * sum (theta_g - mean)^2).
    size     trainable parameters (run_info.json's n_params, recorded by run_mlp.py).

Selection (fixed in advance; "within 1 SE" = metric >= best - SE of the best, as in D6):
    hidden        the fewest parameters within 1 SE (ties: higher metric)
    dropout       the most dropout within 1 SE (the 1-SE rule's most regularized model)
    weight_decay  the most weight decay within 1 SE
    lr            the best: a learning rate has no simpler direction to prefer
    input         D6's rule over (width, gamma): the truncation family (gamma 1) -> the
                  smallest width within 1 SE of the family's best; the penalty family
                  (full width, gamma > 1) -> the largest gamma within 1 SE of the family's
                  best; between the two winners, the higher metric

Output (--out-dir; default data/runs/<UTC time>-<name>/, name capacity-sweep for hidden,
else <setting>-sweep):
    <name>.csv     one row per run: the setting, n_params, metric, SE, within_1se,
                   selected, run (and family, for input)
    <name>.svg     metric +- SE against the setting (parameters on a log scale for hidden),
                   the 1-SE band(s), best and selected marked (plain SVG)
    report.txt     the table, the rule and the selection
    selected.json  the selection as settings and as run_mlp.py arguments (for chaining
                   stages; run_tuning_sweep.py reads it)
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

# what each sweep varies (run_info settings keys), the run_mlp.py flags, and the rule
SWEEPS = {
    "hidden": dict(keys=("hidden",), flags=("--hidden",), what="the architecture",
                   rule="the fewest parameters within 1 SE of the best"),
    "lr": dict(keys=("lr",), flags=("--lr",), what="the learning rate",
               rule="the best (a learning rate has no simpler direction to prefer)"),
    "dropout": dict(keys=("dropout",), flags=("--dropout",), what="the dropout rate",
                    rule="the most dropout within 1 SE of the best"),
    "weight_decay": dict(keys=("weight_decay",), flags=("--weight-decay",),
                         what="the weight decay",
                         rule="the most weight decay within 1 SE of the best"),
    "input": dict(keys=("width", "gamma"), flags=("--width", "--gamma"),
                  what="the input configuration",
                  rule="D6's: the smallest width within 1 SE of the truncation family's best, "
                       "the largest gamma within 1 SE of the penalty family's best, then the "
                       "higher of the two"),
}
VARIES = set(SWEEPS["hidden"]["keys"])   # kept for callers of the capacity sweep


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


def select_1se(metric, se, cost):
    """Index chosen by the 1-SE rule: the lowest cost (fewest parameters, or minus the
    amount of regularization) among those within 1 SE of the best (SE of the best); ties
    go to the higher metric. Returns (chosen, best, eligible)."""
    metric, se, cost = map(np.asarray, (metric, se, cost))
    best = int(np.nanargmax(metric))
    eligible = metric >= metric[best] - se[best]
    cand = np.flatnonzero(eligible)
    chosen = int(min(cand, key=lambda i: (cost[i], -metric[i])))
    return chosen, best, eligible


def select(rows, vary):
    """Apply `vary`'s rule to rows (dicts with metric, se, n_params and the settings).
    Returns (chosen, best, groups); each group is a dict(idx, best, thr, winner) over row
    indices, one per family (input) or one in all."""
    metric = np.array([r["metric"] for r in rows]); se = np.array([r["se"] for r in rows])

    def group(idx, cost):
        idx = list(idx)
        c, b, _ = select_1se(metric[idx], se[idx], cost)
        return dict(idx=idx, best=idx[b], winner=idx[c], thr=metric[idx[b]] - se[idx[b]])

    if vary == "input":
        wmax = max(r["width"] for r in rows)
        trunc = [i for i, r in enumerate(rows) if r["gamma"] == 1]
        pen = [i for i, r in enumerate(rows) if r["width"] == wmax and r["gamma"] != 1]
        groups = [g for g in (group(trunc, [rows[i]["width"] for i in trunc]) if trunc else None,
                              group(pen, [-rows[i]["gamma"] for i in pen]) if pen else None) if g]
        if len(trunc) + len(pen) != len(rows):
            raise SweepError("an input sweep's runs are either gamma 1 (truncation) or full "
                             "width with gamma > 1 (penalty), as in D6")
        chosen = max((g["winner"] for g in groups), key=lambda i: metric[i])
    else:
        # lower cost is simpler: fewer parameters, or more regularization
        cost = [r["n_params"] if vary == "hidden" else 0 if vary == "lr" else -r[vary]
                for r in rows]
        g = group(range(len(rows)), cost)
        if vary == "lr":
            g["winner"] = g["best"]
        groups, chosen = [g], g["winner"]
    return chosen, int(np.nanargmax(metric)), groups


def label(r, vary):
    if vary == "hidden":
        return ",".join(map(str, r["hidden"]))
    if vary == "input":
        return f"w{r['width']}" + (f" g{r['gamma']:g}" if r["gamma"] != 1 else "")
    return f"{r[vary]:g}"


def svg_plot(rows, chosen, best, groups, vary, path: Path):
    """metric +- SE against the setting, with each group's 1-SE band."""
    W, H, L, Rm, T, Bm = 720, 440, 80, 30, 50, 70
    y = np.array([r["metric"] for r in rows]); e = np.array([r["se"] for r in rows])
    cat = vary != "hidden"                       # categorical x: evenly spaced, labeled below
    x = np.arange(len(rows), dtype=float) if cat else np.log10([r["n_params"] for r in rows])
    pad_x = 0.5 if cat else 0.15
    xlo, xhi = x.min() - pad_x, x.max() + pad_x
    thrs = [g["thr"] for g in groups]
    ylo, yhi = min((y - e).min(), min(thrs)), max((y + e).max(), y.max())
    pad = (yhi - ylo) * 0.15 or 0.01
    ylo, yhi = ylo - pad, yhi + pad
    px = lambda v: L + (v - xlo) / (xhi - xlo) * (W - L - Rm)  # noqa: E731
    py = lambda v: T + (yhi - v) / (yhi - ylo) * (H - T - Bm)  # noqa: E731
    title = ("Capacity sweep: D6 metric vs model size" if vary == "hidden"
             else f"Tuning sweep ({vary}): D6 metric")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{W / 2}" y="24" text-anchor="middle" font-size="15">{title} '
           '(jackknife SE over folds)</text>']
    for g in groups:
        if cat:
            x0, x1 = px(x[min(g["idx"])] - 0.45), px(x[max(g["idx"])] + 0.45)
        else:
            x0, x1 = float(L), float(W - Rm)
        top = py(y[g["best"]])
        out += [f'<rect x="{x0:.1f}" y="{top:.1f}" width="{x1 - x0:.1f}" '
                f'height="{py(g["thr"]) - top:.1f}" fill="#4c78a8" fill-opacity="0.12"/>',
                f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{py(g["thr"]):.1f}" y2="{py(g["thr"]):.1f}" '
                'stroke="#4c78a8" stroke-dasharray="5 4"/>',
                # inside the band, at its left end (capacity plot) or right end (categorical,
                # where the left end can hold a selected point's tag)
                f'<text x="{(x1 - 6) if cat else (x0 + 6):.1f}" y="{py(g["thr"]) - 6:.1f}" '
                f'text-anchor="{"end" if cat else "start"}" fill="#4c78a8" '
                'font-size="11">best - 1 SE</text>']
    out += [f'<line x1="{L}" x2="{L}" y1="{T}" y2="{H - Bm}" stroke="#333"/>',
            f'<line x1="{L}" x2="{W - Rm}" y1="{H - Bm}" y2="{H - Bm}" stroke="#333"/>']
    for t in np.linspace(ylo, yhi, 5):
        out.append(f'<text x="{L - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{t:.3f}</text>')
        out.append(f'<line x1="{L - 4}" x2="{L}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="#333"/>')
    if cat:
        for i, r in enumerate(rows):
            # input: the penalty family is all full width, so its ticks show gamma alone
            tick = (f"g{r['gamma']:g}" if vary == "input" and r["gamma"] != 1 else r["label"])
            out.append(f'<text x="{px(x[i]):.1f}" y="{H - Bm + 18}" text-anchor="middle">'
                       f'{tick}</text>')
        xlab = {"input": "input: MIND width at gamma 1 | gamma at full width",
                "lr": "learning rate",
                "weight_decay": "weight decay"}.get(vary, vary)
    else:
        for k in range(int(np.floor(xlo)), int(np.ceil(xhi)) + 1):
            for mult in (1, 2, 5):
                v = k + np.log10(mult)
                if xlo <= v <= xhi:
                    lab = (f"{mult * 10 ** k / 1e6:g}M" if 10 ** k >= 1e6
                           else f"{mult * 10 ** k / 1e3:g}k")
                    out.append(f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{H - Bm}" '
                               f'y2="{H - Bm + 4}" stroke="#333"/>')
                    out.append(f'<text x="{px(v):.1f}" y="{H - Bm + 18}" '
                               f'text-anchor="middle">{lab}</text>')
        xlab = "trainable parameters (log scale)"
    out.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 22}" text-anchor="middle">{xlab}</text>')
    out.append(f'<text x="18" y="{(T + H - Bm) / 2}" text-anchor="middle" '
               f'transform="rotate(-90 18 {(T + H - Bm) / 2})">D6 metric (mean R^2 over log2 m)</text>')
    for i, r in enumerate(rows):
        cx, cy = px(x[i]), py(y[i])
        col = "#e45756" if i == chosen else ("#333" if i == best else "#4c78a8")
        out.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{py(y[i] - e[i]):.1f}" '
                   f'y2="{py(y[i] + e[i]):.1f}" stroke="{col}" stroke-width="1.5"/>')
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{6 if i in (chosen, best) else 4}" '
                   f'fill="{col}"/>')
        tag = {(True, True): "best, selected", (True, False): "selected",
               (False, True): "best"}.get((i == chosen, i == best), "")
        dy = -8 if i % 2 == 0 else 16          # alternate above / below so labels don't collide
        text = (r["label"] + (f" ({tag})" if tag else "")) if not cat else tag
        if text:
            out.append(f'<text x="{cx + 8:.1f}" y="{cy + dy:.1f}" fill="{col}">{text}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def load_runs(paths, vary="hidden"):
    keys = set(SWEEPS[vary]["keys"])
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
                if ref["info"]["settings"].get(k) != r["info"]["settings"].get(k)} - keys
        for k in ("train_targets", "report_weights"):
            if ref["info"].get(k) != r["info"].get(k):
                diff.add(k)
        if diff:
            raise SweepError(f"{r['path']} differs from {ref['path']} in {sorted(diff)}, not "
                             f"only in {sorted(keys)}; a {vary} sweep varies that alone")
    val = [tuple(json.dumps(r["info"]["settings"][k]) for k in sorted(keys)) for r in runs]
    if len(set(val)) < len(val):
        what = "hidden layers" if vary == "hidden" else f"{'/'.join(sorted(keys))} value"
        raise SweepError(f"two runs have the same {what}; pass each once")
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run_mlp.py run folders")
    p.add_argument("--vary", choices=sorted(SWEEPS), default="hidden",
                   help="the setting the runs differ in (default hidden: the capacity sweep)")
    p.add_argument("--glob", help="a glob of run folders, instead of listing them")
    p.add_argument("--out-dir", type=Path)
    args = p.parse_args(argv)
    vary, spec = args.vary, SWEEPS[args.vary]
    paths = list(args.runs) + (sorted(Path(g) for g in glob.glob(args.glob)) if args.glob else [])
    try:
        runs = load_runs(paths, vary)
    except SweepError as e:
        sys.exit(f"capacity_sweep: {e}")

    rows = []
    for r in runs:
        metric, se = score_run(r)
        logged = r["info"].get("d6_auc")
        if logged is not None and np.isfinite(logged) and not np.isclose(metric, logged, atol=1e-6):
            sys.exit(f"capacity_sweep: {r['path']}: recomputed D6 metric {metric:.6f} differs "
                     f"from run_info.json's {logged:.6f}")
        s = r["info"]["settings"]
        row = {"n_params": int(r["info"]["n_params"]), "metric": metric, "se": se,
               "run": r["path"], **{k: s[k] for k in spec["keys"]}}
        row["label"] = label(row, vary)
        rows.append(row)
    if vary == "hidden":
        key = lambda r: r["n_params"]  # noqa: E731
    elif vary == "input":
        key = lambda r: (r["gamma"] != 1, r["width"], r["gamma"])  # noqa: E731
    else:
        key = lambda r: r[vary]  # noqa: E731
    rows.sort(key=key)
    try:
        chosen, best, groups = select(rows, vary)
    except SweepError as e:
        sys.exit(f"capacity_sweep: {e}")
    for i, r in enumerate(rows):
        g = next(g for g in groups if i in g["idx"])
        r["within_1se"] = bool(r["metric"] >= g["thr"]); r["selected"] = i == chosen
        if vary == "input":
            r["family"] = "truncation" if r["gamma"] == 1 else "penalty"

    name = "capacity_sweep" if vary == "hidden" else f"{vary}_sweep"
    out = args.out_dir or (REPO_ROOT / "data" / "runs" / (
        datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + name.replace("_", "-")))
    out.mkdir(parents=True, exist_ok=True)
    fields = ([vary] + (["family"] if vary == "input" else [])
              + ["n_params", "metric", "se", "within_1se", "selected", "run"])
    with open(out / f"{name}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows([{**r, vary: r["label"]} for r in rows])
    svg_plot(rows, chosen, best, groups, vary, out / f"{name}.svg")

    c, b = rows[chosen], rows[best]
    sel_settings = {k: c[k] for k in spec["keys"]}
    cli = []
    for k, f in zip(spec["keys"], spec["flags"]):
        v = c[k]
        cli += [f, ",".join(map(str, v)) if k == "hidden" else repr(v)]
    (out / "selected.json").write_text(json.dumps(
        {"vary": vary, "rule": spec["rule"], "label": c["label"], "run": c["run"],
         "metric": c["metric"], "se": c["se"], "settings": sel_settings, "args": cli},
        indent=2) + "\n")

    s0 = runs[0]["info"]["settings"]
    fixed = {"width": f"MIND width {s0['width']}", "gamma": f"gamma {s0['gamma']:g}",
             "hidden": f"hidden {','.join(map(str, s0['hidden']))}",
             "dim": f"embedding {s0['dim']}", "lr": f"lr {s0['lr']:g}",
             "weight_decay": f"weight decay {s0['weight_decay']:g}",
             "dropout": f"dropout {s0['dropout']:g}", "batch_size": f"batch {s0['batch_size']}",
             "seed": f"seed {s0['seed']}"}
    head = ("Capacity sweep: Matryoshka MLP architectures, selected by the 1-SE rule (D6's rule)"
            if vary == "hidden" else f"Tuning sweep: {spec['what']} of the Matryoshka MLP")
    lines = [head,
             "Fixed: " + ", ".join(v for k, v in fixed.items() if k not in spec["keys"])
             + f"; {runs[0]['sse'].shape[0]} PUMA-grouped folds with fold buffers",
             "Metric: D6's (mean R^2 over log2 m on the ladder; alpha per target chosen on the "
             "other folds); SE: jackknife over folds",
             f"Rule (fixed in advance): {spec['rule']}", "",
             f"  {vary:<22}" + (f"{'family':<12}" if vary == "input" else "")
             + f"{'params':>12}{'metric':>9}{'SE':>8}  within 1 SE"]
    for i, r in enumerate(rows):
        lines.append(f"  {r['label']:<22}" + (f"{r['family']:<12}" if vary == "input" else "")
                     + f"{r['n_params']:>12,}{r['metric']:>9.4f}{r['se']:>8.4f}  "
                     f"{'yes' if r['within_1se'] else 'no '}"
                     + ("  <- best" if i == best else "") + ("  <- SELECTED" if i == chosen else ""))
    lines.append("")
    for g in groups:
        gb = rows[g["best"]]
        fam = f" ({rows[g['idx'][0]].get('family')} family)" if vary == "input" else ""
        lines.append(f"Best{fam}: {gb['label']} at {gb['metric']:.4f} +- {gb['se']:.4f}; "
                     f"1-SE threshold {g['thr']:.4f}" + (f"; winner {rows[g['winner']]['label']}"
                                                         if vary == "input" else "."))
    if vary == "hidden":
        lines += [f"Selected: {c['label']} ({c['n_params']:,} parameters, {c['metric']:.4f}), "
                  "the fewest parameters within 1 SE of the best.",
                  "For the write-up: the architecture was selected by the 1-SE rule on the "
                  "validation folds, consistent with D6's input-width selection."]
    else:
        lines += [f"Selected: {c['label']} ({c['metric']:.4f} +- {c['se']:.4f}), "
                  f"{spec['rule']}.",
                  f"For the write-up: {spec['what']} was selected on the validation folds by "
                  + ("the best D6 metric." if vary == "lr" else
                     "D6's rule (the 1-SE rule within each family)." if vary == "input" else
                     "the 1-SE rule toward more regularization, consistent with D6.")]
    if b is not c:
        lines.append(f"(The single best was {b['label']} at {b['metric']:.4f}.)")
    lines += ["", f"Artifacts: {out}"]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
