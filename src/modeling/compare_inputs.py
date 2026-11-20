#!/usr/bin/env python3
"""
compare_inputs.py -- compares two runs of the same model that differ only in their input
(e.g. the single-point MIND cache vs build_multipoint_cache.py's multi-point cache): D10's
switch gate, "adopt only if validation R^2 improves beyond the error bars".

    python compare_inputs.py --a ../../data/runs/<single-point run> \\
        --b ../../data/runs/<multi-point run>

Both runs must be the same kind (two ridge runs, two Matryoshka runs or two
full-information runs) on the same split, targets and report weights. For each
configuration both scored (ridge: every width/gamma; Matryoshka: the ladder widths;
full-info: its one model) it prints the weighted mean pooled R^2 of each and the
difference b - a with its PAIRED fold-jackknife SE (same folds, so the shared
fold-to-fold variation cancels).

Gate reading used here (state it with the result; the team may set another): b improves
"beyond the error bars" if b - a > 2 paired SE at the configuration a run would report
(ridge: the best configuration of a; Matryoshka: the largest ladder width). This script
reports; it does not switch anything.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ceiling_check as CC  # noqa: E402
import ridge_cp as R  # noqa: E402


def detect(path: Path) -> str:
    for kind in ("ridge", "full-info", "matryoshka"):
        try:
            CC.load(path, kind)
            return kind
        except CC.CheckError as e:
            if "is a" not in str(e):
                raise
    raise CC.CheckError(f"can't tell what kind of run {path} is")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=Path, required=True, help="the reference run (e.g. single point)")
    p.add_argument("--b", type=Path, required=True, help="the run with the new input")
    args = p.parse_args(argv)
    try:
        ka, kb = detect(args.a), detect(args.b)
        if ka != kb:
            raise CC.CheckError(f"--a is a {ka} run and --b a {kb} run; compare like with like")
        a, b = CC.load(args.a, ka), CC.load(args.b, kb)
        CC.check_same(a, b)
        if a["labels"] != b["labels"]:
            raise CC.CheckError(f"the runs scored different configurations ({a['labels']} vs "
                                f"{b['labels']}); rerun with the same --widths/--gammas or "
                                "probe widths")
    except CC.CheckError as e:
        sys.exit(f"compare_inputs: {e}")

    tr = ~a["eval_only"]
    w = np.where(tr, a["weights"], 0.0)
    labels = a["labels"]
    if ka == "matryoshka":
        keep = [i for i, m in enumerate(a["widths"]) if m & (m - 1) == 0]   # the ladder
    else:
        keep = list(range(len(labels)))
    cache_a = a["info"].get("data", {}).get("cache", "?")
    cache_b = b["info"].get("data", {}).get("cache", "?")
    lines = [f"Input comparison ({ka} runs): b - a, paired jackknife SE over folds",
             f"  a: {a['path']}\n     cache {cache_a}", f"  b: {b['path']}\n     cache {cache_b}",
             f"{int(tr.sum())} scored training targets, {a['sse'].shape[0]} folds", "",
             f"  {'configuration':<16}{'a':>8}{'b':>8}{'b - a':>9}{'SE':>8}{'z':>7}"]
    res = {}
    for c in keep:
        d, se, ra, rb, both = CC.paired((b["sse"][:, c], b["sst"][:, c]),
                                        (a["sse"][:, c], a["sst"][:, c]), w)
        res[c] = (d, se, ra, rb, both)
        z = d / se if np.isfinite(se) and se > 0 else float("nan")
        lines.append(f"  {labels[c]:<16}{R.weighted_mean(ra, w):>8.4f}"
                     f"{R.weighted_mean(rb, w):>8.4f}{d:>+9.4f}{se:>8.4f}{z:>+7.1f}")
    if ka == "ridge":
        gate = int(np.nanargmax([R.weighted_mean(a["r2"][c], w) for c in keep]))
        gate = keep[gate]
    else:
        gate = keep[-1]
    d, se, ra, rb, both = res[gate]
    lines += ["", f"At {labels[gate]} (the configuration a reports): b - a = {d:+.4f} +- {se:.4f}; "
                  f"b is better on {int(((rb > ra) & both & tr).sum())} of {int((both & tr).sum())} "
                  "targets",
              f"Gate (b - a > 2 paired SE): {'PASSES' if np.isfinite(se) and d > 2 * se else 'does not pass'}"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
