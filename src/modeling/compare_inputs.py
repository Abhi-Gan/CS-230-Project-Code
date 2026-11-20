#!/usr/bin/env python3
"""
compare_inputs.py -- compares two runs of the same model that differ only in their input
(e.g. the single-point MIND cache vs build_multipoint_cache.py's multi-point cache): D10's
switch gate, "adopt only if validation R^2 improves beyond the error bars".

    python compare_inputs.py --a ../../data/runs/<single-point run> \\
        --b ../../data/runs/<multi-point run>

Both runs must be the same kind (two ridge runs, two Matryoshka runs or two
full-information runs) on the same split, targets and report weights. Only the
configurations both runs scored are compared, so b can be a quick run of just the one
that matters (ridge: --widths 3072). For each such configuration (ridge: every width/gamma; Matryoshka: the ladder widths;
full-info: its one model) it prints the weighted mean pooled R^2 of each and the
difference b - a with its PAIRED fold-jackknife SE (same folds, so the shared
fold-to-fold variation cancels).

Gate reading used here (state it with the result; the team may set another): b improves
"beyond the error bars" if b - a > 2 paired SE at the configuration a run would report
(ridge: a's best configuration among those both scored; Matryoshka: the largest ladder
width both scored). This script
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
        common = [c for c in a["labels"] if c in b["labels"]]
        if not common:
            raise CC.CheckError(f"the runs share no configuration ({a['labels']} vs "
                                f"{b['labels']})")
    except CC.CheckError as e:
        sys.exit(f"compare_inputs: {e}")

    tr = ~a["eval_only"]
    w = np.where(tr, a["weights"], 0.0)
    labels = a["labels"]
    keep = [i for i, c in enumerate(labels) if c in common]
    if ka == "matryoshka":
        keep = [i for i in keep if a["widths"][i] & (a["widths"][i] - 1) == 0]  # the ladder
    bi = {c: j for j, c in enumerate(b["labels"])}
    cache_a = a["info"].get("data", {}).get("cache", "?")
    cache_b = b["info"].get("data", {}).get("cache", "?")
    lines = [f"Input comparison ({ka} runs): b - a, paired jackknife SE over folds",
             f"  a: {a['path']}\n     cache {cache_a}", f"  b: {b['path']}\n     cache {cache_b}",
             f"{int(tr.sum())} scored training targets, {a['sse'].shape[0]} folds", "",
             f"  {'configuration':<16}{'a':>8}{'b':>8}{'b - a':>9}{'SE':>8}{'z':>7}"]
    res = {}
    for c in keep:
        j = bi[labels[c]]
        # paired(x, y) returns x - y and then x's, y's per-target R^2: x = b, y = a
        d, se, rb, ra, both = CC.paired((b["sse"][:, j], b["sst"][:, j]),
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
