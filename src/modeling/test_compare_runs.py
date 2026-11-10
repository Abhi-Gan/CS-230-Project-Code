#!/usr/bin/env python3
"""
test_compare_runs.py -- offline tests for compare_runs.py on synthetic run folders with
known R^2: the point estimates and the paired jackknife SE against an independent hand
computation, the decision rule both ways, --max-m, and the refusals (different folds,
targets, a partial run).

Run from anywhere (seconds): python src/modeling/test_compare_runs.py
"""
from __future__ import annotations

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
import compare_runs as C  # noqa: E402

RESULTS = []
K, W, V = 5, 16, 8
WIDTHS = np.arange(1, W + 1)
RELIABLE = np.array([True] * 6 + [False] * 2)


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail) != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2000:])


def write_run(root: Path, r2, folds=None, run_folds=None, ids=None):
    """r2: (K, W, V) per-fold R^2. SST = 100 everywhere; alpha 1 is best in every fold."""
    a = root / "artifacts"; a.mkdir(parents=True)
    sst = np.full((K, V), 100.0)
    pen = np.array([0.05, 0.0, 0.1])
    sse = (1 - r2[:, :, None, :] + pen[None, None, :, None]) * sst[:, None, None, :]
    np.savez(a / "scores.npz", SSE=sse, SST=sst, widths=WIDTHS,
             target_ids=np.array(ids or [f"T{v}" for v in range(V)]),
             folds=np.arange(200) % K if folds is None else folds,
             run_folds=np.arange(K) if run_folds is None else run_folds)
    return root


def hand(r2_main, r2_var, subset, lad):
    """Independent computation: with constant SST, pooled R^2 = mean of per-fold R^2."""
    def metric(r2, folds):
        curve = np.array([r2[folds][:, m - 1][:, subset].mean() for m in lad])
        xs = np.log2(lad)
        auc = sum((curve[i] + curve[i + 1]) / 2 * (xs[i + 1] - xs[i])
                  for i in range(len(lad) - 1)) / (xs[-1] - xs[0])
        return auc
    allf = np.arange(K)
    d = metric(r2_var, allf) - metric(r2_main, allf)
    jk = np.array([metric(r2_var, allf[allf != g]) - metric(r2_main, allf[allf != g])
                   for g in range(K)])
    return d, np.sqrt((K - 1) / K * ((jk - jk.mean()) ** 2).sum())


def main():
    tmp = Path(tempfile.mkdtemp(prefix="compare_test_"))
    try:
        rng = np.random.default_rng(0)
        base = 0.2 + 0.4 * np.log2(WIDTHS)[None, :, None] / 4 + 0.05 * rng.standard_normal((K, 1, V))
        base = np.broadcast_to(base, (K, W, V)).copy()
        good = base + 0.03 * RELIABLE + 0.002 * rng.standard_normal((K, W, V))  # steady gain
        e = 0.08 * rng.standard_normal((K, 1, 1)); e -= e.mean()   # fold noise, mean gain 0
        noisy = base + e * np.ones((1, W, V))
        m = write_run(tmp / "main", base)
        g = write_run(tmp / "good", good)
        n = write_run(tmp / "noisy", noisy)
        pd.DataFrame({"variable_id": [f"T{v}" for v in range(V)],
                      "prune": ~RELIABLE}).to_csv(tmp / "targets.csv", index=False)

        lad = [1, 2, 4, 8, 16]
        mr, gr = C.load_run(m), C.load_run(g)
        _, _, d, se = C.paired(mr, gr, RELIABLE, lad)
        hd, hse = hand(base, good, RELIABLE, np.array(lad))
        ok("C1 the difference and its paired jackknife SE match a hand computation",
           np.isclose(d[0], hd) and np.isclose(se[0], hse), (d[0], hd, se[0], hse))

        def cli(*extra):
            r = subprocess.run([sys.executable, str(HERE / "compare_runs.py"), "--main", m,
                                "--targets-csv", tmp / "targets.csv", "--headline",
                                tmp / "none.csv", *map(str, extra)], capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr
        rc, log = cli("--variant", g, "--variant", n)
        blocks = log.split("Variant: ")
        ok("C2 decision rule: a steady gain on the reliable set is flagged (pending a second "
           "seed); a gain that is only fold noise is not",
           rc == 0 and len(blocks) == 3 and "adopt only if a second seed pair agrees" in blocks[1]
           and "main design stays" in blocks[2], log)

        rc, log = cli("--variant", g, "--max-m", "10")
        ok("C3 --max-m keeps only ladder widths up to it", rc == 0
           and "Ladder used: [1, 2, 4, 8]" in log, log)

        bad_f = write_run(tmp / "other_folds", good, folds=(np.arange(200) + 1) % K)
        part = write_run(tmp / "partial", good, run_folds=np.array([0, 1]))
        ids2 = write_run(tmp / "other_ids", good, ids=[f"U{v}" for v in range(V)])
        r1, l1 = cli("--variant", bad_f)
        r2_, l2 = cli("--variant", part)
        r3, l3 = cli("--variant", ids2)
        ok("C4 refuses different folds, a partial run, and different targets",
           r1 != 0 and "different CV folds" in l1 and r2_ != 0 and "partial run" in l2
           and r3 != 0 and "different targets" in l3, l1 + l2 + l3)
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
