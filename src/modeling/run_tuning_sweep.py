#!/usr/bin/env python3
"""
run_tuning_sweep.py -- D11's sequential tuning of the Matryoshka MLP: one setting at a
time, each stage's winner fixed for the stages after it, each winner chosen by the rule
capacity_sweep.py states for that setting (fixed in advance):

    lr            3e-4, 1e-3, 3e-3                 the best
    dropout       0, 0.1, 0.3, 0.5                 the most dropout within 1 SE of the best
    weight_decay  1e-5, 1e-4, 1e-3, 1e-2           the most weight decay within 1 SE
    input         D6's 11 configurations           D6's rule (smallest width / largest
                  (7 widths at gamma 1; gamma 3,   gamma within 1 SE of its family's
                  10, 100, 1000 at full width)     best, then the higher of the two)

Everything else stays at run_mlp.py's defaults (D11's results: hidden 512,512, lr 1e-3,
dropout 0.3, weight decay 1e-2, width 128; give the old ones to repeat the sweep as run)
plus any extra run_mlp.py arguments given here; a tuned flag given here (e.g. --lr) is
only the starting value, until its stage replaces it. All runs use the split file's 5
PUMA-grouped folds with fold buffers.

    python run_tuning_sweep.py --split-file ../../data/processed/splits/splits.parquet \\
        --reuse ../../data/runs/<a run at the starting settings> --s3 s3://cs-230-data/runs/

A planned run whose exact settings (run_mlp.py --print-settings) match an existing run
-- one given with --reuse, or one from an earlier stage, such as the previous winner --
is not trained again; that run is used. Runs must also be on the same split and targets
(capacity_sweep.py checks).

Output: the runs in --out-root (data/runs/), and <UTC>-tuning-sweep/ there with one
folder per stage (capacity_sweep.py's table, plot, report, selected.json) and
summary.txt (each stage's winner and the final run_mlp.py arguments). If a stage ends
with fewer than two runs, the sweep stops there (later stages depend on it). With --s3,
--out-root is uploaded at the end, whether or not something failed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capacity_sweep as CS  # noqa: E402
import ridge_cp as R  # noqa: E402

DEFAULT_VALUES = {
    "lr": [3e-4, 1e-3, 3e-3],
    "dropout": [0.0, 0.1, 0.3, 0.5],
    "weight_decay": [1e-5, 1e-4, 1e-3, 1e-2],
}
STAGES = ("lr", "dropout", "weight_decay", "input")


def parse_values(stage, text):
    """'3e-4,1e-3' -> floats; for input 'w:g,w:g' -> (width, gamma) pairs."""
    if stage == "input":
        out = []
        for item in text.split(","):
            w, g = item.split(":")
            out.append((int(w), float(g)))
        return out
    return [float(v) for v in text.split(",")]


def stage_args(stage, v):
    spec = CS.SWEEPS[stage]
    vals = v if stage == "input" else (v,)
    out = []
    for f, x in zip(spec["flags"], vals):
        out += [f, repr(x)]
    return out


def canon(settings: dict) -> str:
    return json.dumps(settings, sort_keys=True)


def run_settings(run_dir: Path) -> str:
    return canon(json.loads((run_dir / "artifacts" / "run_info.json").read_text())["settings"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--stages", default=",".join(STAGES),
                   help=f"stages to run, in order (default {','.join(STAGES)})")
    p.add_argument("--values", action="append", default=[], metavar="STAGE=V1,V2,...",
                   help="override a stage's values (input: width:gamma pairs)")
    p.add_argument("--reuse", type=Path, action="append", default=[],
                   help="an existing run to use where its settings match a planned run")
    p.add_argument("--out-root", type=Path, default=CS.REPO_ROOT / "data" / "runs")
    p.add_argument("--s3", help="upload --out-root here at the end (e.g. s3://cs-230-data/runs/)")
    p.add_argument("--plan", action="store_true",
                   help="print the first stage's runs and which would be reused; train nothing")
    args, passthrough = p.parse_known_args(argv)

    stages = [s for s in args.stages.split(",") if s]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        sys.exit(f"run_tuning_sweep: unknown stage(s) {bad}; choose from {STAGES}")
    values = {}
    for item in args.values:
        st, _, text = item.partition("=")
        if st not in STAGES:
            sys.exit(f"run_tuning_sweep: --values {item}: unknown stage {st}")
        values[st] = parse_values(st, text)
    base = ["--split-file", str(args.split_file), "--out-root", str(args.out_root), *passthrough]

    def settings_for(extra):
        r = subprocess.run([sys.executable, str(HERE / "run_mlp.py"), *base, *extra,
                            "--print-settings"], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"run_tuning_sweep: run_mlp.py refused {extra}:\n{r.stdout}{r.stderr}")
        return canon(json.loads(r.stdout.strip().splitlines()[-1]))

    kind = next((passthrough[i + 1] for i, a in enumerate(passthrough[:-1]) if a == "--input-kind"),
                next((a.split("=", 1)[1] for a in passthrough if a.startswith("--input-kind=")), "mind"))
    if "input" in stages and kind != "mind":
        sys.exit(f"run_tuning_sweep: the input stage tunes MIND's width/gamma; with --input-kind "
                 f"{kind} leave it out (--stages lr,dropout,weight_decay)")
    if "input" in stages and "input" not in values:
        # D6's grid over the whole cache, not up to run_mlp.py's default width (128 after
        # this sweep); a --width given here sets the cache width instead
        given = any(a == "--width" or a.startswith("--width=") for a in passthrough)
        width = int(json.loads(settings_for([]))["width"]) if given else R.MIND_EDGES[-1]
        values["input"] = [(int(w), float(g)) for w, g in R.d6_configs(width)]
    for st in stages:
        values.setdefault(st, DEFAULT_VALUES.get(st))

    known = {}                                         # settings -> run dir
    for d in args.reuse:
        if not (d / "artifacts" / "run_info.json").exists():
            sys.exit(f"run_tuning_sweep: --reuse {d} has no artifacts/run_info.json")
        known.setdefault(run_settings(d), d)

    if args.plan:
        st = stages[0]
        print(f"Stage {st} ({CS.SWEEPS[st]['rule']}):")
        for v in values[st]:
            hit = known.get(settings_for(stage_args(st, v)))
            print(f"  {' '.join(stage_args(st, v)):<28}" + (f"reuse {hit}" if hit else "train"))
        print("Later stages depend on the winners; nothing trained.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    sweep_dir = args.out_root / f"{stamp}-tuning-sweep"
    sweep_dir.mkdir(parents=True)
    fixed, summary, status = [], [], 0
    try:
        for st in stages:
            spec = CS.SWEEPS[st]
            print(f"\n##### stage {st}: {len(values[st])} values; rule: {spec['rule']}", flush=True)
            runs = []
            for v in values[st]:
                extra = fixed + stage_args(st, v)
                want = settings_for(extra)
                if want in known:
                    print(f"=== {' '.join(stage_args(st, v))}: reusing {known[want]}", flush=True)
                    runs.append(known[want])
                    continue
                print(f"=== {' '.join(stage_args(st, v))}: training", flush=True)
                before = set(args.out_root.glob("*-mlp-split-*"))
                r = subprocess.run([sys.executable, str(HERE / "run_mlp.py"), *base, *extra])
                new = sorted(set(args.out_root.glob("*-mlp-split-*")) - before)
                if r.returncode != 0 or len(new) != 1:
                    print(f"!!! run failed ({' '.join(extra)}); continuing", flush=True)
                    status = 1
                    continue
                runs.append(new[0])
                known[run_settings(new[0])] = new[0]
            if len(runs) < 2:
                summary.append(f"{st}: fewer than two runs finished; stopped here")
                status = 1
                break
            out = sweep_dir / st
            r = subprocess.run([sys.executable, str(HERE / "capacity_sweep.py"), "--vary", st,
                                *map(str, runs), "--out-dir", str(out)])
            if r.returncode != 0:
                summary.append(f"{st}: the selection failed; stopped here")
                status = 1
                break
            sel = json.loads((out / "selected.json").read_text())
            fixed += sel["args"]
            summary.append(f"{st}: {sel['label']} (D6 metric {sel['metric']:.4f} +- "
                           f"{sel['se']:.4f}; {len(runs)} runs; {spec['rule']})")
    finally:
        text = "\n".join(["Tuning sweep (D11): stages in order, each winner fixed after it",
                          f"Extra run_mlp.py arguments: {' '.join(passthrough) or '(none)'}", "",
                          *summary, "",
                          "Final run_mlp.py arguments: " + (" ".join(fixed) or "(none)")])
        (sweep_dir / "summary.txt").write_text(text + "\n")
        print("\n" + text, flush=True)
        if args.s3:
            print(f"+ aws s3 cp {args.out_root}/ {args.s3} --recursive", flush=True)
            if subprocess.run(["aws", "s3", "cp", f"{args.out_root}/", args.s3,
                               "--recursive", "--only-show-errors"]).returncode != 0:
                status = 1
    sys.exit(status)


if __name__ == "__main__":
    main()
