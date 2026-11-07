#!/usr/bin/env python3
"""
acs_national.py -- run the ACS slice for all 48 contiguous states + DC and
combine the results into national files.

Outputs (in --out-dir, default data/processed/ACS):
    states/acs_tracts_all_<state>.parquet       per-state files (same as the slice)
    states/acs_tracts_filtered_<state>.parquet
    states/slice_report_<state>.txt, states/slice_summary_<state>.json
    acs_tracts_all.parquet                      every tract, all states (C1)
    acs_tracts_filtered.parquet                 excluded tracts removed (C1)
    variables.csv                               one row per variable (C2)
    national_report.txt                         checks across all states
    BUILD_INFO.txt                              build date, settings, provisional caveats

Run (needs acs_slice.py in the same folder, a Census API key, and pyarrow):
    export CENSUS_API_KEY=your_key
    python acs_national.py                      # all 49
    python acs_national.py --states 06,09,48    # a subset, for testing

Resumable: finished states are skipped and downloads are cached, so if a
state fails (network hiccup, API outage), just run the same command again.
About 1,300 API calls in total; expect roughly 30-90 minutes on a first run.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

import acs_slice as S

ABBR = {
    "01": "AL", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE",
    "11": "DC", "12": "FL", "13": "GA", "16": "ID", "17": "IL", "18": "IN", "19": "IA",
    "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI",
    "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK",
    "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX",
    "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI", "56": "WY",
}
assert set(ABBR) == set(S.REGIONS), "state lists out of sync"


def outputs_exist(summary_path: Path) -> bool:
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    return all(Path(p).exists() for p in summary["outputs"].values())


def national_report(summaries: dict, all_df, filt_df, args, out: Path) -> str:
    st = sorted(summaries)
    r = [f"National ACS build report: {len(st)} states, ACS {S.ACS_YEAR - 4}-{S.ACS_YEAR} 5-year",
         "=" * 72, "",
         f"Tracts: {len(all_df)} in the all file, {len(filt_df)} in the filtered file "
         f"({len(all_df) - len(filt_df)} excluded)"]
    reasons = all_df["exclude_reason"].replace("", "not excluded").value_counts()
    r += [f"  {k}: {n}" for k, n in reasons.items()]
    n98 = sum(summaries[s]["n_98xx_populated"] for s in st)
    p98 = sum(summaries[s]["people_98xx_populated"] for s in st)
    r.append(f"  Populated 98xx tracts (>= {int(args.min_pop)} people): {n98}, holding {p98} "
             f"people ({p98 / max(all_df['population'].sum(), 1):.2%} of all residents)"
             + ("; kept (--keep-98xx)" if args.keep_98xx else "; excluded"))

    r += ["", "CHECK 1. Tract counts by state (ACS / Centers / PUMA / Gazetteer)",
          f"  {'st':<4}{'ACS':>7}{'CenPop':>8}{'PUMA':>7}{'Gaz':>7}  identical"]
    for s in st:
        c = summaries[s]["counts"]
        vals = [c.get(k, 0) for k in ("ACS (B01001)", "Centers of Population",
                                      "PUMA relationship", "Gazetteer")]
        r.append(f"  {ABBR[s]:<4}{vals[0]:>7}{vals[1]:>8}{vals[2]:>7}{vals[3]:>7}  "
                 f"{'YES' if summaries[s]['identical_sets'] else 'NO'}")
    for s in st:
        for name, d in summaries[s]["set_diffs"].items():
            if d["n_acs_only"] or d["n_other_only"]:
                r.append(f"  {ABBR[s]} {name}: {d['n_acs_only']} in ACS only "
                         f"{d['acs_only'][:5]}; {d['n_other_only']} in {name} only "
                         f"{d['other_only'][:5]}")
        if summaries[s]["tables_with_different_tracts"]:
            r.append(f"  {ABBR[s]} ACS tables with a different tract set: "
                     f"{summaries[s]['tables_with_different_tracts']}")
        r += [f"  {ABBR[s]}{note}" for note in summaries[s]["ct_notes"]]

    r += ["", "CHECK 2. Columns per table"]
    probs = [f"  {ABBR[s]}{p}" for s in st for p in summaries[s]["col_problems"]]
    r += probs or ["  OK in every state: every variable has E, M, EA and MA"]

    r += ["", "Codes in place of values (national totals)"]
    totals = {}
    for s in st:
        for k, n in summaries[s]["codes"].items():
            totals[k] = totals.get(k, 0) + n
    r += [f"  {k}: {n}" for k, n in sorted(totals.items())] or ["  none"]

    r += ["", "Leaf-sum and subtotal checks (only problems are listed)"]
    lines = []
    for s in st:
        for lc in summaries[s]["leaf_checks"]:
            if (lc["max_dev"] or 0) > 1e-6 or lc["rates_over_one"]:
                lines.append(f"  {ABBR[s]} {lc['table']}: leaf sums off by up to "
                             f"{lc['max_dev']:.2e}; rates>1: {lc['rates_over_one']}")
        for si in summaries[s]["subtotal_issues"]:
            lines.append(f"  {ABBR[s]} {si['variable']} [{si['label']}]: {si['tracts_differ']} "
                         f"tracts differ, up to {si['max_people']:.0f} people")
    r += lines or ["  OK in every state"]

    r += ["", "Coded medians (share of filtered tracts with a value that are top/bottom-coded)"]
    meds = sorted({v for s in st for v in summaries[s]["coded"]})
    for v in meds:
        top = sum(summaries[s]["coded"][v]["top"] for s in st)
        bot = sum(summaries[s]["coded"][v]["bottom"] for s in st)
        n = sum(summaries[s]["coded"][v]["with_value"] for s in st)
        shares = sorted(((summaries[s]["coded"][v]["top"] + summaries[s]["coded"][v]["bottom"])
                         / max(summaries[s]["coded"][v]["with_value"], 1), s) for s in st)
        worst = ", ".join(f"{ABBR[s]} {x:.1%}" for x, s in reversed(shares[-5:]))
        r.append(f"  {v}: top {top}, bottom {bot} of {n} ({(top + bot) / max(n, 1):.2%}); "
                 f"highest: {worst}")

    r += ["", "Tract points"]
    srcs = all_df["point_source"].value_counts()
    r += [f"  {k}: {n}" for k, n in srcs.items()]
    outside = sum(summaries[s]["points_outside_box"] for s in st)
    nopoint = sum(summaries[s]["filtered_without_point"] for s in st)
    r.append(f"  Points outside the contiguous-US box: {outside}")
    r.append(f"  Filtered-file tracts without a point: {nopoint}")

    r += ["", "Combined-file checks"]
    r.append(f"  Duplicate GEOIDs in the all file: {int(all_df['GEOID'].duplicated().sum())}")
    r.append(f"  States in the all file: {all_df['state_fips'].nunique()}")
    r += ["", "Outputs",
          f"  {out / 'acs_tracts_all.parquet'}  ({len(all_df)} rows, {all_df.shape[1]} columns)",
          f"  {out / 'acs_tracts_filtered.parquet'}  ({len(filt_df)} rows)",
          f"  {out / 'variables.csv'}"]
    return "\n".join(r)


def build_info(args: argparse.Namespace) -> str:
    """Short build manifest written alongside the data, so anyone opening the
    folder knows how it was built without digging into git history."""
    tbd_tables = sorted(t for t, (_, fam) in S.TABLES.items() if "TBD" in fam)
    lines = [
        f"Built: {datetime.now():%m/%d/%Y} with acs_national.py",
        f"Settings: min-pop {int(args.min_pop)}, "
        f"98xx tracts {'kept' if args.keep_98xx else 'excluded'}, "
        f"families {'PROVISIONAL (' + ', '.join(tbd_tables) + ')' if tbd_tables else 'locked'}",
    ]
    if tbd_tables:
        lines.append("Will be rebuilt once the team fixes families and the exclusion threshold.")
    lines.append('GEOID and other codes are strings; read tract_points.csv with dtype={"GEOID": str}.')
    return "\n".join(lines)


def main():
    ap = S.build_parser(description=__doc__)
    ap.add_argument("--states", default="all",
                    help="'all' (default) or comma-separated 2-digit FIPS codes")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild states that already finished (downloads stay cached)")
    args = ap.parse_args()
    S.check_pyarrow()
    args.key = S.clean_key(args.key)
    if not args.key:
        print("A full run makes about 1,300 API calls, over the 500-per-day keyless limit.")
    args.tables = S.resolve_tables(args.tables)
    args.csv = False

    states = sorted(S.REGIONS) if args.states == "all" else \
        [x.strip().zfill(2) for x in args.states.split(",")]
    bad = [x for x in states if x not in S.REGIONS]
    if bad:
        sys.exit(f"Not among the 48 contiguous states + DC: {bad}")

    out = Path(args.out_dir)
    states_dir = out / "states"
    states_dir.mkdir(parents=True, exist_ok=True)
    state_args = argparse.Namespace(**{**vars(args), "out_dir": str(states_dir)})

    summaries, failures = {}, {}
    t0 = time.time()
    for i, st in enumerate(states, 1):
        summary_path = states_dir / f"slice_summary_{st}.json"
        prefix = f"[{i:>2}/{len(states)}] {ABBR[st]} ({st})"
        if not args.rebuild and outputs_exist(summary_path):
            summaries[st] = json.loads(summary_path.read_text())
            print(f"{prefix}: already done, skipping")
            continue
        print(f"{prefix}: running ...", flush=True)
        ts = time.time()
        try:
            summaries[st] = S.run_state(st, state_args, quiet=True)
        except Exception as e:  # keep going; report at the end
            failures[st] = f"{type(e).__name__}: {S.redact(str(e)).splitlines()[0]}"
            (states_dir / f"error_{st}.txt").write_text(S.redact(traceback.format_exc()))
            print(f"{prefix}: FAILED ({failures[st]})", flush=True)
            continue
        (states_dir / f"error_{st}.txt").unlink(missing_ok=True)  # clear an earlier failure
        sm = summaries[st]
        flag = "" if sm["identical_sets"] else "  <-- tract sets differ, see report"
        print(f"{prefix}: {sm['n_tracts']} tracts, {sm['n_tracts'] - sm['n_filtered']} "
              f"excluded, {time.time() - ts:.0f}s{flag}", flush=True)

    print(f"\nFinished {len(summaries)} of {len(states)} states in "
          f"{(time.time() - t0) / 60:.1f} min.")
    if failures:
        print(f"Failed states (details in {states_dir}/error_<state>.txt):")
        for st, msg in failures.items():
            print(f"  {ABBR[st]} ({st}): {msg}")
        print("Run the same command again: finished states are skipped and downloads "
              "are cached. National files are written only when every state succeeds.")
        sys.exit(1)

    print("Combining states ...", flush=True)
    frames_all, frames_filt = [], []
    for st in states:
        o = summaries[st]["outputs"]
        frames_all.append(pd.read_parquet(o["all"]))
        frames_filt.append(pd.read_parquet(o["filtered"]))
    cols = [set(f.columns) for f in frames_all]
    if any(c != cols[0] for c in cols):
        diff = {ABBR[st]: sorted(c ^ cols[0])[:5] for st, c in zip(states, cols) if c != cols[0]}
        sys.exit(f"Column sets differ between states: {diff}")
    all_df = pd.concat(frames_all, ignore_index=True)
    filt_df = pd.concat(frames_filt, ignore_index=True)
    if all_df["GEOID"].duplicated().any():
        sys.exit("Duplicate GEOIDs across states; not writing national files.")
    all_df.to_parquet(out / "acs_tracts_all.parquet", index=False)
    filt_df.to_parquet(out / "acs_tracts_filtered.parquet", index=False)
    shutil.copyfile(states_dir / "variables.csv", out / "variables.csv")

    text = national_report(summaries, all_df, filt_df, args, out)
    (out / "national_report.txt").write_text(text + "\n")
    (out / "BUILD_INFO.txt").write_text(build_info(args) + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
