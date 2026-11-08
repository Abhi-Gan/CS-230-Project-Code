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
    BUILD_INFO.txt                              build date, settings ID, states combined,
                                                provisional caveats; written last, so if it
                                                is missing the national files are from a
                                                build that did not finish

Run (needs acs_slice.py in the same folder, a Census API key, and pyarrow):
    export CENSUS_API_KEY=your_key
    python acs_national.py                      # all 49
    python acs_national.py --states 06,09,48    # build just these states (testing); the
                                                # national files are left unchanged
    python acs_national.py --states 06,09,48 --combine-subset --out-dir /tmp/acs_test
                                                # also combine them, in a scratch folder
    python acs_national.py --tables B01001,B19013 --out-dir /tmp/acs_test
                                                # a table subset is treated the same way
    python acs_national.py --check              # what would be rebuilt, and why; writes nothing

Resumable and settings-aware: a state is reused only if its last build
finished, its files are in states/, and it was built with the current settings
(--min-pop, --keep-98xx, the tables and their kinds/families, and the exact
acs_slice.py source; see acs_slice.build_settings). Any other state is rebuilt,
and the reason is printed. --rebuild rebuilds every requested state; --refresh
re-downloads and rebuilds every requested state. Downloads are otherwise cached,
so rebuilding reuses them; if a state fails (network hiccup, API outage), run
the same command again. About 1,300 API calls on a first run; expect roughly
30-90 minutes. --check prints the plan and writes nothing.

The settings record does not cover the downloaded data (use --refresh) or
library versions (use --rebuild after upgrading pandas or numpy).

Subset runs: a run with fewer than all 49 states (--states) or fewer than all
the tables in acs_slice.TABLES (--tables) builds per-state files only and
leaves the national files unchanged. So the national files in the shared folder
(data/processed/ACS, which tract_points.py, select_variables.py, tract_geo.py
and check_cb_tracts.py read) only ever come from a complete build: all states,
all tables. (For the same reason, acs_slice.py run on its own writes to
data/scratch/acs_slice and refuses the shared folder.) States rebuilt in a
subset run reach the national files on the next full run, which reuses every
up-to-date state and rebuilds the rest. A table subset rewrites each requested
state's files with only those tables, so the next full run rebuilds those
states; for a quick table test, prefer a scratch --out-dir. --combine-subset
also writes national files from just the subset, for testing the combine step;
it is refused in the shared folder, so give it a scratch --out-dir.

Cautions:
  - Every run that writes the national files rewrites variables.csv with
    is_headline = False; rerun select_variables.py --write-variables afterward
    (the script warns).
  - Files derived from the national files are not updated here: after a
    rebuild, rerun tract_points.py and select_variables.py and re-upload to S3.
"""
from __future__ import annotations

import argparse
import hashlib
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


SETTING_NAMES = {"acs_year": "ACS year", "min_pop": "--min-pop", "keep_98xx": "--keep-98xx",
                 "format": "file format"}


def _show(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def describe_changes(old: dict, new: dict) -> list[str]:
    """Human-readable differences between two settings records ([] = identical)."""
    out = [f"{name} {_show(old.get(k))} -> {_show(new.get(k))}"
           for k, name in SETTING_NAMES.items() if old.get(k) != new.get(k)]
    ot, nt = old.get("tables", {}), new.get("tables", {})
    added, removed = sorted(set(nt) - set(ot)), sorted(set(ot) - set(nt))
    if added:
        out.append(f"tables added: {', '.join(added)}")
    if removed:
        out.append(f"tables removed: {', '.join(removed)}")
    changed = sorted(t for t in set(ot) & set(nt) if ot[t] != nt[t])
    if changed:
        out.append(f"kind/family changed for {', '.join(changed)}")
    if old.get("acs_slice_sha256") != new.get("acs_slice_sha256"):
        out.append("acs_slice.py changed")
    known = set(SETTING_NAMES) | {"tables", "acs_slice_sha256"}
    out += [f"{k} changed" for k in sorted((set(old) | set(new)) - known)
            if old.get(k) != new.get(k)]
    if not out and old != new:  # should be unreachable; never reuse on doubt
        out.append("settings differ")
    return out


def state_outputs(summary: dict, states_dir: Path) -> dict:
    """A state's per-state output files, looked up in states_dir by file name.
    Summaries store absolute paths from the machine that built them; resolving by
    name means the check and the combine read the same files, even after the
    folder is moved or downloaded from S3. The shared variables.csv is left out:
    it is checked separately, against the hash in every summary."""
    return {k: states_dir / Path(p).name
            for k, p in (summary.get("outputs") or {}).items() if k != "variables"}


def stale_reasons(summary_path: Path, current: dict) -> list[str]:
    """Why a state's existing outputs can't be reused; [] means up to date.
    Replaces the old check, which looked only at whether the files existed."""
    if not summary_path.exists():
        return ["no summary: never built, or the last build did not finish"]
    try:
        summary = json.loads(summary_path.read_text())
    except ValueError:
        return ["summary file unreadable"]
    outputs = state_outputs(summary, summary_path.parent)
    gone = [p.name for p in outputs.values() if not p.exists()]
    if not outputs or gone:
        return [f"output files missing ({', '.join(gone) or 'none recorded'})"]
    if "settings" not in summary or "variables_sha256" not in summary:
        return ["built before settings were recorded"]
    return describe_changes(summary["settings"], current)


def sha256_of(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def headline_count(path: Path) -> int:
    """Number of is_headline == True rows in an existing variables.csv (0 if none)."""
    if not path.exists():
        return 0
    try:
        col = pd.read_csv(path, usecols=["is_headline"])["is_headline"]
    except (ValueError, KeyError):
        return 0
    return int(col.astype(str).str.strip().str.lower().eq("true").sum())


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


def build_info(args: argparse.Namespace, states: list, settings: dict,
               headline_reset: int = 0) -> str:
    """Short build manifest written alongside the data, so anyone opening the
    folder knows how it was built without digging into git history. Every state
    file is checked against `settings` before this is written, so it is accurate."""
    tbd_tables = sorted(t for t in args.tables if "TBD" in S.TABLES[t][1])
    n_tab = len(S.TABLES)
    lines = [
        f"Built: {datetime.now():%m/%d/%Y} with acs_national.py",
        f"Settings: min-pop {_show(float(args.min_pop))}, "
        f"98xx tracts {'kept' if args.keep_98xx else 'excluded'}, "
        f"families {'PROVISIONAL (' + ', '.join(tbd_tables) + ')' if tbd_tables else 'locked'}"
        + ("" if tbd_tables or set(args.tables) == set(S.TABLES) else " (for the tables built)") + ", "
        + (f"all {n_tab} tables" if set(args.tables) == set(S.TABLES)
           else f"SUBSET of tables ({len(args.tables)} of {n_tab})"),
        f"Settings ID: {S.settings_id(settings)} (acs_slice.py {settings['acs_slice_sha256']}); "
        f"every state file was checked against these settings",
        (f"States: all {len(S.REGIONS)} (48 contiguous states + DC)" if len(states) == len(S.REGIONS)
         else f"States: SUBSET, {len(states)} of {len(S.REGIONS)} "
              f"({', '.join(ABBR[s] for s in states)}); not a full national build"),
    ]
    if tbd_tables:
        lines.append("Will be rebuilt once the team fixes families and the exclusion threshold.")
    if headline_reset:
        lines.append(f"Headline flags: this build reset {headline_reset} is_headline flags in "
                     "variables.csv; rerun select_variables.py --write-variables.")
    lines.append('GEOID and other codes are strings; read tract_points.csv with dtype={"GEOID": str}.')
    return "\n".join(lines)


def main():
    ap = S.build_parser(description=__doc__)
    ap.add_argument("--states", default="all",
                    help="'all' (default) or comma-separated 2-digit FIPS codes; a subset of "
                         "states (or of --tables) builds per-state files only (see --combine-subset)")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild every requested state, even up-to-date ones (downloads stay cached)")
    ap.add_argument("--check", action="store_true",
                    help="report which states would be rebuilt and why, then exit; writes nothing")
    ap.add_argument("--combine-subset", action="store_true",
                    help="with a --states or --tables subset, also write national files from "
                         "just that subset (for testing); refused in the shared default --out-dir; "
                         "no effect on a complete build")
    args = ap.parse_args()
    args.tables = S.resolve_tables(args.tables)
    args.csv = False

    states = sorted(S.REGIONS) if args.states == "all" else \
        list(dict.fromkeys(x.strip().zfill(2) for x in args.states.split(",") if x.strip()))
    bad = [x for x in states if x not in S.REGIONS]
    if bad:
        sys.exit(f"Not among the 48 contiguous states + DC: {bad}")

    out = Path(args.out_dir)
    states_dir = out / "states"
    # A subset of states or of tables is not a national build (see the module docstring).
    scope = []
    if len(states) != len(S.REGIONS):
        scope.append(f"{len(states)} of {len(S.REGIONS)} states")
    if set(args.tables) != set(S.TABLES):
        scope.append(f"{len(args.tables)} of {len(S.TABLES)} tables")
    subset, scope = bool(scope), " and ".join(scope)  # scope: e.g. "2 of 49 states"
    shared = out.resolve() == Path(ap.get_default("out_dir")).resolve()
    if subset and args.combine_subset and shared:
        sys.exit(f"--combine-subset is refused in the shared folder {out}: tract_points.py, "
                 "select_variables.py, tract_geo.py and check_cb_tracts.py read it as the full "
                 "national build. Give --out-dir a scratch folder (downloads stay cached under "
                 "--raw-dir).")
    combine = not subset or args.combine_subset  # whether this run writes national files
    # JSON round trip so the record compares equal to the copy read back from disk
    current = json.loads(json.dumps(S.build_settings(args)))
    plan = {st: (["--rebuild"] if args.rebuild else ["--refresh"] if args.refresh else
                 stale_reasons(states_dir / f"slice_summary_{st}.json", current)) for st in states}
    var_src, var_dst = states_dir / "variables.csv", out / "variables.csv"
    print(f"Settings ID {S.settings_id(current)}: min-pop {_show(current['min_pop'])}, "
          f"98xx {'kept' if current['keep_98xx'] else 'excluded'}, {len(current['tables'])} tables, "
          f"acs_slice.py {current['acs_slice_sha256']}")

    if args.check:
        for i, st in enumerate(states, 1):
            why = plan[st]
            print(f"[{i:>2}/{len(states)}] {ABBR[st]} ({st}): "
                  + ("up to date" if not why else f"would rebuild ({'; '.join(why)})"))
        n_stale = sum(bool(w) for w in plan.values())
        print(f"\n{len(states) - n_stale} up to date, {n_stale} would be rebuilt.")
        if not combine:
            print(f"Subset run ({scope}): only per-state files would be built; the national "
                  "files would be left unchanged.")
        else:
            if not n_stale:  # if any state is rebuilt, its run rewrites variables.csv anyway
                hashes = {json.loads((states_dir / f"slice_summary_{st}.json").read_text())
                          ["variables_sha256"] for st in states}
                if len(hashes) != 1:
                    print("The run would stop: up-to-date states disagree about variables.csv.")
                elif sha256_of(var_src) not in hashes:
                    print(f"{var_src.name} in states/ is missing or was written with other "
                          f"settings; the run would rebuild {ABBR[states[0]]} to regenerate it.")
            if subset:
                print(f"--combine-subset: the national files would hold only {scope}.")
            n_head = headline_count(var_dst)
            print("A real run rewrites the national files"
                  + (f" and resets {n_head} is_headline flags in variables.csv." if n_head else "."))
        print("Check only: nothing was built or written.")
        return

    S.check_pyarrow()
    args.key = S.clean_key(args.key)
    if not args.key and args.refresh:
        print("--refresh re-downloads everything: about 1,300 API calls for all 49 states, over "
              "the 500-per-day keyless limit.")
    elif not args.key and any(plan.values()):
        print("A full first run makes about 1,300 API calls, over the 500-per-day keyless "
              "limit (rebuilds from the download cache make none).")
    states_dir.mkdir(parents=True, exist_ok=True)
    state_args = argparse.Namespace(**{**vars(args), "out_dir": str(states_dir)})

    summaries, failures, n_reused = {}, {}, 0
    t0 = time.time()
    for i, st in enumerate(states, 1):
        summary_path = states_dir / f"slice_summary_{st}.json"
        prefix = f"[{i:>2}/{len(states)}] {ABBR[st]} ({st})"
        if not plan[st]:
            summaries[st] = json.loads(summary_path.read_text())
            n_reused += 1
            print(f"{prefix}: up to date, reusing")
            continue
        print(f"{prefix}: building ({'; '.join(plan[st])}) ...", flush=True)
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
          f"{(time.time() - t0) / 60:.1f} min ({len(summaries) - n_reused} built, "
          f"{n_reused} reused).")
    if failures:
        print(f"Failed states (details in {states_dir}/error_<state>.txt):")
        for st, msg in failures.items():
            print(f"  {ABBR[st]} ({st}): {msg}")
        print("Run the same command again: up-to-date states are reused and downloads are "
              "cached." + (" National files are written only when every state succeeds."
                           if combine else ""))
        sys.exit(1)

    n_built = len(summaries) - n_reused
    if not combine:
        print(f"\nSubset run ({scope}): per-state files only; the national files in {out} "
              "were left unchanged." + (" The rebuilt states reach them on the next full run "
                                        "(no --states or --tables), which reuses every up-to-date "
                                        "state." if n_built else ""))
        return

    # Invariant check (should never fire): every state file must match the settings
    # BUILD_INFO.txt will report. Reused states match by construction (stale_reasons),
    # and fresh ones record the same build_settings() as `current`.
    off = [ABBR[st] for st in states if summaries[st].get("settings") != current]
    if off:
        sys.exit(f"Internal check failed: state files for {off} do not match the current "
                 "settings. Not writing national files; rerun with --rebuild.")

    # variables.csv is written by every state run, so the last run to touch it may
    # have used other settings (e.g. a --states subset run with different families).
    # All states built with the same settings write identical files; regenerate it if not.
    want = {summaries[st]["variables_sha256"] for st in states}
    if len(want) != 1:
        sys.exit("States built with the same settings disagree about variables.csv (the "
                 "metadata cache or the pandas version changed between builds?). Rebuild "
                 "every state with --rebuild.")
    want = want.pop()
    if sha256_of(var_src) != want:
        st = states[0]
        print(f"{var_src.name} in {states_dir} is missing or was written with other settings; "
              f"rebuilding {ABBR[st]} to regenerate it ...", flush=True)
        try:
            summaries[st] = S.run_state(st, state_args, quiet=True)
        except Exception as e:
            sys.exit(f"Rebuilding {ABBR[st]} failed ({type(e).__name__}: "
                     f"{S.redact(str(e)).splitlines()[0]}); rerun the same command.")
        if summaries[st]["variables_sha256"] != want or sha256_of(var_src) != want:
            sys.exit("Could not regenerate a consistent variables.csv; rerun with --rebuild.")
        print(f"{var_src.name} regenerated.", flush=True)

    if subset:  # only with --combine-subset, and never in the shared folder (checked above)
        print(f"Note: --combine-subset; the national files in {out} will hold only {scope} "
              "(recorded in BUILD_INFO.txt).")
    print("Combining states ...", flush=True)
    frames_all, frames_filt = [], []
    for st in states:
        o = state_outputs(summaries[st], states_dir)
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
    # BUILD_INFO.txt goes first and comes back last, so it never describes national
    # files that a crash left half-replaced: if it is missing, the build did not finish.
    (out / "BUILD_INFO.txt").unlink(missing_ok=True)
    all_df.to_parquet(out / "acs_tracts_all.parquet", index=False)
    filt_df.to_parquet(out / "acs_tracts_filtered.parquet", index=False)
    reset = headline_count(var_dst)
    shutil.copyfile(var_src, var_dst)

    text = national_report(summaries, all_df, filt_df, args, out)
    (out / "national_report.txt").write_text(text + "\n")
    (out / "BUILD_INFO.txt").write_text(build_info(args, states, current, reset) + "\n")
    print("\n" + text)
    if reset:
        print(f"\nWARNING: {var_dst} had {reset} headline flags (is_headline); this build reset "
              "them to False. Rerun select_variables.py with --write-variables (by default the "
              "previous list is still in data/processed/selection/headline_variables.csv).")
    if n_built and not subset:  # any state rebuilt (includes --rebuild / --refresh)
        print("\nState files were rebuilt: rerun tract_points.py (and select_variables.py once "
              "test states are locked), then re-upload data/processed/ to S3.")


if __name__ == "__main__":
    main()
