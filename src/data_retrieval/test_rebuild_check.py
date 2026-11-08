#!/usr/bin/env python3
"""
test_rebuild_check.py -- offline tests for acs_national.py's settings-aware rebuilds.

Builds a synthetic Census cache (49 states x every table in TABLES x 5 tracts) in a
temporary folder, so no API key or network is needed, then checks every rebuild
scenario: reuse, settings changes, --check writing nothing, crashes mid-build, stale
variables.csv, headline-flag resets, moved folders, --refresh, BUILD_INFO.txt, subset
runs, and the rule that only a complete build writes the shared national files (which
also keeps acs_slice.py run on its own out of the shared folder).

Run from anywhere (needs pandas, numpy, pyarrow, requests; takes about a minute):
    python src/data_retrieval/test_rebuild_check.py
Prints PASS/FAIL per test and exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acs_slice as S  # noqa: E402  (only TABLES and REGIONS are used, to shape the fixture)

# The fixture cache means no request is ever sent; dropping the key makes sure of it.
NO_KEY_ENV = {k: v for k, v in os.environ.items() if k != "CENSUS_API_KEY"}
SMALL = "B01001,B19013,B26001"  # most tests build 2 states x these 3 tables, a subset
N_STATES, N_TABLES = len(S.REGIONS), len(S.TABLES)
SMALL_SCOPE = f"2 of {N_STATES} states and 3 of {N_TABLES} tables"
# (tract code, size): population = 10 * size; 010300 has 60 people; 980000 is a 98xx tract
TRACTS = [("010100", 400), ("010200", 300), ("010300", 6), ("980000", 200), ("010400", 250)]
DETAILED = {  # realistic label hierarchies for the tables the tests look at
    "B01001": {"001": "Estimate!!Total:", "002": "Estimate!!Total:!!Male:",
               "003": "Estimate!!Total:!!Male:!!Under 5 years",
               "004": "Estimate!!Total:!!Male:!!5 years and over",
               "005": "Estimate!!Total:!!Female:", "006": "Estimate!!Total:!!Female:!!Under 5 years",
               "007": "Estimate!!Total:!!Female:!!5 years and over"},
    "B19013": {"001": "Estimate!!Median household income in the past 12 months"},
    "B26001": {"001": "Estimate!!Total"},
}
GENERIC = {"composition": {"001": "Estimate!!Total:", "002": "Estimate!!Total:!!Part A",
                           "003": "Estimate!!Total:!!Part B"},
           "median": {"001": "Estimate!!Median"}}


def _values(t, s, i):
    if t == "B01001":
        return {"001": 10 * s, "002": 5 * s, "003": s, "004": 4 * s,
                "005": 5 * s, "006": s, "007": 4 * s}
    if t == "B19013":
        return {"001": 50000 + 1000 * i}
    if t == "B26001":
        return {"001": 5 * i}
    if S.TABLES[t][0] == "median":
        return {"001": 1000 + 100 * i}
    return {"001": 10 * s, "002": 3 * s, "003": 7 * s}


def make_fixture(raw: Path) -> None:
    """Write the files acs_slice.py would otherwise download, in its cache layout, for
    every state and every table in TABLES. Connecticut gets 2022 planning-region county
    codes in the ACS and Gazetteer and 2020 codes in the other files, plus a crosswalk,
    so the Connecticut remap runs as in the real build."""
    for sub in ("acs/meta", "acs/2024", "ref"):
        (raw / sub).mkdir(parents=True, exist_ok=True)
    meta = {t: DETAILED.get(t, GENERIC.get(S.TABLES[t][0])) for t in S.TABLES}
    for t, labs in meta.items():
        (raw / f"acs/meta/{t}.json").write_text(json.dumps(
            {"variables": {f"{t}_{k}E": {"label": v} for k, v in labs.items()}}))
    puma, xwalk = ["STATEFP,COUNTYFP,TRACTCE,PUMA5CE"], ["tract_fips_2020,Tract_fips_2022"]
    for k, st in enumerate(sorted(S.REGIONS)):
        la, lo = 39.0 + (k % 7), -100.0 + 3 * (k // 7)  # inside the contiguous-US box
        new_co, old_co = ("110", "001") if st == "09" else ("001", "001")
        cen = ["STATEFP,COUNTYFP,TRACTCE,POPULATION,LATITUDE,LONGITUDE"]
        gaz = ["USPS\tGEOID\tALAND\tAWATER\tALAND_SQMI\tAWATER_SQMI\tINTPTLAT\tINTPTLONG"]
        data = {t: [] for t in meta}
        for i, (tr, s) in enumerate(TRACTS):
            for t in meta:
                vv, rec = _values(t, s, i), []
                for c in meta[t]:
                    rec += [str(vv[c]), None, str(max(1, vv[c] // 10)), None]  # E, EA, M, MA
                data[t].append(rec + [st, new_co, tr])
            cen.append(f"{st},{old_co},{tr},{10 * s},+{la + 0.01 * i:.6f},{lo + 0.01 * i:.6f}")
            puma.append(f"{st},{old_co},{tr},00101")
            gaz.append(f"XX\t{st}{new_co}{tr}\t{1_000_000 * (i + 1)}\t0\t0\t0\t"
                       f"{la + 0.01 * i:.6f}\t{lo + 0.01 * i:.6f}")
            if st == "09":
                xwalk.append(f"09{old_co}{tr},09{new_co}{tr}")
        for t in meta:
            hdr = [f"{t}_{c}{x}" for c in meta[t] for x in ("E", "EA", "M", "MA")]
            (raw / f"acs/2024/{t}_{st}.json").write_text(
                json.dumps([hdr + ["state", "county", "tract"]] + data[t]))
        (raw / f"ref/CenPop2020_Mean_TR{st}.txt").write_text("\n".join(cen) + "\n")
        (raw / f"ref/2024_gaz_tracts_{st}.txt").write_text("\n".join(gaz) + "\n")
    (raw / "ref/2020_Census_Tract_to_2020_PUMA.txt").write_text("\n".join(puma) + "\n")
    (raw / "ref/ct_2022tractcrosswalk.csv").write_text("\n".join(xwalk) + "\n")


class Env:
    """A scratch copy of the scripts laid out like the repo (<root>/<name>/src/data_retrieval),
    so the copy's shared folder is <root>/<name>/data/processed/ACS, plus a fixture cache
    shared by all copies and a scratch output folder."""

    def __init__(self, root: Path, name: str = "repo"):
        self.code = root / name / "src" / "data_retrieval"
        self.shared = root / name / "data" / "processed" / "ACS"
        if not self.code.exists():
            self.code.mkdir(parents=True)
            for f in ("acs_slice.py", "acs_national.py"):
                shutil.copy(HERE / f, self.code / f)
        self.raw, self.out = root / "raw", root / "out"
        if not self.raw.exists():
            make_fixture(self.raw)

    def run(self, *extra, states="06,48", tables=SMALL, combine=True, out=None, code=None, pre=""):
        """Run acs_national.py and return (exit code, output). `pre` is Python run first in
        the same process, to inject faults. The default 2-state, 3-table run is a subset, so
        combine=True adds --combine-subset to exercise the combine step; states="all" with
        tables=None is a complete build."""
        argv = ["acs_national.py", "--states", states, "--raw-dir", str(self.raw),
                "--out-dir", str(out or self.out)]
        if tables:
            argv += ["--tables", tables]
        if combine and (states != "all" or tables):
            argv.append("--combine-subset")
        prog = (f"import sys; sys.argv = {argv + list(extra)!r}\n{pre}\n"
                "import acs_national as N\nN.main()\n")
        r = subprocess.run([sys.executable, "-c", prog], cwd=code or self.code,
                           capture_output=True, text=True, env=NO_KEY_ENV)
        return r.returncode, r.stdout + r.stderr

    def tracts(self, out=None):
        return pd.read_parquet((out or self.out) / "acs_tracts_all.parquet")

    def build_info(self, out=None):
        p = (out or self.out) / "BUILD_INFO.txt"
        return p.read_text() if p.exists() else None


NATIONAL = ("acs_tracts_all.parquet", "acs_tracts_filtered.parquet", "variables.csv",
            "national_report.txt", "BUILD_INFO.txt")


def snapshot(folder: Path) -> dict:
    """Hash of every file under folder (to prove a run wrote nothing)."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def national_snapshot(folder: Path) -> dict:
    """Hash of the national files only (per-state files may change in a subset run)."""
    return {f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for f in NATIONAL if (folder / f).exists()}


def low_pop_excluded(df) -> bool:
    return bool(df.loc[df["GEOID"].str.endswith("010300"), "exclude"].all())


RESULTS, NAMES = [], []


def check(name, cond, log=""):
    RESULTS.append(bool(cond))
    NAMES.append(name.split()[0])
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and log:
        print("    " + log.strip().replace("\n", "\n    ")[-2500:])


def main():
    tmp = Path(tempfile.mkdtemp(prefix="rebuild_check_"))
    try:
        run_tests(tmp)
    except Exception:  # an expected file is missing, etc.: report it as a failure, not a crash
        RESULTS.append(False)
        print(f"FAIL crashed after {NAMES[-1] if NAMES else 'setup'}; remaining tests not run:\n"
              + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


def run_tests(tmp: Path) -> None:
    e = Env(tmp)

    # ---- settings-aware reuse (2-state, 3-table subsets with --combine-subset) ----
    rc, log = e.run()
    info = e.build_info()
    check("T1 fresh build writes national files and a settings ID",
          rc == 0 and "building (no summary" in log and info and "Settings ID:" in info
          and "States: SUBSET, 2 of 49 (CA, TX)" in info
          and f"SUBSET of tables (3 of {N_TABLES})" in info
          and not low_pop_excluded(e.tracts()), log)
    base = e.tracts()

    rc, log = e.run()
    check("T2 same settings: every state reused", rc == 0 and "(0 built, 2 reused)" in log, log)

    before = snapshot(tmp)
    rc, log = e.run("--min-pop", "100", "--check")
    check("T3 --check reports the change and writes nothing",
          rc == 0 and "would rebuild (--min-pop 50 -> 100)" in log and snapshot(tmp) == before, log)

    rc, log = e.run("--min-pop", "100")
    check("T4 --min-pop change rebuilds; data and BUILD_INFO agree",
          rc == 0 and "building (--min-pop 50 -> 100)" in log and low_pop_excluded(e.tracts())
          and "min-pop 100" in e.build_info(), log)

    rc, log = e.run()
    check("T5 reverting rebuilds and reproduces the first build exactly",
          rc == 0 and "building (--min-pop 100 -> 50)" in log and e.tracts().equals(base), log)

    p = e.out / "states/slice_summary_48.json"
    s = json.loads(p.read_text()); s.pop("settings", None); p.write_text(json.dumps(s))
    rc, log = e.run()
    check("T6 summary from before this patch: that state rebuilt",
          rc == 0 and "TX (48): building (built before settings were recorded)" in log
          and "CA (06): up to date" in log, log)

    (e.out / "states/acs_tracts_filtered_48.parquet").unlink()
    rc, log = e.run()
    check("T7 missing per-state file: only that state rebuilt",
          rc == 0 and "TX (48): building (output files missing" in log
          and "(1 built, 1 reused)" in log, log)

    # T8: a --min-pop 100 rebuild crashes after writing the parquet files; going back to
    # 50 must rebuild, not reuse the half-written (min-pop 100) files.
    crash = ("import pandas as pd\n"
             "def boom(*a, **k): raise RuntimeError('injected crash')\n"
             "pd.DataFrame.to_csv = boom")
    rc, log = e.run("--min-pop", "100", pre=crash)
    crashed = rc == 1 and "FAILED (RuntimeError: injected crash)" in log
    rc, log = e.run()
    check("T8 crash mid-build: next run rebuilds instead of trusting the old summary",
          crashed and rc == 0 and "building (no summary: never built, or the last build did "
          "not finish)" in log and e.tracts().equals(base), log)

    fam = Env(tmp, "repo_fam")  # same scripts with one family changed in TABLES
    f = fam.code / "acs_slice.py"
    src = f.read_text()
    assert '"B19013": ("median", "economic"),' in src
    f.write_text(src.replace('"B19013": ("median", "economic"),', '"B19013": ("median", "housing"),'))

    def b19013_family():
        v = pd.read_csv(e.out / "variables.csv")
        return v.loc[v["variable_id"] == "B19013_001", "family"].item()

    rc, log = e.run(code=fam.code)
    check("T9 family change in TABLES: every state rebuilt, variables.csv updated",
          rc == 0 and log.count("kind/family changed for B19013; acs_slice.py changed") == 2
          and b19013_family() == "housing", log)

    e.run()  # back to the original families for both states
    e.run(states="06", code=fam.code)  # subset run rewrites states/variables.csv with "housing"
    rc, log = e.run(states="48")  # TX is up to date, but states/variables.csv is stale
    check("T10 stale states/variables.csv from another run is regenerated",
          rc == 0 and "TX (48): up to date" in log and "rebuilding TX to regenerate it" in log
          and b19013_family() == "economic", log)

    e.run()
    (e.out / "states/variables.csv").unlink()
    rc, log = e.run()
    check("T11 deleted states/variables.csv: one state regenerates it, not a full rebuild",
          rc == 0 and "(0 built, 2 reused)" in log and "regenerated" in log, log)

    v = pd.read_csv(e.out / "variables.csv")
    v.loc[v["variable_id"].isin(["B19013_001", "pop_density"]), "is_headline"] = True
    v.to_csv(e.out / "variables.csv", index=False)
    rc1, log1 = e.run("--check")
    rc, log = e.run()
    check("T12 headline flags: --check warns, the run warns and BUILD_INFO records the reset",
          rc1 == 0 and "resets 2 is_headline flags" in log1 and rc == 0
          and "had 2 headline flags" in log and "reset 2 is_headline flags" in e.build_info(),
          log1 + log)

    cmt = Env(tmp, "repo_comment")
    (cmt.code / "acs_slice.py").write_text((cmt.code / "acs_slice.py").read_text() + "# note\n")
    rc, log = e.run("--check", code=cmt.code)
    check("T13 comment-only edit to acs_slice.py marks states stale",
          rc == 0 and log.count("would rebuild (acs_slice.py changed)") == 2, log)

    rc, log = e.run("--refresh", "--check")
    check("T14 --refresh rebuilds (it used to be ignored for finished states)",
          rc == 0 and log.count("would rebuild (--refresh)") == 2, log)

    moved = tmp / "moved_out"
    shutil.copytree(e.out, moved)
    shutil.rmtree(e.out)
    rc1, log1 = e.run("--check", out=moved)
    rc, log = e.run(out=moved)
    check("T15 moved/downloaded folder: states found by name and reused",
          rc1 == 0 and log1.count("): up to date") == 2 and rc == 0
          and "(0 built, 2 reused)" in log and e.tracts(moved).equals(base), log1 + log)
    e.out = moved

    rc, log = e.run(states="06,06,48")
    check("T16 duplicate --states entries are ignored", rc == 0 and "[ 2/2]" in log, log)

    rc, log = e.run(pre="import acs_national as N\n"
                        "def boom(*a, **k): raise RuntimeError('injected crash')\n"
                        "N.national_report = boom")
    check("T17 crash while combining leaves no BUILD_INFO.txt (never a stale one)",
          rc == 1 and e.build_info() is None, log)

    slice_out = tmp / "slice_only"
    r = subprocess.run([sys.executable, "acs_slice.py", "--state", "06", "--tables", "B01001",
                        "--raw-dir", str(e.raw), "--out-dir", str(slice_out)],
                       cwd=e.code, capture_output=True, text=True, env=NO_KEY_ENV)
    sm = json.loads((slice_out / "slice_summary_06.json").read_text()) if r.returncode == 0 else {}
    check("T18 acs_slice.py on its own still works and records its settings",
          r.returncode == 0 and sm.get("settings", {}).get("tables") == {"B01001": ["composition",
                                                                                "demographics"]}
          and len(sm.get("variables_sha256", "")) == 64, r.stdout + r.stderr)

    # ---- subset runs leave the national files alone ----
    e.run()  # restore a complete set of national files in e.out (T17 removed BUILD_INFO)
    nat = national_snapshot(e.out)
    rc1, log1 = e.run("--min-pop", "100", "--check", combine=False)
    rc, log = e.run("--min-pop", "100", combine=False)
    check("T19 subset run without --combine-subset: per-state files only, national unchanged",
          rc1 == 0 and "only per-state files would be built" in log1
          and rc == 0 and log.count("building (--min-pop 50 -> 100)") == 2
          and f"Subset run ({SMALL_SCOPE}): per-state files only" in log
          and "reach them on the next full run" in log
          and national_snapshot(e.out) == nat and len(nat) == len(NATIONAL), log1 + log)

    for label, extra in (("a run", ()), ("--check", ("--check",))):
        for spelling in (e.shared, e.shared / ".." / "ACS"):
            rc, log = e.run(*extra, out=spelling)
            check(f"T20 --combine-subset refused in the shared folder ({label}, "
                  f"{'plain' if spelling == e.shared else 'non-canonical'} path)",
                  rc != 0 and "refused in the shared folder" in log and not e.shared.exists(), log)

    dup = tmp / "dup_tables"
    rc, log = e.run(states="06", tables="B01001,B01001,B19013", out=dup)
    ids = pd.read_csv(dup / "variables.csv")["variable_id"] if rc == 0 else pd.Series(["x", "x"])
    check("T21 repeated --tables entries are processed once",
          rc == 0 and f"2 of {N_TABLES} tables" in log and ids.is_unique, log)

    # ---- complete builds in the copy's shared folder ----
    rc, log = e.run(states="all", tables=None, out=e.shared)
    info = e.build_info(e.shared)
    full = e.tracts(e.shared) if rc == 0 else None
    ct = full[full["GEOID"].str.startswith("09")] if full is not None else None
    check("T22 complete build (all states, all tables) writes the shared national files",
          rc == 0 and info is not None and f"States: all {N_STATES}" in info
          and f"all {N_TABLES} tables" in info and "Subset run" not in log
          and "rerun tract_points.py" in log and len(full) == N_STATES * len(TRACTS)
          and ct["GEOID"].str.startswith("09110").all()
          and (ct["point_source"] == "cenpop2020").all(), log)
    shared_nat = national_snapshot(e.shared)

    rc1, log1 = e.run("--check", states="all", tables="B01001", out=e.shared, combine=False)
    check("T23 table subset over all states counts as a subset",
          rc1 == 0 and f"Subset run (1 of {N_TABLES} tables)" in log1, log1)

    rc, log = e.run("--min-pop", "100", states="06", tables=None, out=e.shared, combine=False)
    check("T24 subset run in the shared folder rebuilds CA only; national files unchanged",
          rc == 0 and "CA (06): building (--min-pop 50 -> 100)" in log
          and "(1 built, 0 reused)" in log and "rerun tract_points.py" not in log
          and national_snapshot(e.shared) == shared_nat, log)

    rc, log = e.run(states="all", tables=None, out=e.shared)
    check("T25 next complete build rebuilds only the stale state and restores the data",
          rc == 0 and "CA (06): building (--min-pop 100 -> 50)" in log
          and f"(1 built, {N_STATES - 1} reused)" in log and e.tracts(e.shared).equals(full), log)

    # ---- acs_slice.py on its own never writes into the shared folder ----
    shared_nat = national_snapshot(e.shared)
    scratch = e.code.parents[1] / "data" / "scratch" / "acs_slice"
    base_cmd = [sys.executable, "acs_slice.py", "--state", "06", "--tables", "B01001",
                "--raw-dir", str(e.raw)]
    r1 = subprocess.run(base_cmd, cwd=e.code, capture_output=True, text=True, env=NO_KEY_ENV)
    r2 = subprocess.run(base_cmd + ["--out-dir", str(e.shared)], cwd=e.code, capture_output=True,
                        text=True, env=NO_KEY_ENV)
    check("T26 acs_slice.py alone writes to data/scratch/acs_slice and refuses the shared folder",
          r1.returncode == 0 and (scratch / "variables.csv").exists()
          and r2.returncode != 0 and "Refusing to write a one-state slice" in r2.stdout + r2.stderr
          and national_snapshot(e.shared) == shared_nat,
          r1.stdout + r1.stderr + r2.stdout + r2.stderr)


if __name__ == "__main__":
    main()
