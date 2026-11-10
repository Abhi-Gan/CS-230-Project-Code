#!/usr/bin/env python3
"""
acs_slice.py -- end-to-end ACS slice for one state (default: California, 06).

Pull -> clean -> rates with SEs -> outputs (inventory C1, C2), plus a report:

    <out>/acs_tracts_all_<state>.parquet       every tract, with exclusion flags (C1)
    <out>/acs_tracts_filtered_<state>.parquet  excluded tracts removed (C1)
    <out>/variables.csv                        one row per variable (C2)
    <out>/slice_report_<state>.txt             sanity checks (tract counts, columns
                                               per table, sentinels, leaf sums, ...)
    <out>/slice_summary_<state>.json           the same checks, machine-readable, plus
                                               the settings the state was built with
                                               and a hash of variables.csv; acs_national.py
                                               uses these to tell up-to-date states from
                                               stale ones. Written last and deleted when a
                                               run starts, so it exists only for a state
                                               whose last build finished.

Default --out-dir when run on its own: data/scratch/acs_slice. A one-state test never
touches data/processed/ACS, whose national files (including variables.csv) other
scripts read, and writing there directly is refused. acs_national.py writes its
per-state files to data/processed/ACS/states/.

Exclusion rule (provisional): a tract is excluded from the filtered file if it
has zero land area (water-only), ACS population below --min-pop (default 50), or
a 98xx special-land-use tract code (parks, airports, military installations,
industrial parks), even when populated. --keep-98xx restores 98xx tracts.
File names carry the state code so per-state runs don't overwrite each other;
the national build combines them.

Setup:
    pip install requests pandas numpy pyarrow
    export CENSUS_API_KEY=your_key   # free: https://api.census.gov/data/key_signup.html

Run:
    python acs_slice.py --state 06
    python acs_slice.py --state 06 --tables B01001,B19013   # quick subset

Downloads are cached under --raw-dir, so re-runs make no network calls.
Use --refresh to re-download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/data_retrieval -> src -> repo root

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
ACS_YEAR = 2024  # 2020-2024 5-year release
ACS_BASE = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"

CENPOP_URL = ("https://www2.census.gov/geo/docs/reference/cenpop2020/tract/"
              "CenPop2020_Mean_TR{state}.txt")
PUMA_URL = ("https://www2.census.gov/geo/docs/maps-data/data/rel2020/"
            "2020_Census_Tract_to_2020_PUMA.txt")
GAZ_URLS = [  # tried in order; the national zip is the fallback
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/"
    "2024_gaz_tracts_{state}.txt",
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/"
    "2024_Gaz_tracts_national.zip",
]
CT_XWALK_URL = ("https://raw.githubusercontent.com/CT-Data-Collaborative/"
                "2022-tract-crosswalk/main/2022tractcrosswalk.csv")

# table -> (kind, family). Families are locked (Option B): the Census Bureau's ACS Data
# Profiles -- DP05 (demographic) and DP02 (social) -> "demographics", DP03 -> "economic",
# DP04 -> "housing" -- so no placement is a judgment call. Population density (derived, in
# no profile) stays with housing as built environment.
TABLES = {
    # demographics and social (DP05, DP02)
    "B01001": ("composition", "demographics"),   # sex by age: DP05
    "B03002": ("composition", "demographics"),   # Hispanic origin by race: DP05
    "B05002": ("composition", "demographics"),   # place of birth: DP02
    "B11001": ("composition", "demographics"),   # household type: DP02
    "B11016": ("composition", "demographics"),   # household type by size: DP02
    "C16002": ("composition", "demographics"),   # household language: DP02
    "B15003": ("composition", "demographics"),   # educational attainment: DP02
    # economic (DP03)
    "B08301": ("composition", "economic"),       # means of transportation to work: DP03
    "B08303": ("composition", "economic"),       # travel time to work: DP03
    "B19001": ("composition", "economic"),       # household income: DP03
    "B19013": ("median", "economic"),            # median household income: DP03
    "B23025": ("composition", "economic"),       # employment status: DP03
    "C17002": ("composition", "economic"),       # ratio of income to poverty level: DP03
    "C24010": ("composition", "economic"),       # occupation by sex: DP03
    "B27010": ("composition", "economic"),       # health insurance by age: DP03
    # housing (DP04)
    "B25002": ("composition", "housing"),        # occupancy: DP04
    "B25003": ("composition", "housing"),        # tenure: DP04
    "B25024": ("composition", "housing"),        # units in structure: DP04
    "B25034": ("composition", "housing"),        # year structure built: DP04
    "B25041": ("composition", "housing"),        # bedrooms: DP04
    "B25044": ("composition", "housing"),        # tenure by vehicles available: DP04
    "B25063": ("composition", "housing"),        # gross rent: DP04
    "B25064": ("median", "housing"),             # median gross rent: DP04
    "B25075": ("composition", "housing"),        # home value: DP04
    "B25077": ("median", "housing"),             # median home value: DP04
    # flag only, not a target
    "B26001": ("flag", "none"),
}

# Census codes that appear in place of values (inventory A1)
EST_CODES = {-666666666, -888888888, -999999999, -222222222, -333333333, -555555555}
MOE_CONTROLLED = -555555555  # controlled estimate: SE = 0, keep
MOE_TOO_FEW = -222222222     # too few sample cases: mask the estimate too
MOE_OPEN_ENDED = -333333333  # median in open-ended interval: keep coded value, SE unknown
MOE_OTHER = {-666666666, -888888888, -999999999}
Z90 = 1.645                  # ACS MOEs are 90% intervals: SE = MOE / 1.645

CONUS_BOX = (24.0, 50.0, -125.0, -66.0)  # lat_min, lat_max, lon_min, lon_max

REGIONS = {  # state FIPS -> (region, division); 48 contiguous states + DC
    "09": ("Northeast", "New England"), "23": ("Northeast", "New England"),
    "25": ("Northeast", "New England"), "33": ("Northeast", "New England"),
    "44": ("Northeast", "New England"), "50": ("Northeast", "New England"),
    "34": ("Northeast", "Middle Atlantic"), "36": ("Northeast", "Middle Atlantic"),
    "42": ("Northeast", "Middle Atlantic"),
    "17": ("Midwest", "East North Central"), "18": ("Midwest", "East North Central"),
    "26": ("Midwest", "East North Central"), "39": ("Midwest", "East North Central"),
    "55": ("Midwest", "East North Central"),
    "19": ("Midwest", "West North Central"), "20": ("Midwest", "West North Central"),
    "27": ("Midwest", "West North Central"), "29": ("Midwest", "West North Central"),
    "31": ("Midwest", "West North Central"), "38": ("Midwest", "West North Central"),
    "46": ("Midwest", "West North Central"),
    "10": ("South", "South Atlantic"), "11": ("South", "South Atlantic"),
    "12": ("South", "South Atlantic"), "13": ("South", "South Atlantic"),
    "24": ("South", "South Atlantic"), "37": ("South", "South Atlantic"),
    "45": ("South", "South Atlantic"), "51": ("South", "South Atlantic"),
    "54": ("South", "South Atlantic"),
    "01": ("South", "East South Central"), "21": ("South", "East South Central"),
    "28": ("South", "East South Central"), "47": ("South", "East South Central"),
    "05": ("South", "West South Central"), "22": ("South", "West South Central"),
    "40": ("South", "West South Central"), "48": ("South", "West South Central"),
    "04": ("West", "Mountain"), "08": ("West", "Mountain"), "16": ("West", "Mountain"),
    "30": ("West", "Mountain"), "32": ("West", "Mountain"), "35": ("West", "Mountain"),
    "49": ("West", "Mountain"), "56": ("West", "Mountain"),
    "06": ("West", "Pacific"), "41": ("West", "Pacific"), "53": ("West", "Pacific"),
}

VAR_RE = re.compile(r"^([A-Z]\d{5})_(\d{3})(E|M|EA|MA)$")

# Hash of this file as loaded, so a build records the code that actually ran even if
# the file is edited mid-run. Line endings are normalized so a Windows (CRLF) checkout
# hashes the same as a Mac/Linux one.
SOURCE_SHA256 = hashlib.sha256(
    Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Download helpers (cached)
# --------------------------------------------------------------------------
def redact(text: str) -> str:
    return re.sub(r"key=[^&\s]+", "key=REDACTED", str(text))


def http_get(url: str, params=None, timeout: int = 180, retries: int = 4):
    err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as e:
            err = e
        else:
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                err = f"HTTP {r.status_code}"
            else:
                raise RuntimeError(f"HTTP {r.status_code} for {redact(r.url)}\n"
                                   f"{redact(r.text[:500])}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed after {retries} tries: {redact(url)} ({redact(err)})")


def get_json_cached(url, params, cache: Path, refresh: bool, attempts: int = 5):
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    # The Census API sometimes redirects a VALID key to invalid_key.html for a
    # single request; retrying after a short wait usually succeeds.
    for attempt in range(attempts):
        r = http_get(url, params)
        if "invalid_key" not in r.url:
            break
        if attempt == attempts - 1:
            raise RuntimeError(
                f"The Census API returned its invalid-key page {attempts} times in a row.\n"
                "If `curl` with your key works, this is the API's intermittent behavior:\n"
                "wait a few minutes and re-run (finished tables are cached), or run\n"
                "without a key for now:  unset CENSUS_API_KEY")
        wait = 2 ** (attempt + 1)
        print(f"  Census API returned its invalid-key page (this happens intermittently "
              f"with valid keys); retrying in {wait}s", flush=True)
        time.sleep(wait)
    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"Non-JSON response from {redact(r.url)}:\n"
                           f"{redact(r.text[:300])}") from None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    time.sleep(0.5)  # be gentle between API calls
    return data


def download_cached(url: str, dest: Path, refresh: bool) -> Path:
    if dest.exists() and not refresh:
        return dest
    r = http_get(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return dest


def read_table_flex(path: Path) -> pd.DataFrame:
    """Read a Census text file whose delimiter, BOM and header case vary."""
    for enc in ("utf-8-sig", "latin-1"):
        for sep in (",", "\t", "|"):
            try:
                d = pd.read_csv(path, sep=sep, dtype=str, encoding=enc)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
            if d.shape[1] > 1:
                d.columns = [c.strip().upper() for c in d.columns]
                return d.apply(lambda s: s.str.strip())
    raise RuntimeError(f"Could not parse {path}")


# --------------------------------------------------------------------------
# ACS pull
# --------------------------------------------------------------------------
def load_meta(table: str, raw: Path, refresh: bool) -> dict:
    """Return {base variable (e.g. B19001_002): label} for a table."""
    data = get_json_cached(f"{ACS_BASE}/groups/{table}.json", None,
                           raw / "acs" / "meta" / f"{table}.json", refresh)
    labels = {}
    for name, info in data.get("variables", {}).items():
        m = VAR_RE.match(name)
        if m and m.group(1) == table and m.group(3) == "E":
            labels[f"{table}_{m.group(2)}"] = info["label"]
    if not labels:
        raise RuntimeError(f"No variables found in metadata for {table}")
    return labels


def load_acs(table: str, state: str, raw: Path, key: str | None, refresh: bool):
    params = {"get": f"group({table})", "for": "tract:*", "in": f"state:{state} county:*"}
    if key:
        params["key"] = key
    rows = get_json_cached(ACS_BASE, params,
                           raw / "acs" / str(ACS_YEAR) / f"{table}_{state}.json", refresh)
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df = df.loc[:, ~df.columns.duplicated()]
    for col, width in (("state", 2), ("county", 3), ("tract", 6)):
        df[col] = df[col].astype(str).str.zfill(width)
    df["GEOID"] = df["state"] + df["county"] + df["tract"]
    return df


def label_path(label: str) -> tuple:
    parts = label.split("!!")
    if parts and parts[0].strip().lower() == "estimate":
        parts = parts[1:]
    return tuple(p.strip().rstrip(":").strip() for p in parts)


def hierarchy(labels: dict):
    """Paths and leaf flags: a variable is a leaf if no other label extends it."""
    paths = {v: label_path(l) for v, l in labels.items()}
    leaf = {v: not any(len(q) > len(p) and q[:len(p)] == p for q in paths.values())
            for v, p in paths.items()}
    return paths, leaf


# --------------------------------------------------------------------------
# Cleaning and rates
# --------------------------------------------------------------------------
class Stats:
    """Counts of each code by table, with the annotations seen next to them."""

    def __init__(self):
        self.counts = Counter()
        self.annotations = defaultdict(Counter)

    def add(self, table, what, mask, ann):
        n = int(mask.sum())
        if n:
            self.counts[(table, what)] += n
            if ann is not None:
                vals = ann[mask].fillna("<null>").astype(str)
                self.annotations[(table, what)].update(vals.value_counts().to_dict())


def clean_var(df, v, table, stats: Stats):
    """Apply the inventory A1 rules to one variable. Returns est, se, coded, EA."""
    E = pd.to_numeric(df[v + "E"], errors="coerce").astype(float)
    M = pd.to_numeric(df[v + "M"], errors="coerce").astype(float)
    EA = df[v + "EA"] if v + "EA" in df.columns else None
    MA = df[v + "MA"] if v + "MA" in df.columns else None

    e_code = E.isin(EST_CODES) | (E < 0)  # no real estimate here is negative
    m_ctrl = M == MOE_CONTROLLED
    m_few = M == MOE_TOO_FEW
    m_open = M == MOE_OPEN_ENDED
    m_other = M.isin(MOE_OTHER)
    m_unexpected = (M < 0) & ~(m_ctrl | m_few | m_open | m_other)

    est = E.copy()
    se = M / Z90
    se[m_ctrl] = 0.0
    se[m_few | m_open | m_other | m_unexpected | M.isna()] = np.nan
    est[e_code | m_few] = np.nan
    se[e_code | m_few] = np.nan
    coded = m_open & ~e_code

    for code in sorted(E[e_code].dropna().unique()):
        stats.add(table, f"estimate {int(code)}", E == code, EA)
    stats.add(table, "MOE -555555555 (SE set to 0)", m_ctrl & ~e_code, MA)
    stats.add(table, "MOE -222222222 (estimate masked)", m_few & ~e_code, MA)
    stats.add(table, "MOE -333333333 (coded median kept)", coded, EA)
    stats.add(table, "MOE other code, estimate present (SE unknown)", m_other & ~e_code, MA)
    stats.add(table, "MOE unexpected negative (SE unknown)", m_unexpected & ~e_code, MA)
    return est, se, coded, EA


def proportion(x, se_x, y, se_y):
    """Census proportion formula; ratio formula when the radicand is negative."""
    x, se_x, y, se_y = (np.asarray(a, dtype=float) for a in (x, se_x, y, se_y))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(y > 0, x / y, np.nan)
        rad = se_x ** 2 - p ** 2 * se_y ** 2
        alt = se_x ** 2 + p ** 2 * se_y ** 2
        se = np.where(rad >= 0, np.sqrt(np.where(rad >= 0, rad, 0)), np.sqrt(alt)) / y
        se = np.where((y > 0) & ~np.isnan(p), se, np.nan)
    return p, se


def clean_label(label: str) -> str:
    return " > ".join(label_path(label))


# --------------------------------------------------------------------------
# Reference files
# --------------------------------------------------------------------------
def geoid_from(d, st="STATEFP", co="COUNTYFP", tr="TRACTCE"):
    return d[st].str.zfill(2) + d[co].str.zfill(3) + d[tr].str.zfill(6)


def load_cenpop(state, raw, refresh):
    url = CENPOP_URL.format(state=state)
    d = read_table_flex(download_cached(url, raw / "ref" / url.rsplit("/", 1)[1], refresh))
    out = pd.DataFrame({
        "cenpop_pop2020": pd.to_numeric(d["POPULATION"], errors="coerce"),
        "cenpop_lat": pd.to_numeric(d["LATITUDE"], errors="coerce"),
        "cenpop_lon": pd.to_numeric(d["LONGITUDE"], errors="coerce"),
    })
    out.index = geoid_from(d)
    return out


def load_puma(state, raw, refresh):
    d = read_table_flex(download_cached(PUMA_URL, raw / "ref" / PUMA_URL.rsplit("/", 1)[1],
                                        refresh))
    d = d[d["STATEFP"].str.zfill(2) == state]
    out = pd.DataFrame({"puma_id": d["STATEFP"].str.zfill(2) + d["PUMA5CE"].str.zfill(5)})
    out.index = geoid_from(d)
    return out


def load_gazetteer(state, raw, refresh):
    errors = []
    for template in GAZ_URLS:
        url = template.format(state=state)
        try:
            path = download_cached(url, raw / "ref" / url.rsplit("/", 1)[1], refresh)
        except RuntimeError as e:
            errors.append(str(e).splitlines()[0])
            continue
        d = read_table_flex(path)
        d = d[d["GEOID"].str[:2] == state]
        if len(d):
            out = pd.DataFrame({
                "aland_m2": pd.to_numeric(d["ALAND"], errors="coerce"),
                "awater_m2": pd.to_numeric(d["AWATER"], errors="coerce"),
                "gaz_lat": pd.to_numeric(d["INTPTLAT"], errors="coerce"),
                "gaz_lon": pd.to_numeric(d["INTPTLONG"], errors="coerce"),
            })
            out.index = d["GEOID"].str.zfill(11)
            return out, url
        errors.append(f"{url}: no rows for state {state}")
    raise RuntimeError("Gazetteer download failed:\n  " + "\n  ".join(errors))


def ct_remap(frame, raw, refresh, name, report):
    """Connecticut: map 2020-vintage GEOIDs (counties 001-015) to 2022 codes."""
    old = frame.index.str[2:5].isin([f"{c:03d}" for c in range(1, 16)])
    if not old.any():
        report.append(f"  {name}: already on 2022 Connecticut codes")
        return frame
    d = read_table_flex(download_cached(CT_XWALK_URL, raw / "ref" / "ct_2022tractcrosswalk.csv",
                                        refresh))
    mapping = dict(zip(d["TRACT_FIPS_2020"].str.zfill(11), d["TRACT_FIPS_2022"].str.zfill(11)))
    frame = frame.copy()
    frame.index = frame.index.map(lambda g: mapping.get(g, g))
    report.append(f"  {name}: remapped {int(old.sum())} Connecticut GEOIDs to 2022 codes")
    return frame


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def first_n(items, n=10):
    items = sorted(items)
    return ", ".join(items[:n]) + (" ..." if len(items) > n else "")


def build_settings(args) -> dict:
    """Everything that changes what run_state() writes for a state.

    Stored in slice_summary_<state>.json, so acs_national.py can tell an
    up-to-date state from a stale one instead of trusting that the files exist.
    The source hash means any edit to this file (TABLES families, cleaning
    rules, even a comment) marks every state stale; rebuilding is cheap because
    downloads are cached. Not covered: the downloaded data itself (use --refresh)
    and library versions (rebuild with --rebuild after upgrading pandas or numpy).
    Never includes the API key.
    """
    return {
        "acs_year": ACS_YEAR,
        "min_pop": float(args.min_pop),
        "keep_98xx": bool(args.keep_98xx),
        "format": "csv.gz" if getattr(args, "csv", False) else "parquet",
        "tables": {t: list(TABLES[t]) for t in sorted(args.tables)},  # table -> [kind, family]
        "acs_slice_sha256": SOURCE_SHA256,
    }


def settings_id(settings: dict) -> str:
    """Short, stable ID for a settings record (printed by acs_national.py and in BUILD_INFO.txt)."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def build_parser(description=__doc__):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(REPO_ROOT / "data/raw"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data/processed/ACS"))
    ap.add_argument("--key", default=os.environ.get("CENSUS_API_KEY"))
    ap.add_argument("--min-pop", type=float, default=50,
                    help="exclusion threshold on ACS population (provisional; default 50)")
    ap.add_argument("--keep-98xx", action="store_true",
                    help="do not exclude 98xx special-land-use tracts (default: exclude)")
    ap.add_argument("--tables", default=None, help="comma-separated subset of tables")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download instead of using the cache "
                         "(in acs_national.py, also rebuilds every requested state)")
    return ap


def check_pyarrow():
    try:  # fail now, not after many API calls
        import pyarrow  # noqa: F401
    except ImportError as e:
        sys.exit(f"pyarrow could not be imported ({str(e).splitlines()[0][:120]}).\n"
                 "Install or repair it, or re-run with --csv to write gzipped CSV for now.\n"
                 "Downloaded tables are cached, so a re-run takes seconds.")


def clean_key(key):
    key = (key or "").strip().strip("\"'<>").strip()
    if not key:
        print("Note: no CENSUS_API_KEY set; keyless calls are limited to 500 per day.")
    elif not re.fullmatch(r"[0-9a-fA-F]{40}", key):
        print(f"Warning: the API key has {len(key)} characters; Census keys are normally "
              f"40 hexadecimal characters. Check for a placeholder, quotes or stray text.")
    return key or None


def resolve_tables(arg):
    # dict.fromkeys drops repeats (keeping order): a repeated table would otherwise be
    # processed twice and duplicate its rows in variables.csv
    tables = list(TABLES) if not arg else list(dict.fromkeys(
        t.strip() for t in arg.split(",") if t.strip()))
    unknown = [t for t in tables if t not in TABLES]
    if unknown:
        sys.exit(f"Unknown tables: {unknown}")
    if "B01001" not in tables:
        tables.insert(0, "B01001")  # needed for population
    tables.sort(key=lambda t: t != "B01001")  # B01001 first: it defines the tract set
    return tables


def main():
    ap = build_parser()
    ap.add_argument("--state", default="06", help="2-digit state FIPS (default 06)")
    ap.add_argument("--csv", action="store_true",
                    help="write gzipped CSV instead of parquet (stopgap when pyarrow is broken)")
    # Run on its own, write to a scratch folder: the shared default (data/processed/ACS) holds
    # the national files, and this script's variables.csv would overwrite the national one.
    shared = Path(ap.get_default("out_dir")).resolve()
    ap.set_defaults(out_dir=str(REPO_ROOT / "data/scratch/acs_slice"))
    args = ap.parse_args()
    if Path(args.out_dir).resolve() == shared:
        sys.exit(f"Refusing to write a one-state slice into {shared}: its variables.csv would "
                 "replace the national one. Use the default (data/scratch/acs_slice), another "
                 "--out-dir, or acs_national.py for the national files.")
    if not args.csv:
        check_pyarrow()
    state = args.state.zfill(2)
    if state not in REGIONS:
        sys.exit(f"State {state} is not one of the 48 contiguous states + DC.")
    args.key = clean_key(args.key)
    args.tables = resolve_tables(args.tables)
    run_state(state, args)


def run_state(state, args, quiet=False):
    """Build one state's outputs. args needs: raw_dir, out_dir, key, min_pop,
    keep_98xx, tables (list), refresh, csv. Returns a JSON-ready summary."""
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # The summary is written last. Removing the old one first means that if this run
    # stops partway (error, Ctrl-C), no summary describes the half-written files, and
    # acs_national.py rebuilds the state next time instead of trusting stale settings.
    (out / f"slice_summary_{state}.json").unlink(missing_ok=True)
    tables = args.tables
    log = (lambda *a, **k: None) if quiet else print

    report = [f"ACS slice report: state {state}, ACS {ACS_YEAR - 4}-{ACS_YEAR} 5-year",
              "=" * 72]
    stats = Stats()
    cols, var_rows, leaf_checks, col_problems, subtotal_issues = {}, [], [], [], []
    base_index, tract_sets = None, {}

    # ---- ACS tables -------------------------------------------------------
    for i, table in enumerate(tables, 1):
        kind, family = TABLES[table]
        log(f"[{i}/{len(tables)}] {table} ({kind})", flush=True)
        labels = load_meta(table, raw, args.refresh)
        df = load_acs(table, state, raw, args.key, args.refresh)
        if df["GEOID"].duplicated().any():
            raise RuntimeError(f"{table}: duplicate GEOIDs in API response")
        df = df.set_index("GEOID")
        tract_sets[table] = set(df.index)
        if base_index is None:
            base_index = df.index.sort_values()
        df = df.reindex(base_index)

        # Check 2: four columns per variable
        missing = [v + s for v in labels for s in ("E", "M", "EA", "MA") if v + s not in df.columns]
        bases_in_data = {VAR_RE.match(c).group(1) + "_" + VAR_RE.match(c).group(2)
                         for c in df.columns if VAR_RE.match(c)}
        extra = sorted(bases_in_data - set(labels))
        if missing or extra:
            col_problems.append(f"  {table}: missing {missing[:8]}{' ...' if len(missing) > 8 else ''}"
                                f"; in data but not metadata: {extra[:8]}")

        paths, leaf = hierarchy(labels)
        if kind == "composition":
            total_v = min(paths, key=lambda v: (len(paths[v]), v))
            if not total_v.endswith("_001"):
                col_problems.append(f"  {table}: total detected as {total_v}, expected _001")
            Y, SE_Y, _, _ = clean_var(df, total_v, table, stats)
            cols[total_v], cols[total_v + "_se"] = Y.values, SE_Y.values
            var_rows.append(dict(variable_id=total_v, table=table, family=family, kind="count",
                                 label=clean_label(labels[total_v]), transform="none",
                                 denominator="", is_leaf=False, is_target=False,
                                 is_headline=False))
            leaf_rates, n_over_one = [], 0
            for v in sorted(labels):
                if v == total_v:
                    continue
                X, SE_X, _, _ = clean_var(df, v, table, stats)
                p, se_p = proportion(X, SE_X, Y, SE_Y)
                cols[v], cols[v + "_se"] = p, se_p
                n_over_one += int(np.nansum(p > 1 + 1e-9))
                var_rows.append(dict(variable_id=v, table=table, family=family, kind="rate",
                                     label=clean_label(labels[v]), transform="rate",
                                     denominator=total_v, is_leaf=leaf[v], is_target=leaf[v],
                                     is_headline=False))
                if leaf[v]:
                    leaf_rates.append(p)
            s = np.column_stack(leaf_rates) if leaf_rates else np.empty((len(base_index), 0))
            complete = ~np.isnan(s).any(axis=1) if s.shape[1] else np.zeros(len(s), bool)
            dev = np.abs(s[complete].sum(axis=1) - 1) if complete.any() else np.array([])
            leaf_checks.append((table, len(leaf_rates), int(complete.sum()),
                                float(dev.max()) if dev.size else float("nan"), n_over_one))
            # Subtotal check: every parent should equal the sum of its direct children.
            # Pinpoints where a table fails to add up (leaf-sum only says that it does).
            y = np.asarray(Y, dtype=float)
            for v in sorted(labels):
                if leaf[v]:
                    continue
                kids = [u for u in labels if len(paths[u]) == len(paths[v]) + 1
                        and paths[u][:len(paths[v])] == paths[v]]
                if not kids:
                    continue
                parent = np.where(y > 0, 1.0, np.nan) if v == total_v else np.asarray(cols[v])
                ksum = np.column_stack([cols[u] for u in kids])
                ok = ~np.isnan(ksum).any(axis=1) & ~np.isnan(parent) & (y > 0)
                d = np.abs(parent[ok] - ksum[ok].sum(axis=1))
                bad = d > 1e-9
                if bad.any():
                    people = d * y[ok]
                    subtotal_issues.append((table, v, clean_label(labels[v]), len(kids),
                                            int(bad.sum()), int(ok.sum()),
                                            float(people[bad].max()), float(np.median(people[bad]))))
        else:  # median or flag: single estimates, not rates
            for v in sorted(labels):
                est, se, coded, EA = clean_var(df, v, table, stats)
                cols[v], cols[v + "_se"] = est.values, se.values
                if kind == "median":
                    ea = (EA if EA is not None else pd.Series("", index=df.index))
                    ea = ea.fillna("").astype(str).str.strip()
                    direction = pd.Series(pd.NA, index=df.index, dtype="string")
                    direction[coded & ea.str.endswith("+")] = "top"
                    direction[coded & ea.str.endswith("-")] = "bottom"
                    cols[v + "_coded"] = coded.values
                    cols[v + "_coded_dir"] = direction.values
                var_rows.append(dict(variable_id=v, table=table, family=family,
                                     kind="median" if kind == "median" else "count",
                                     label=clean_label(labels[v]),
                                     transform="log" if kind == "median" else "none",
                                     denominator="", is_leaf=True,
                                     is_target=(kind == "median"), is_headline=False))

    # ---- Reference files --------------------------------------------------
    log("Reference files: Centers of Population, PUMA, Gazetteer", flush=True)
    cen = load_cenpop(state, raw, args.refresh)
    puma = load_puma(state, raw, args.refresh)
    gaz, gaz_url = load_gazetteer(state, raw, args.refresh)
    ct_notes = []
    if state == "09":
        cen = ct_remap(cen, raw, args.refresh, "Centers of Population", ct_notes)
        puma = ct_remap(puma, raw, args.refresh, "PUMA relationship", ct_notes)
        gaz = ct_remap(gaz, raw, args.refresh, "Gazetteer", ct_notes)

    # ---- Tract frame ------------------------------------------------------
    acs = pd.DataFrame(cols, index=base_index)
    tr = pd.DataFrame(index=base_index)
    tr["state_fips"] = base_index.str[:2]
    tr["county_fips"] = base_index.str[2:5]
    tr["tract_code"] = base_index.str[5:]
    tr["region"], tr["division"] = REGIONS[state]
    tr = tr.join(cen).join(puma).join(gaz)

    use_cen = (tr["cenpop_pop2020"] > 0) & tr["cenpop_lat"].notna()
    use_gaz = ~use_cen & tr["gaz_lat"].notna()
    tr["lat"] = np.where(use_cen, tr["cenpop_lat"], np.where(use_gaz, tr["gaz_lat"], np.nan))
    tr["lon"] = np.where(use_cen, tr["cenpop_lon"], np.where(use_gaz, tr["gaz_lon"], np.nan))
    tr["point_source"] = np.where(use_cen, "cenpop2020", np.where(use_gaz, "gaz_intpt", "none"))

    pop, pop_se = acs["B01001_001"], acs["B01001_001_se"]
    tr["population"], tr["population_se"] = pop, pop_se
    area_km2 = tr["aland_m2"] / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        tr["pop_density"] = np.where(area_km2 > 0, pop / area_km2, np.nan)
        tr["pop_density_se"] = np.where(area_km2 > 0, pop_se / area_km2, np.nan)
    if "B26001_001" in acs:
        p, se = proportion(acs["B26001_001"], acs["B26001_001_se"], pop, pop_se)
        tr["gq_share"], tr["gq_share_se"] = p, se
        var_rows.append(dict(variable_id="gq_share", table="derived", family="none",
                             kind="derived", label="Group-quarters population / total population",
                             transform="rate", denominator="B01001_001", is_leaf=True,
                             is_target=False, is_headline=False))
    var_rows.append(dict(variable_id="pop_density", table="derived", family="housing",
                         kind="derived",
                         label="Population per km2 of land (ACS population / Gazetteer land area)",
                         transform="log", denominator="aland_m2", is_leaf=True, is_target=True,
                         is_headline=False))

    tr["flag_special_land_use"] = tr["tract_code"].str.startswith("98")
    tr["flag_water_code"] = tr["tract_code"].str.startswith("99")
    tr["flag_no_gazetteer"] = tr["aland_m2"].isna()
    tr["flag_zero_land"] = tr["aland_m2"] == 0
    tr["flag_low_pop"] = ~(pop >= args.min_pop)  # NaN population counts as low
    tr["flag_ct"] = state == "09"
    # Two versions are written: all tracts (flags included) and filtered
    # (rows with exclude == True removed). The threshold is provisional.
    rules = {"zero_land": tr["flag_zero_land"],
             f"pop_below_{int(args.min_pop)}": tr["flag_low_pop"]}
    if not args.keep_98xx:
        rules["special_land_use_98xx"] = tr["flag_special_land_use"]
    hits = pd.DataFrame(rules)
    tr["exclude"] = hits.any(axis=1)
    # every rule that applies, joined with "+", e.g. "pop_below_50+special_land_use_98xx"
    tr["exclude_reason"] = hits.apply(lambda r: "+".join(k for k, v in r.items() if v), axis=1)

    final = pd.concat([tr, acs], axis=1)
    final.index.name = "GEOID"
    final = final.reset_index()
    ext = "csv.gz" if args.csv else "parquet"
    all_path = out / f"acs_tracts_all_{state}.{ext}"
    filtered_path = out / f"acs_tracts_filtered_{state}.{ext}"
    filtered = final[~final["exclude"]].reset_index(drop=True)
    for frame, path in ((final, all_path), (filtered, filtered_path)):
        if args.csv:  # read back with dtype={"GEOID": str, ...} to keep leading zeros
            frame.to_csv(path, index=False)
        else:
            frame.to_parquet(path, index=False)

    variables = pd.DataFrame(var_rows)[["variable_id", "table", "family", "kind", "label",
                                        "transform", "denominator", "is_leaf", "is_target",
                                        "is_headline"]]
    var_path = out / "variables.csv"
    variables.to_csv(var_path, index=False)

    # ---- Report -----------------------------------------------------------
    acs_set = tract_sets["B01001"]
    sets = {"ACS (B01001)": acs_set, "Centers of Population": set(cen.index),
            "PUMA relationship": set(puma.index), "Gazetteer": set(gaz.index)}
    report += ["", "CHECK 1. Tract counts"]
    for name, s in sets.items():
        report.append(f"  {name:<24} {len(s):>6}")
    if state == "06":
        report.append("  (California: expect about 9,100 in each)")
    all_equal = len({frozenset(s) for s in sets.values()}) == 1
    report.append(f"  Identical GEOID sets: {'YES' if all_equal else 'NO'}")
    for name, s in list(sets.items())[1:]:
        a, b = acs_set - s, s - acs_set
        if a:
            report.append(f"  In ACS, not in {name}: {len(a)} [{first_n(a)}]")
        if b:
            report.append(f"  In {name}, not in ACS: {len(b)} [{first_n(b)}]")
    other_tables = [t for t in tables if tract_sets[t] != acs_set]
    report.append(f"  ACS tables with a different tract set from B01001: {other_tables or 'none'}")
    report += ct_notes

    report += ["", "CHECK 2. Columns per table (E, M, EA, MA for every variable)"]
    report += col_problems or ["  OK: every variable in every table has E, M, EA and MA"]

    report += ["", "Codes in place of values (count; most common annotations)"]
    if stats.counts:
        for (table, what), n in sorted(stats.counts.items()):
            ann = ", ".join(f"{a!r}:{c}" for a, c in stats.annotations[(table, what)].most_common(3))
            report.append(f"  {table} {what}: {n}  [{ann}]")
    else:
        report.append("  none")

    report += ["", "Leaf-sum check (leaf rates should sum to 1 where all leaves are present)",
               f"  {'table':<8}{'leaves':>7}{'tracts':>8}{'max |sum-1|':>13}{'rates>1':>9}"]
    for table, nl, nc, dev, n1 in leaf_checks:
        warn = "  <-- see subtotal check" if (dev == dev and dev > 1e-6) or n1 else ""
        report.append(f"  {table:<8}{nl:>7}{nc:>8}{dev:>13.2e}{n1:>9}{warn}")

    report += ["", "Subtotal check (every parent should equal the sum of its direct children)"]
    if subtotal_issues:
        for table, v, lab, nk, nb, no, mx, med in subtotal_issues:
            report.append(f"  {v} [{lab}] vs its {nk} children: {nb} of {no} tracts differ; "
                          f"difference up to {mx:.0f} people (median {med:.0f})")
    else:
        report.append("  OK: every parent equals the sum of its children")

    report += ["", "Coded medians (kept, flagged)"]
    for t in [t for t in tables if TABLES[t][0] == "median"]:
        v = f"{t}_001"
        if v + "_coded_dir" in final:
            vc = final[v + "_coded_dir"].value_counts().to_dict()
            report.append(f"  {v}: top {vc.get('top', 0)}, bottom {vc.get('bottom', 0)}, "
                          f"coded without +/- annotation "
                          f"{int(final[v + '_coded'].sum()) - sum(vc.values())}")

    rule_text = f"zero land area, ACS population < {int(args.min_pop)}" + (
        "" if args.keep_98xx else ", or 98xx special-land-use code")
    report += ["", f"Exclusion rule (provisional): {rule_text}"]
    for reason, n in final["exclude_reason"].replace("", "not excluded").value_counts().items():
        report.append(f"  {reason}: {n}")
    sp = final["flag_special_land_use"]
    big = sp & (final["population"] >= args.min_pop)
    report.append(f"  98xx tracts: {int(sp.sum())} ({int(big.sum())} with population >= "
                  f"{int(args.min_pop)}, holding {int(final.loc[big, 'population'].sum())} "
                  f"people){'; kept (--keep-98xx)' if args.keep_98xx else '; all excluded'}")
    report.append(f"  99xx water codes: {int(final['flag_water_code'].sum())}; "
                  f"missing from Gazetteer: {int(final['flag_no_gazetteer'].sum())}")

    report += ["", "Tract points"]
    for src, n in final["point_source"].value_counts().items():
        report.append(f"  {src}: {n}")
    lat_lo, lat_hi, lon_lo, lon_hi = CONUS_BOX
    bad = final["lat"].notna() & ~(final["lat"].between(lat_lo, lat_hi) &
                                   final["lon"].between(lon_lo, lon_hi))
    report.append(f"  Points outside the contiguous-US box: {int(bad.sum())} "
                  f"(nonzero means swapped or broken coordinates)")
    kept = filtered
    report.append(f"  Filtered-version tracts without a point: "
                  f"{int((kept['point_source'] == 'none').sum())}")

    targets = variables.loc[variables["is_target"], "variable_id"]
    miss = {v: float(kept[v].isna().mean()) for v in targets if v in kept}
    worst = sorted(miss.items(), key=lambda kv: -kv[1])[:10]
    report += ["", f"Missingness in the filtered version (top 10 of {len(miss)} targets)"]
    report += [f"  {v}: {m:.1%}" for v, m in worst]

    report += ["", "Outputs",
               f"  {all_path}  ({len(final)} rows, {final.shape[1]} columns)",
               f"  {filtered_path}  ({len(filtered)} rows; {len(final) - len(filtered)} excluded)",
               f"  {var_path}  ({len(variables)} variables, "
               f"{int(variables['is_target'].sum())} targets)",
               f"  Gazetteer source: {gaz_url}"]
    text = "\n".join(report)
    (out / f"slice_report_{state}.txt").write_text(text + "\n")
    log("\n" + text)

    medians = [f"{t}_001" for t in tables if TABLES[t][0] == "median"]
    summary = {
        "state": state,
        "n_tracts": len(final), "n_filtered": len(filtered),
        "counts": {name: len(s) for name, s in sets.items()},
        "identical_sets": bool(all_equal),
        "set_diffs": {name: {"acs_only": sorted(acs_set - s)[:20],
                             "other_only": sorted(s - acs_set)[:20],
                             "n_acs_only": len(acs_set - s), "n_other_only": len(s - acs_set)}
                      for name, s in list(sets.items())[1:]},
        "tables_with_different_tracts": other_tables,
        "col_problems": col_problems,
        "codes": {f"{t} | {w}": int(n) for (t, w), n in stats.counts.items()},
        "leaf_checks": [{"table": t, "leaves": nl, "tracts": nc,
                         "max_dev": (None if dev != dev else dev), "rates_over_one": n1}
                        for t, nl, nc, dev, n1 in leaf_checks],
        "subtotal_issues": [{"table": t, "variable": v, "label": lab, "children": nk,
                             "tracts_differ": nb, "tracts_checked": no,
                             "max_people": mx, "median_people": md}
                            for t, v, lab, nk, nb, no, mx, md in subtotal_issues],
        "coded": {v: {"top": int((filtered[v + "_coded_dir"] == "top").sum()),
                      "bottom": int((filtered[v + "_coded_dir"] == "bottom").sum()),
                      "with_value": int(filtered[v].notna().sum())}
                  for v in medians if v + "_coded_dir" in filtered},
        "exclusions": {k: int(n) for k, n in
                       final["exclude_reason"].replace("", "not excluded").value_counts().items()},
        "n_98xx": int(sp.sum()), "n_98xx_populated": int(big.sum()),
        "people_98xx_populated": int(final.loc[big, "population"].sum()),
        "point_sources": {k: int(n) for k, n in final["point_source"].value_counts().items()},
        "points_outside_box": int(bad.sum()),
        "filtered_without_point": int((kept["point_source"] == "none").sum()),
        "ct_notes": ct_notes,
        "settings": build_settings(args),
        "variables_sha256": hashlib.sha256(var_path.read_bytes()).hexdigest(),
        "outputs": {"all": str(all_path), "filtered": str(filtered_path),
                    "variables": str(var_path)},
    }
    (out / f"slice_summary_{state}.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
