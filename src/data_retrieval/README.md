# ACS data pipeline

Setup (pip only; conda's pyarrow build is currently broken):

    conda create -n cs230 python=3.12
    conda activate cs230
    python -m pip install -r requirements.txt   # from the repo root

Build the national tract files (first run ~30–90 min; later runs use the cache):

    export CENSUS_API_KEY=your_key   # free: api.census.gov/data/key_signup.html
    cd src/data_retrieval
    python acs_national.py

Outputs go to `data/processed/ACS/` (not in Git; shared on S3, see [`data/README.md`](../../data/README.md)):
`acs_tracts_all.parquet`, `acs_tracts_filtered.parquet`, `variables.csv`,
`national_report.txt`, `BUILD_INFO.txt` (build date, settings ID and states combined, so
anyone opening the folder knows how it was built without digging into git history).

Run order:
1. `acs_national.py` — pulls and combines the ACS data (above).
2. `tract_points.py` — reads `processed/ACS/acs_tracts_all.parquet`, writes
   `processed/ACS/tract_points.csv` (GEOID, lat, lon, point_source, exclude) for the
   MIND cache.
3. `build_mind_cache.py` — runs every tract point through the pretrained MIND
   coordinate encoder, writes `processed/mind_embeddings/mind_cache.npz` (GEOID +
   float16 3072-d embedding per tract). Downloads the MIND weights from Hugging Face
   automatically if they're not already in `data/mind_weights/`.
4. (optional) `check_cb_tracts.py` — validates the cartographic boundary file joins
   to the tract files. First download it into `data/raw/ref/` from
   www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_tract_500k.zip
5. `select_variables.py` — see Headline-variable selection, below.

`acs_slice.py` is the one-state engine `acs_national.py` calls. Run on its own (for a
quick test of one state), it writes to `data/scratch/acs_slice/` and refuses
`data/processed/ACS/`, so it can't replace the national `variables.csv`.

Helpers:
- `tract_geo.py`: tract lookups. `--summary` (counts and features), `--point LAT,LON`
  (which tract contains a point), `--geoid` (one tract's data, its representative
  point, and its nearest and adjacent tracts). Needs the A6 file in `data/raw/ref/`.

## Rebuilding

Rebuilding after a settings change (families in `TABLES`, `--min-pop`, `--keep-98xx`,
or any edit to `acs_slice.py`, even a comment) is the same command. A state is reused
only if its last build finished and used the current settings; every other state is
rebuilt, reusing the download cache, with the reason printed. Preview first with
`python acs_national.py --check` (writes nothing). `--rebuild` rebuilds every requested
state; `--refresh` re-downloads and rebuilds them. The settings record doesn't cover
library versions, so use `--rebuild` after upgrading pandas or numpy.

`BUILD_INFO.txt` records the settings ID every state was checked against and which
states were combined. It is written last, so if it's missing, the national files come
from a build that didn't finish.

Subset runs: a run with fewer than all 49 states (`--states`) or all the tables in
`TABLES` (`--tables`) builds per-state files only and leaves the national files
unchanged. So the national files in `data/processed/ACS/` (which `tract_points.py`,
`select_variables.py`, `tract_geo.py` and `check_cb_tracts.py` read) only ever come from a
complete build. States rebuilt in a subset run reach the national files on the next full
run, which reuses every up-to-date state. A table subset rewrites each requested state's
files with only those tables, so the next full run rebuilds them; use a scratch
`--out-dir` for quick table tests. To test the combine step on a subset, add
`--combine-subset` with a scratch `--out-dir`; it is refused in the shared folder.

Cautions:
- Every build that writes the national files resets `is_headline` in `variables.csv`;
  rerun `select_variables.py --write-variables` afterward (the script warns when this
  happens).
- After a rebuild, rerun `tract_points.py` (its `exclude` column comes from the tract
  file), `build_mind_cache.py` (for any newly-included tracts) and
  `select_variables.py`, then re-upload `data/processed/` to S3.

Tests: `python test_rebuild_check.py` runs these rebuild rules end to end on a small
synthetic Census cache in a temporary folder (offline, about a minute, never touches
`data/`). Run it after editing `acs_national.py` or the settings logic in `acs_slice.py`.

## Headline-variable selection (U1)

`select_variables.py` applies the U1 rules to the non-test states and writes
`data/processed/selection/` (`candidates.csv`, `headline_variables.csv`,
`selection_report.txt`). Requires `scipy`.

    # final run, after test states and families are locked and the files rebuilt
    python select_variables.py --test-states <FIPS list or file> --write-variables

    # code test only: results go to data/processed/selection_dryrun/ and must not be used
    python select_variables.py --dry-run --only-states 06,48 --test-states 48

Rules, in order (all are command-line options): missingness <= 5%; reliability
>= 0.7; within-family clustering at |Spearman rho| >= 0.8, keeping the most reliable;
Moran's I with 8 nearest neighbors, tertiles over survivors; 7 picks per family,
round-robin across tertiles, at most 2 per table, never a subtotal with one of its
own cells. Ties break by variable ID, so reruns give identical results. The reasons
for each choice are in U1 of the unaddressed-decisions notes.

