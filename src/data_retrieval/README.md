# ACS data pipeline

Setup (pip only; conda's pyarrow build is currently broken):

    conda create -n cs230 python=3.12
    conda activate cs230
    python -m pip install -r requirements.txt   # from the repo root

Build the national tract files (first run ~30–90 min; later runs use the cache):

    export CENSUS_API_KEY=your_key   # free: api.census.gov/data/key_signup.html
    cd src/data_retrieval
    python acs_national.py

Outputs go to `data/processed/` (not in Git; shared on Drive):
`acs_tracts_all.parquet`, `acs_tracts_filtered.parquet`, `variables.csv`,
`national_report.txt`.

Helpers:
- `tract_points.py`: writes `tract_points.csv` (GEOID, lat, lon) for the MIND cache.
- `check_cb_tracts.py`: checks the cartographic boundary file joins to the tract files.
  First download it into `data/raw/ref/` from
  www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_tract_500k.zip

- `tract_geo.py`: tract lookups. `--summary` (counts and features), `--point LAT,LON`
  (which tract contains a point), `--geoid` (one tract's data, its representative
  point, and its nearest and adjacent tracts). Needs the A6 file in `data/raw/ref/`.



## Headline-variable selection (U1)

`select_variables.py` applies the U1 rules to the non-test states and writes
`data/selection/` (`candidates.csv`, `headline_variables.csv`, `selection_report.txt`).
Requires `scipy`.

    # final run, after test states and families are locked and the files rebuilt
    python select_variables.py --test-states <FIPS list or file> --write-variables

    # code test only: results go to data/selection_dryrun/ and must not be used
    python select_variables.py --dry-run --only-states 06,48 --test-states 48

Rules, in order (all are command-line options): missingness <= 5%; reliability
>= 0.7; within-family clustering at |Spearman rho| >= 0.8, keeping the most reliable;
Moran's I with 8 nearest neighbors, tertiles over survivors; 7 picks per family,
round-robin across tertiles, at most 2 per table, never a subtotal with one of its
own cells. Ties break by variable ID, so reruns give identical results. The reasons
for each choice are in U1 of the unaddressed-decisions notes.

