# ACS data pipeline

Setup (pip only; conda's pyarrow build is currently broken):

    conda create -n cs230 python=3.12
    conda activate cs230
    python -m pip install -r requirements.txt   # from the repo root

Build the national tract files (first run ~30–90 min; later runs use the cache):

    export CENSUS_API_KEY=your_key   # free: api.census.gov/data/key_signup.html
    cd src/data_retreival
    python acs_national.py

Outputs go to `data/processed/` (not in Git; shared on Drive):
`acs_tracts_all.parquet`, `acs_tracts_filtered.parquet`, `variables.csv`,
`national_report.txt`.

Helpers:
- `tract_points.py`: writes `tract_points.csv` (GEOID, lat, lon) for the MIND cache.
- `check_cb_tracts.py`: checks the cartographic boundary file joins to the tract files.
  First download it into `data/raw/ref/` from
  www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_tract_500k.zip