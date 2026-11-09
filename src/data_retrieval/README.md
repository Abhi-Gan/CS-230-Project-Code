# ACS data pipeline

## Setup

Pip only; conda's pyarrow build is currently broken:

```bash
conda create -n cs230 python=3.12
conda activate cs230
python -m pip install -r requirements.txt   # from the repo root
```

## Pipeline (run in this order)

1. **`acs_national.py`** — pulls and combines the ACS data (first run ~30-90 min;
   later runs use the cache). Needs a free Census API key:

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
3. `build_mind_cache.py` — runs every point in `tract_points.csv` through MIND and
   writes `processed/mind_embeddings/mind_cache.npz`; see MIND embedding cache, below.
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
  file) and `select_variables.py`, then re-upload `data/processed/` to S3. The MIND
  cache needs rebuilding only if tract points moved: a rebuild for families or exclusion
  settings doesn't move them (points come from the Census reference files), and
  `check_mind_cache.py` compares the cache's stored coordinates with `tract_points.csv`.

Tests: `python test_rebuild_check.py` runs these rebuild rules end to end on a small
synthetic Census cache in a temporary folder (offline, about a minute, never touches
`data/`). Run it after editing `acs_national.py` or the settings logic in `acs_slice.py`.

## MIND embedding cache (C3)

    python build_mind_cache.py --limit 1000      # timed test; always a dry run
    python build_mind_cache.py                   # full build, about 84k tracts
    python check_mind_cache.py                   # validate a cache (the build runs this)
    python build_mind_cache.py --spot-check 2000 # compare a cache with MIND re-run

The cache holds each tract's 3072-d embedding (float16 by default; `--dtype float32` if
the rounding check fails), its GEOID and coordinates, and a manifest recording the
points file, weight hashes and versions. A new cache replaces the old one only after it
passes `check_mind_cache.py`'s checks: structure, unique GEOIDs, coverage of every tract
point and filtered tract, coordinates unchanged since the build, no NaN/inf, float16
rounding below fixed limits, and spatial alignment of rows. A failing cache is kept as
`mind_cache.failed.npz` and the old one is untouched. `--limit` and `--dry-run` builds go
to `processed/mind_embeddings_dryrun/` and can't be written into the real folder.

`check_mind_cache.py` cannot tell whether MIND got `[lat, lon]` or `[lon, lat]`, since
either gives smooth embeddings; `--spot-check` can, by re-embedding a sample of tracts
with MIND in float32 and comparing. A value counts as off only if it differs by more than
1% of its dimension's spread across the sample: real mismatches differ by about a whole
spread, while float32 arithmetic differs slightly between machines (about 1e-5), which
for values near zero exceeds a float16 step. Run the spot check once on any cache built before
this version (it records neither its coordinates nor its exact float16 rounding), and
after any change of weights.

Both reports (`mind_cache_check.txt`, `mind_cache_spotcheck.txt`) record the SHA-256
of the cache they checked. The training loader (`src/modeling/data.py`) refuses a cache
whose current report says FAIL, and ignores, with a warning, a report written for a
different file (e.g. after downloading a new cache without its reports). A
successful build removes the old spot-check report, which described the old cache.

Tests: `python test_mind_cache.py` checks both scripts end to end with a small stand-in
model that has MIND's interface (offline, about a minute; needs `onnx` for the stand-in,
which isn't in `requirements.txt`, and skips the build tests without it).

## Headline-variable selection (U1)

`select_variables.py` applies the U1 rules to the non-test states and writes
`data/processed/selection/` (`candidates.csv`, `headline_variables.csv`,
`selection_report.txt`). Requires `scipy`.

```bash
# final run, after test states and families are locked and the files rebuilt
python select_variables.py --test-states <FIPS list or file> --write-variables

# code test only: results go to data/processed/selection_dryrun/ and must not be used
python select_variables.py --dry-run --only-states 06,48 --test-states 48
```

Rules, in order (all are command-line options): missingness <= 5%; reliability
>= 0.7; within-family clustering at |Spearman rho| >= 0.8, keeping the most reliable;
Moran's I with 8 nearest neighbors, tertiles over survivors; 7 picks per family,
round-robin across tertiles, at most 2 per table, never a subtotal with one of its
own cells. Ties break by variable ID, so reruns give identical results. The reasons
for each choice are in U1 of the unaddressed-decisions notes.

## Train/validation/test splits (U3, U4)

`build_splits.py` builds three nested splits -- see issue #4 for the full reasoning:
locked test states (D9's headline result), held-out PUMAs + a buffer within the
non-test states (U4's in-distribution result), and state-grouped CV folds over
whatever training tracts are left (U3, used for tuning). Writes
`data/processed/splits/` (`splits.parquet`, `test_states.txt`, `split_report.txt`).

```bash
# quick check first
python build_splits.py --dry-run

# against the small subset (see "Small subset for fast iteration" below)
python build_splits.py --filtered-parquet data/processed-small/ACS/acs_tracts_filtered.parquet \
    --all-parquet data/processed-small/ACS/acs_tracts_all.parquet \
    --out-dir data/processed-small/splits

# full run, once the real test-state list (#16) is locked
python build_splits.py --test-states <FIPS list or file> --n-test-states 0
```

`--test-states` is a PLACEHOLDER if omitted: it picks `--n-test-states` (default 5)
states uniformly at random, so the code can be developed and tested before #16
resolves. `--buffer-k` (default 10) is also a placeholder, pending the U4
residual-correlogram analysis, which needs a working ridge baseline on the MIND
cache -- neither exists yet, and that analysis doesn't need to block this script.

## Helpers (not part of the build)

- **`tract_geo.py`**: tract lookups. `--summary` (counts and features), `--point
  LAT,LON` (which tract contains a point), `--geoid` (one tract's data, its
  representative point, and its nearest and adjacent tracts). Needs the A6 file in
  `data/raw/ref/`.
- **`build_small_subset.py`**: a fast-iteration helper. See
  [Small subset for fast iteration](#small-subset-for-fast-iteration) below.

### Small subset for fast iteration

`build_small_subset.py` filters the already-built full `data/processed/` tree down
to a small sample, writing the same file layout to `data/processed-small/`. It does
NOT re-run the pipeline (no Census API calls, no re-embedding) -- it's just row
filtering, so it finishes in seconds. The point is a small, consistent dataset for
end-to-end smoke testing (build splits, build a MIND cache, train a toy model) in
one place, rather than waiting on full-scale runs or each script's own one-off
`--dry-run`/`--only-states`/`--limit` flags.

```bash
# 5% of all tracts, across all states (default), fixed seed
python build_small_subset.py

# explicit whole states, no sampling
python build_small_subset.py --states 06,25,56

# a sample within just those states
python build_small_subset.py --states 06,25,56 --frac 0.2
```

Random-tract sampling (the default) keeps every state/region represented, just
sparser -- that matters for `build_splits.py`'s state-grouped CV folds, since too
few states for `--n-folds` silently produces empty folds. `--states` alone subsets
to whole states with no sampling, for cases where you specifically want only those
states present; `--n-folds` may need to be smaller than the number of states
chosen. `--states` + `--frac` together samples that fraction *within* the chosen
states, rather than across every state.

Writes `ACS/acs_tracts_all.parquet`, `acs_tracts_filtered.parquet`,
`tract_points.csv` (rows filtered to the chosen states), `ACS/variables.csv`
(copied unchanged -- it's variable metadata, not tract-level, so there's nothing to
filter), `mind_embeddings/mind_cache.npz` (filtered to the same tracts, skipped
with a warning if the full cache isn't built locally yet), and `SUBSET_INFO.txt`
(which states, how many tracts, the seed used).

To actually use the subset, point any other script's existing path flags at
`data/processed-small/` instead of `data/processed/` -- nothing else needs to
change, e.g.:

```bash
python build_mind_cache.py --points-csv data/processed-small/ACS/tract_points.csv \
    --out-dir data/processed-small/mind_embeddings
python build_splits.py --filtered-parquet data/processed-small/ACS/acs_tracts_filtered.parquet \
    --all-parquet data/processed-small/ACS/acs_tracts_all.parquet \
    --out-dir data/processed-small/splits
```

Two things this subset is NOT good for: it can't tell you anything about model
accuracy/R^2 at full scale (fewer tracts, different state mix, noisier statistics
-- that's expected and not a bug), and passing on the subset doesn't guarantee
correctness at full scale either, since very small state counts have their own
edge cases (e.g. requesting more CV folds than there are training states left,
which silently produces empty folds). Use it to catch code bugs fast, not to
predict performance.
