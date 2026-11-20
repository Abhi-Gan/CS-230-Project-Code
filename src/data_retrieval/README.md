# ACS data pipeline

Setup (pip only; conda's pyarrow build is currently broken):

```bash
conda create -n cs230 python=3.12
conda activate cs230
python -m pip install -r requirements.txt   # from the repo root
```

Build everything from scratch, in order (`acs_national.py` is the slow one, ~30–90
min first run; later runs use the cache):

```bash
export CENSUS_API_KEY=your_key   # free: api.census.gov/data/key_signup.html
cd src/data_retrieval
tmux new -s data-build
./build_data_from_scratch.sh ; sudo shutdown -h now
```

`acs_national.py`'s outputs go to `data/processed/ACS/` (not in Git; shared on S3, see [`data/README.md`](../../data/README.md)):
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
5. `build_splits.py` — held-out PUMAs and their buffer (the test set), PUMA-grouped CV
   folds, and per fold the fold buffer and the MLP's early-stopping set (C4, D14).
   `check_splits.py` checks the result (read-only).
6. `analyze_targets.py` — the training-target analysis (no models): pruning flags, the
   main design and the evaluation set (D12), Moran's I (D16), the family check (D13).
   See Training-target analysis, below. Runs before selection and every model run.
7. `select_variables.py --split-file ...` — see Headline-variable selection, below.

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

```bash
python build_mind_cache.py --limit 1000      # timed test; always a dry run
python build_mind_cache.py                   # full build, about 84k tracts
python check_mind_cache.py                   # validate a cache (the build runs this)
python build_mind_cache.py --spot-check 2000 # compare a cache with MIND re-run
```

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

## Multi-point MIND cache (C3b, D10)

```bash
python build_multipoint_cache.py --limit 2000  # quick test; always a dry run
python build_multipoint_cache.py               # full build: ~250k block groups, ~6 min on CPU
```

Each tract's input becomes the population-weighted mean of MIND at its block groups'
2020 centers of population (data inventory A2b), instead of MIND at the one tract point.
Block groups with no 2020 population are skipped; a tract with none keeps its single
point. The block-group files are downloaded once per state into `data/raw/ref/`
(Connecticut remapped to 2022 codes, as for the tract files). The output,
`processed/mind_embeddings_bg/mind_cache.npz`, is a drop-in cache: same GEOIDs and
recorded tract points as the single-point cache, so the loader's checks apply and every
runner takes it with `--cache`. It passes the same `check_mind_cache.py` checks before it
is kept, and it can never be written into `processed/mind_embeddings/`.

To decide whether to switch (D10's gate), run the ridge baseline on both caches and
compare them, paired over folds:

```bash
cd ../modeling
python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet \
    --cache ../../data/processed/mind_embeddings_bg/mind_cache.npz
python compare_inputs.py --a ../../data/runs/<single-point ridge run> --b ../../data/runs/<multi-point ridge run>
```

The multi-point ridge run can be just the reported configuration (`--widths 3072`, a few
minutes instead of half an hour): `compare_inputs.py` compares only the configurations
both runs scored.

Tests: `python test_multipoint_cache.py` (offline; synthetic block groups and a stand-in
MIND).

## Held-out PUMAs, buffer, CV folds and fold buffers (C4, D14)

```bash
python build_splits.py --dry-run
python build_splits.py            # k = 8 (TUNED_BUFFER_K), 5 folds, seed 0
python check_splits.py            # read-only checks of the result
```

Replaced the earlier locked-test-states design (issue #4) after a preliminary ridge
baseline showed poor generalization to held-out states. About 10% of PUMAs are held out
as the test set, and each held-out tract's 8 nearest tracts (of all tracts) are dropped
from training. The remaining training tracts form five PUMA-grouped CV folds. For each
fold, the split file also gives every training tract a role (columns fold0..fold4): val,
gap (the fold buffer: other folds' tracts among the 8 nearest of a fold-f tract, never fit
on when validating fold f), stop (the MLP's early-stopping set: whole PUMAs, about 8%),
stop_gap (that set's buffer; the MLP doesn't fit on it, ridge does) and fit. So tuning
faces the same gap as the test. The held-out PUMAs don't depend on k; the folds do. Every
training run refuses a split without these roles, so rebuild older splits.
`check_splits.py` confirms no held-out or validation tract has a training neighbor among
its 8 nearest, and reports what the fold buffers cost. Tests: `python test_splits.py`.

## Training-target analysis (D12, D13, D16)

```bash
python analyze_targets.py --dry-run   # code test: target_analysis_dryrun/, DO NOT USE
python analyze_targets.py             # after the split, before selection and runs
```

No models; training tracts only. Writes `data/processed/target_analysis/`: each target's
reliability (U1's statistic), rarity and pruning flag; the main design (pruned, or all
targets if fewer than D = 128 would remain) and the evaluation set (the kept targets;
pruned targets are never scored); each variant's loss weights (read by
`src/modeling/target_variants.py`, which refuses another split's analysis); Moran's I for
every target; targets left per family rotation; each table's share of the loss under each
variant; and the family robustness check (tables clustered by the RV coefficient,
compared with Option B by the adjusted Rand index against a permutation reference).
About 15 s and 2 GB at full scale. The rules and how to read the results are fixed in
`docs/design-decisions.md` before any run. Tests: `python test_target_analysis.py`.

## Headline-variable selection (U1, D15)

`select_variables.py` applies the rules to training tracts only (split `train` in the
split file; held-out PUMAs and buffers never enter) and writes
`data/processed/selection/` (`candidates.csv`, `headline_variables.csv`,
`selection_report.txt`). Requires `scipy` and the target analysis for the same split.

```bash
# final run, after the national build (Option B), the split and analyze_targets.py
python select_variables.py --split-file ../../data/processed/splits/splits.parquet --write-variables

# code test only: results go to data/processed/selection_dryrun/ and must not be used
python select_variables.py --dry-run --only-states 06,48 --split-file ../../data/processed/splits/splits.parquet
```

Rules, in order (all command-line options): 0, drop training targets the D12 rule prunes;
1, missingness <= 5%, where a median's coded tracts (reported only as "3,500+"-style
bounds, with no SE) count as missing; 2, reliability >= 0.7; 3, within-family clustering
at |Spearman rho| >= 0.8, keeping the most reliable; 4, Moran's I with 8 nearest
neighbors, thirds over survivors, each family picking round-robin across the thirds, low
first; 5, 6 picks per family (18 in all), breadth-first across tables, at most 2 per
table, never a subtotal with one of its own cells. Reliability and Moran's I use the log
scale for medians and density (fixed 11/2026: before, they were computed on the raw scale
by mistake). Ties break by variable ID, so reruns give identical results. It refuses a
split that doesn't give every filtered tract a role, and a target analysis from another
split. `--test-states` (the retired locked-states design) is kept only for old dry runs.
Headline subtotals aren't training targets; the models score them as evaluation-only
targets (D15). The reasons for each choice are in D15 of `docs/design-decisions.md`.
