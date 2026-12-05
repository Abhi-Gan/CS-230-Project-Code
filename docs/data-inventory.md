# Data inventory

Migrated from the Overleaf `notes/data_inventory.tex` doc: source files, derived
datasets, and national build results for the census/MIND data pipeline (A-F below).
This is reference documentation, not a status tracker — current build/ownership status
lives in GitHub issues, not here, since a static "Done"/"To build" table goes stale the
moment work progresses.

## A. Census source data

### A1. ACS 2020-2024 5-year detailed tables

- **Source:** Census API, `api.census.gov/data/2024/acs/acs5`; 48 contiguous states +
  DC; estimates (E), MOEs (M) and annotations. All 26 tables confirmed present in the
  2024 release.
- **Contents** (family assignments: Option B, the ACS Data Profiles, D13; the source of
  truth is `TABLES` in `src/data_retrieval/acs_slice.py`):
  - Demographics (DP02/DP05; 7 tables): B01001, B03002, B05002, B11001, B11016, C16002,
    B15003
  - Economic (DP03; 8 tables): B08301, B08303, B19001, B19013, B23025, C17002, C24010,
    B27010
  - Housing (DP04; 10 tables, plus the derived population density): B25002, B25003,
    B25024, B25034, B25041, B25044, B25063, B25064, B25075, B25077
  - Flag only, not a target: B26001 (group-quarters population)
  - Before D13, a provisional assignment put commuting (B08301, B08303) in housing,
    educational attainment (B15003) in economic, and left housing costs undecided.
- **Used for:** training targets (leaf cells and medians); headline variables;
  reliability and noise ceiling (MOEs); tract flags; numerator of population density.
- **Caveats:** keep GEOID as an 11-character string; Connecticut tracts carry 2022
  planning-region codes. Codes in place of values (confirm each with the EA/MA
  annotation columns):
  - estimate -666666666, -888888888 or -999999999: no estimate; mask it (any other
    negative estimate is treated the same way)
  - MOE -555555555: controlled estimate with no sampling error; set SE to 0, do not
    mask
  - MOE -222222222: too few sample cases to compute it; mask the estimate too
  - MOE -333333333: the median lies in an open-ended interval, so the estimate is a
    top- or bottom-code (e.g. 250001 for "250,000+"); keep the coded value, flag it, SE
    unknown
  - MOE -666666666, -888888888 or -999999999 next to a valid estimate: keep the
    estimate, SE unknown (none occurred in the national build)
- **Table quirk:** in B05002, about 15 tracts across 7 states have a citizenship
  subtotal that differs from the sum of its world-region cells by up to 99 people. This
  is in the published table; data left as published.

### A2. 2020 Centers of Population by tract

- **Source:** Census Bureau, per-state text files (2020 decennial census).
- **Contents:** population-weighted mean center (latitude, longitude) and 2020
  population for each tract.
- **Used for:** the MIND input point (D10); tract locations for buffers, Moran's I
  weights, IDW, distance-to-training analyses and the retrieval demo.
- **Caveats:** 2020 Connecticut codes (join via A4); files are pulled only for the 48
  contiguous states and DC. Which tracts are excluded is decided by C1's rule, not by
  this file; if a modeled tract has zero 2020 population here, use its A5 internal point
  instead. Check each point against its polygon (D10 diagnostic).

### A2b. 2020 Centers of Population by block group

- **Source:** Census Bureau, per-state text files (2020 decennial census),
  `https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG{ss}.txt`;
  the same series as A2, one level down (about 3 block groups per tract).
- **Contents:** population-weighted mean center (latitude, longitude) and 2020
  population for each block group, with its state, county and tract codes.
- **Used for:** the multi-point MIND input (C3b, D10's "population-weighted average of
  MIND" option).
- **Caveats:** 2020 Connecticut codes (join via A4, as for A2). Block groups with zero
  2020 population are skipped; a tract with none keeps its single A2 point. Pulled by
  `build_multipoint_cache.py` into `data/raw/ref/`, only for the states in
  `tract_points.csv`.

### A3. 2020 tract-to-PUMA relationship file

- **Source:** Census Bureau (IPUMS redistributes a CSV copy).
- **Contents:** the 2020 PUMA of every tract; tracts nest within PUMAs.
- **Used for:** PUMA-block in-distribution split and its edge buffers (U4);
  spatial-block bootstrap (D9).
- **Caveats:** 2020 Connecticut codes (join via A4). PUMA codes are unique only within
  a state, so the block ID is state FIPS + PUMA code (7 characters).

### A4. CTData Connecticut tract crosswalk

- **Source:** CT Data Collaborative, `2022-tract-crosswalk` (GitHub).
- **Contents:** 2020 and 2022 GEOIDs for each Connecticut tract, plus its 2020 PUMA.
  Boundaries did not change, only the codes.
- **Used for:** joining the 2020-vintage files (A2, A3) to the ACS in Connecticut.
- **Caveats:** covers 879 tracts and excludes 4 water-only tracts, which C1's rule
  excludes anyway (zero land area). The file starts with a byte-order mark and its
  column names differ in case (`tract_fips_2020`, `Tract_fips_2022`); read it with
  `utf-8-sig` encoding and all codes as strings.

### A5. 2024 Gazetteer tract file

- **Source:** Census Bureau, per-state text files, with the national zip as a fallback
  (the national file also covers Alaska, Hawaii and Puerto Rico, which are dropped).
- **Contents:** land area, water area and an internal point for every tract.
- **Used for:** population density (ACS population / land area), which also gives the
  urban/rural labels for picking grid-check tracts; fallback location for modeled
  tracts without a usable population center (A2).
- **Caveats:** the complete, authoritative area source; do not take areas from A6. Its
  water area includes coastal water, so it does not measure water left inside A6
  polygons. Connecticut codes confirmed current (2022 planning-region codes) in the
  national build.

### A6. 2024 cartographic boundary tracts (national, 1:500,000)

- **Source:** Census Bureau, `cb_2024_us_tract_500k`.
- **Contents:** simplified tract polygons clipped to a simplified U.S. outline; 2024
  codes, so they join to the ACS directly (including Connecticut).
- **Used for:** D10 diagnostic (centroid outside its own tract); D10 grid check
  (uniform points inside tracts, tract adjacency); land mask, together with A8, for the
  grid check and its map; coordinate-to-tract lookups and adjacent tracts
  (`tract_geo.py`); all maps.
- **Caveats:** simplified edges, so use a small tolerance; small areas or parts may be
  omitted; inland water may remain inside polygons (A8 handles it for the grid check);
  a few tracts are noncontiguous (treat as multipolygons).
- **Join check** (`check_cb_tracts.py`): 271 of our tracts have no polygon, 270
  water-only tracts clipped at the shoreline and 1 small excluded tract; all 271 are
  excluded by C1. The 14 suppressed Suffolk County tracts (E1) have polygons but no ACS
  data.

### A7. Census region lookup

- **Source:** Census Bureau region and division definitions (static).
- **Contents:** region and division of each state.
- **Used for:** choosing test states (one or two per region); region-level breakdowns
  of results.

### A8. TIGER/Line 2024 area-water polygons (grid-check counties only)

- **Source:** Census Bureau TIGER/Line area hydrography (`AREAWATER`), published one
  file per county.
- **Contents:** water-body polygons.
- **Used for:** rejecting sampled points that fall in water during the D10 grid check,
  and masking water on its map. Only the few counties in the grid-check sample are
  needed.
- **Caveats:** pull after the grid-check tracts are chosen; owned by whoever runs the
  grid check.

## B. Model data

### B1. MIND weights

- **Source:** `mind.onnx` and `mind.onnx.data` from the Hugging Face repository
  `taylor-geospatial/MIND`; MIT license.
- **Contents:** a coordinate encoder producing a 3072-d embedding with nested prefixes
  at 64, 128, ..., 2048.
- **Used for:** input features at tract points; MIND baselines; the D10 grid check; the
  retrieval demo.
- **Caveats:** input order is [latitude, longitude]. Trained only on land coordinates
  sampled in and around cities of at least 15,000 people, so embeddings over water are
  extrapolation and fine detail is likely weaker in rural areas.

### B2. SatCLIP and GeoCLIP weights

- **Used for:** PCA baselines at each size. Low priority; see the unassigned-items
  issues.

## C. Derived datasets (we build)

### C1. Tract files (all and filtered)

- **Two versions, same columns:**
  - `acs_tracts_all.parquet`: every tract, with exclusion flags (83,763 tracts)
  - `acs_tracts_filtered.parquet`: excluded tracts removed; the version models train
    and evaluate on (82,708 tracts)
- **Points file:** `tract_points.csv` (GEOID, latitude, longitude, point source,
  exclude flag) for every tract in the all file; the input to the MIND cache (C3).
- **Exclusion rule** (used for every reported result; `acs_national.py --min-pop` and
  `--keep-98xx` change it): exclude a tract if any of these holds:
  - zero land area (water-only)
  - ACS population below 50 (very small tracts, such as a single facility)
  - a 98xx special-land-use code (e.g. national parks, military installations,
    business or industrial parks), even when populated
- **Why 98xx is excluded even when populated:** these are special-use areas rather than
  residential neighborhoods. Some, such as military bases, house thousands of
  residents, so this is a deliberate choice the team can revisit: the all file keeps
  them with `flag_special_land_use` and `gq_share`, and the script's `--keep-98xx`
  option restores them to the filtered file.
- **Recording:** excluded tracts carry `exclude = true` and an `exclude_reason` listing
  every rule that applies (e.g. `pop_below_50+special_land_use_98xx`). The report counts
  the tracts each rule excludes and the people living in populated 98xx tracts.
- **Contents:** one row per tract, keyed by GEOID: unstandardized rates and medians,
  their SEs (MOE/1.645; for rates, the Census proportion formula, switching to the ratio
  formula when the term under the square root is negative), population, density, state
  FIPS, Census region, PUMA, the tract point (latitude, longitude) with its source (A2
  center or A5 fallback), and flags (98xx/99xx tracts, low population, group-quarters
  share = B26001 / total population, top- and bottom-coded medians, Connecticut).
- **Masking:** a rate whose denominator is zero is missing, not zero (for example, rent
  bins in a tract with no renters). Small denominators stay in. Coded medians (A1) have
  no SE and are left out of the noise ceiling. If the loss is ever weighted by SEs
  (per-tract inverse-variance weighting is deferred, D12), it needs a variance floor so
  that SE = 0 cannot give infinite weight.
- **Known gaps:** 14 Suffolk County, NY tracts are absent from both files (ACS data
  suppressed by the Census Bureau), and 5 Connecticut water-only tracts lack Centers of
  Population and PUMA matches (excluded anyway). Details in E1.
- **File names:** each state run of `acs_national.py` writes
  `states/acs_tracts_all_<state>.parquet` and
  `states/acs_tracts_filtered_<state>.parquet`, so states do not overwrite each other;
  the script then combines them into the two national files above and writes
  `national_report.txt`.
- **Used for:** the filtered file feeds every training and evaluation target. The all
  file serves maps, the partition (excluded tracts still sit between neighbors) and
  checks of what was excluded. Standardization happens later, with training-tract
  statistics only (U4).

### C2. `variables.csv`

- **Contents:** one row per variable: ID, table, family, `kind`, label, transform
  (rate, log, none), denominator, `is_leaf`, `is_target` (false for flag-only variables
  such as B26001), `is_headline`. The national build has 476 variables, 389 of them
  targets.
- **`kind`** (count, rate, median or derived) is an extra column beyond the original
  plan. The loader needs it to tell counts, rates and medians apart, because each is
  handled differently: rates are shares of a table total, medians are log-transformed,
  and counts such as table totals are not targets.
- **Derived targets** get their own rows with table "derived": population density (log
  transform; SE from the population MOE, with land area treated as exact).
- **Transforms apply to SEs too:** for a log transform, SE(log x) ~= SE(x)/x.
- **Used for:** loss masking and target weights (uniform, D12); families for headline
  coverage and by-family reporting (D13; the family rotation is deferred, D17); headline
  reporting (`is_headline`, written by `select_variables.py --write-variables`; headline
  subtotals are loaded as evaluation-only targets, D15). The single source of truth for
  variable metadata.
- **Target analysis** (`data/processed/target_analysis/`, `analyze_targets.py`, per split):
  each target's reliability, rarity, pruning flag (D12), Moran's I (D16), the main design
  and the evaluation set. Runs after the split and before headline selection and every
  model run.

### C3. MIND embedding cache

- **Contents:** the 3072-d MIND embedding at each tract point in the all file (C1, from
  `tract_points.csv`), float16, keyed by GEOID (about 0.5 GB).
- **Used for:** all models and MIND baselines; the input-width sweep is truncation of
  this cache.

### C3b. Multi-point MIND cache (block groups)

- **Contents:** per tract, the population-weighted mean of the 3072-d MIND embedding at
  its block groups' centers of population (A2b); same arrays, GEOIDs and recorded tract
  points as C3, plus `n_points`, in `data/processed/mind_embeddings_bg/`.
- **Used for:** D10's switch gate: ridge (and the MLP) with `--cache` pointing here,
  compared with C3 by `src/modeling/compare_inputs.py`.
- **Status: not adopted (11/20/2026).** Ridge R^2 0.1680 vs 0.1679 with C3; the
  embeddings differ from C3's by about 0.001 SD per tract. Models use C3. The cache is
  on S3 (`processed/mind_embeddings_bg/`) for reference; see D10's result.

### C4. Split files

- **Contents** (`build_splits.py`, `data/processed/splits/splits.parquet`; the locked test
  states were dropped in issue #34): held-out PUMAs (about 10%, the test set) and their
  buffer of each held-out tract's k = 8 nearest tracts (D14); five PUMA-grouped CV folds
  over the remaining training tracts (U3); and, per fold, each training tract's role:
  validation, fold buffer (gap), the MLP's early-stopping set (whole PUMAs) and its
  buffer, or fit (D14). Assignments cover the tracts in the filtered file (C1); neighbor
  searches use the all file, since excluded tracts still sit between neighbors.
  `check_splits.py` verifies it.
- **Used for:** every train/validation/test assignment.

## D. Conditional and optional

- **D1. 2020 block populations and block points:** not needed: the block-group test
  (A2b, C3b) showed MIND barely varies within a tract (D10's result).
- **D2. CDC PLACES (CoordBench):** optional downstream test.

Both are detailed in the unassigned-items issues.

## E. National build results (`national_report.txt`)

Recorded when the national build finished, before the split and family decisions. Some
findings below refer to designs later replaced (locked test states, the provisional
families); the decisions that replaced them are in
[`design-decisions.md`](design-decisions.md) (D13, D14, D17).

All 49 state-level areas (48 states and DC) completed: 83,763 tracts in the all file and
82,708 in the filtered file (1,055 excluded). There are no duplicate GEOIDs, every table
has E, M, EA and MA in every state, no point falls outside the contiguous US, and every
filtered tract has a point. Two states show tract mismatches; both are explained and
neither affects the filtered file.

### E1. Tract mismatches

- **New York: 14 Suffolk County tracts have no ACS data.** This is the Census Bureau's
  doing, not ours: the Bureau found a problem in its 2020 data collection in the
  Wyandanch and Brentwood CDPs, so it suppressed the 2019-2023 and 2020-2024 ACS 5-year
  data for those places and every geography inside them (see Census Reporter's writeup
  for census tract 145604, Suffolk, NY).
  - These tracts cannot be targets, so no action is needed.
  - They will show as holes on maps.
  - If neighbor searches for the partition need their locations, those are still in the
    Centers of Population file (A2).
- **Connecticut: all nine unmatched tracts are water-only (codes 99xx)**, as the A4
  caveat predicted: 5 appear only in the ACS and 4 only in the 2020-vintage files.
  - The crosswalk omits water tracts, so 4 old-code water tracts could not be remapped.
  - 5 new-code water tracts in the ACS have no Centers of Population or PUMA match;
    they got their points from the Gazetteer instead.
  - The zero-land rule excludes all of them anyway.
  - The run also settled the open question in A5: the Gazetteer already uses
    Connecticut's current codes.

### E2. Other observations

- **Controlled estimates appear nationally:** between 103 and 195 cells per table (a
  cell is one variable in one tract) in B01001, B03002 and B05002 carry MOE
  -555555555. The script sets their SE to 0, as A1 specifies. This confirms the C1
  note: if the loss is ever weighted by SEs, it needs a variance floor.
- **The B05002 quirk recurs at the same scale as in California:** about 15 tracts
  across 7 states, with gaps of up to 99 people. The decision stands: data left as
  published (A1).

### E3. Findings for team decisions

1. **Median rent will probably fail the missingness filter.** The Census Bureau could
   not compute median rent for 5,062 tracts (about 6% of all tracts), usually because
   they have too few renters. The proposed headline rule (U1) allows at most 5%
   missing, so median rent likely will not qualify; the exact share comes from the
   non-test states once they are chosen. Median income (about 1.7% missing) and median
   home value (about 3.7%) should pass.
2. **Coded medians are rare overall but concentrated in a few states.** Rent is coded
   in 1.7% of tracts nationally, but 7.5% in California and 3-4% in DC, Connecticut and
   New York; home value is coded in 4.6% of California tracts. If any of those becomes
   a test state, the top end of rent and home value is compressed there, which is worth
   weighing when choosing test states.
3. **The 98xx exclusion removes 196 populated tracts** holding 337,120 people, or 0.10%
   of residents.
4. **The proposal's numbers need updating:** about 83,800 tracts (not about 85,000) and
   389 training targets (not 150-250). Under the current family assignments, at least
   181 remain in any rotation, whichever family housing costs joins.

## F. Pipeline scripts (`src/data_retrieval/`)

Usage instructions for each script are in `README.md` in the same folder.

- **`acs_slice.py`:** one state end to end: pull, clean, rates with SEs, joins,
  exclusion flags and a report (A1-A5, A7 -> C1, C2).
- **`acs_national.py`:** all 48 states and DC, combined into the national files and
  `national_report.txt`. Resumable; rebuilds only states whose settings changed.
- **`tract_points.py`:** writes `tract_points.csv` for the MIND cache (C3).
- **`build_multipoint_cache.py`:** the multi-point MIND cache (A2b -> C3b).
- **`check_cb_tracts.py`:** checks that the A6 polygons join to C1.
- **`select_variables.py`:** headline-variable selection (U1).
- **`tract_geo.py`:** tract lookups: one tract's data and features, the tract
  containing a coordinate (A6), its representative point, and its nearest and adjacent
  tracts.
- **Setup:** `requirements.txt`, installed with pip in the `cs230` environment. Do not
  use Anaconda's base environment: its NumPy 2 breaks the older compiled packages
  there, including pyarrow.
