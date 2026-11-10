# Modeling

Training-data loading and baselines. The Matryoshka MLP will live here too.

(Keep the folder name: the repo's `.gitignore` excludes any directory named `models/`,
`runs/`, `artifacts/` or `outputs/`, so a folder called `src/models/` would silently
never be committed.)

| File | What it does |
|---|---|
| `data.py` | Loads ACS targets (C1, C2), MIND inputs (C3) and the split (C4), aligned by GEOID, with read-side guards |
| `ridge_cp.py` | Chunked-penalty ridge on MIND (D8) with exact cross-validation from per-fold sums |
| `run_ridge_baseline.py` | Runs the D8 baseline over D6's 11 configurations and writes results to `data/runs/` |
| `correlogram.py` | Residual correlogram by neighbor rank, and the k rule (U4) |
| `buffer_correlogram.py` | Chooses U4's buffer k (`build_splits.py --buffer-k`) from D8's out-of-fold residuals (#28) |
| `test_modeling.py` | Offline tests: every ridge R^2 and out-of-fold prediction against a direct solve; the correlogram; loader guards; end-to-end runs |

## Before a run

1. The national ACS build is complete: `data/processed/ACS/BUILD_INFO.txt` exists and
   doesn't say SUBSET (the loader refuses otherwise).
2. The MIND cache is downloaded and checked. For the cache uploaded on 11/08/2026, run
   once, from `src/data_retrieval/`:

       python check_mind_cache.py
       python build_mind_cache.py --spot-check 2000

   then upload the two reports with the cache, so everyone's loader sees them:

       aws s3 cp data/processed/mind_embeddings/ s3://cs-230-data/processed/mind_embeddings/ --recursive

   Each report records the SHA-256 of the cache it checked. The loader refuses a cache
   whose current report says FAIL, warns about one without a current check report, and
   ignores (with a warning) a report written for a different cache file.
3. A split, one of three:
   - `--test-states-file`: the lock from `src/data_retrieval/pick_test_states.py`. Use this
     for the milestone. CV folds are built here by U3's rule, without held-out PUMAs, so
     the training pool is about 10% larger than in the final split.
   - `--split-file`: the C4 split file from `build_splits.py` (PR #26), for the final
     experiments.
   - `--dev-test-states`: placeholder states, for development only. Choose nothing from
     its results, since the real test states may be among its training states.

## Running the ridge baseline

    cd src/modeling
    python run_ridge_baseline.py --dev-test-states 04,13,17,37,42 --dry-run   # plan + time estimate
    python run_ridge_baseline.py --dev-test-states 04,13,17,37,42             # dev run
    python run_ridge_baseline.py --test-states-file ../../data/processed/splits/test_states.json
    python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet
    python run_ridge_baseline.py --split-file ... --cv random                 # random-tract folds
    python run_ridge_baseline.py ... --widths 64,128,256,512,1024,2048,3072   # D5 curve only
    python run_ridge_baseline.py ... --widths 3072 --gammas 10                # 2 configurations

With neither `--widths` nor `--gammas`, all of D6's 11 configurations run. Otherwise
exactly what is listed runs: `--widths` are truncation configurations (each width at
gamma 1), `--gammas` are penalty configurations (each gamma at full width).

**Time and memory.** Measured at full scale (75,000 tracts, 3,072 dims, 389 targets, 3
missingness patterns, 1 full-width configuration): 151 s on one CPU, 2.7 GB peak memory,
so it won't run on a 1 GB instance. The cost grows with folds x missingness patterns x
configurations. D6's full grid is about 5.4 full-width equivalents, so about an hour on
one core with ~15 patterns, and less on a multi-core laptop. `--dry-run` times one
eigendecomposition on your machine and estimates the run; at full scale its estimate
was within 3% of the measured time.

For `--test-states-file` and `--dev-test-states`, the CV folds are built here by U3's
greedy rule: `--n-folds` (default 5) and `--fold-seed` (ties only; default 0), recorded in
`run_info.json`. A `--split-file` brings its own folds. The report marks the
configuration with the highest score. It is picked on the same folds, so as a single
"best configuration" number it is slightly optimistic: say so where you report it, or
list every configuration.

The example dev test states are placeholders, not a proposal. Dev runs are labeled DEV
in the run folder name and the report. Their split has no held-out PUMAs or buffers
(U4), so their numbers are for development only.

**What it fits.** For each target and configuration (D6: widths 64 to 3072 at gamma 1;
gamma 3, 10, 100, 1000 at full width), ridge with an unpenalized intercept on
standardized MIND inputs, chunk j scaled by gamma^(-j/2) (D7), over D8's 21 alphas.
Each target is fit and scored only where it is observed. Targets missing in exactly the
same tracts share one fit; missing values are never imputed, since imputing would bias
the baseline toward the mean and flatter our model.

**How it's scored.** Each target gets one pooled R^2: 1 - (sum of squared errors over its
folds) / (sum of variances), with each fold's variance taken around that fold's own mean,
so a constant offset between states counts as error. Averaging per-fold R^2 instead
blows up when a target barely varies in some fold. Subway commuting in a fold without
subway states scored -4.4 that way in a dev run, from tiny errors. Pooling counts each
fold in proportion to its variance. Means over targets use the U2 weights
(`--weights table`, the default: each table's targets share one unit). The +- is a
jackknife over folds (each fold left out in turn); with 5 folds it's a rough guide.

**Which number to report.** alpha is chosen per target two ways:

- held-out fold: for each fold, the alpha with the best pooled R^2 on the *other* folds,
  then the pooled R^2 of every fold's errors at its own alpha. **Report this one.**
- all folds: the alpha with the best pooled R^2 over all folds, scored on those same
  folds. It is optimistic; the gap to the held-out-fold number shows how much the
  selection inflates scores.

`summary.csv` also lists the mean of per-fold R^2 (the unstable old way) for comparison
only.

**State-grouped vs random folds.** `--cv state` (the default) uses the split's
state-grouped folds (U3): every validation tract is in a state the fit never saw, the
same kind of gap as the final test. `--cv random` puts each training tract in a random
fold, so its neighbors are in training. The gap between the two shows the spatial
leakage the partitioning design avoids. U4's buffer correlogram also uses random folds
(#28); `buffer_correlogram.py` below runs it.

**Outputs**, in `data/runs/<run id>/artifacts/`:
- `report.txt`: summary;
- `summary.csv`: one row per configuration;
- `per_target.csv`: one row per target;
- `scores.npz`: every R^2, from which the tables recompute;
- `run_info.json`: provenance (command, inputs and their hashes, the BUILD_INFO settings
  ID, the cache manifest and reports, the split source, git commit, versions).

`data/runs/` isn't in Git. To share a run: `aws s3 cp data/runs/<run id>/ s3://cs-230-data/runs/<run id>/ --recursive`.

## Choosing the buffer k (U4, #28)

The rule (Overleaf notes, U4): out-of-fold residuals of chunked-penalty ridge on MIND
from 5-fold CV over random training tracts, averaged over training targets with the U2
weights; k is the smallest neighbor rank at which neighbors' residual correlation falls
below 0.1.

    cd src/modeling
    python buffer_correlogram.py --test-states-file ../../data/processed/splits/test_states.json --dry-run
    python buffer_correlogram.py --test-states-file ../../data/processed/splits/test_states.json
    python buffer_correlogram.py --test-states-file ... --widths 3072    # one configuration, faster

It cross-validates the configurations on random folds, takes the one with the highest
weighted pooled R^2 and each fold's alpha chosen on the other folds, and predicts each
training tract from the fit on the other folds. For neighbor rank j (the j-th nearest
tract out of *all* tracts in `acs_tracts_all.parquet`, the same neighbors
`build_splits.py`'s buffer drops), it correlates each training tract's residual with its
j-th neighbor's, per target, then averages over targets with the U2 weights. The report
gives k at the cutoff (0.1) and at 0.05 and 0.2, to show how much the cutoff matters,
with the median distance at each rank and whether the curve rises back above a cutoff
after crossing it. The rank that first falls below the cutoff is itself buffered (the
rule read literally), one rank more conservative than the minimal buffer.

Run it on the locked test states, not a split file: k has to be chosen before the final
split exists, and a split file's held-out PUMAs and buffer would drop out of the pool.
Then rebuild the split with the k it reports:

    cd src/data_retrieval
    python build_splits.py --test-states <locked states> --n-test-states 0 --buffer-k <k>

Time: the CV costs what `run_ridge_baseline.py --cv random` does for the same
configurations, plus one more fold pass at the chosen configuration; `--dry-run`
estimates it. The correlogram step itself, timed on synthetic data of full size (75,000
tracts, 389 targets, `--kmax 200`), took about 2 minutes and 2.2 GB peak memory on a
laptop; the whole run needs about 3 GB. The real-data run hasn't been timed yet. Outputs, in `data/runs/<time>-buffer-k-<label>-<id>/artifacts/`:
`report.txt`, `correlogram.csv` (one row per rank, also per family), `correlogram.npz`,
`oof_residuals.npz` (residuals per training tract and target) and `run_info.json`.

## Split-file format (build_splits.py, PR #26)

A parquet or CSV with:
- `GEOID`;
- `split`: `train`, `held_out_puma`, `buffer` or `test_state`;
- `cv_fold`: 0..K-1 for train rows, -1 otherwise.

`read_split_file()` in `data.py` maps the split values to the loader's internal roles; if
`build_splits.py` changes its columns, that function is the only place to adapt. The
loader refuses:
- a split file whose test states differ from the locked ones in
  `data/processed/splits/test_states.json` (it warns if there's no lock file);
- a filtered tract without a role, or a train tract in a test state;
- a train tract without a fold, or a non-train tract with one.

## Not here yet

- the coordinate-IDW baseline (D8);
- the Matryoshka MLP and its probes (U5).

## Tests

    python test_modeling.py

Offline, about a minute; writes only to a temporary folder. The central test (R1)
compares every R^2 against a direct solve on the actual rows. Each guard was also checked
by breaking it on purpose and confirming a test fails.
