# Modeling

Training-data loading, baselines, the input features (POI-distance, HGI), the buffer
correlogram, the Matryoshka MLP, its analyses and the held-out evaluation.

Many scripts default to MIND (`--input-kind mind`), the project's original input. The final
model instead uses `--input-kind raw` with the combined POI-distance + HGI-64 cache: see
[HGI tract embeddings](#hgi-tract-embeddings-on-ec2) and, for the exact command, the root
README. Terms and IDs (D1-D17, U5, ...) are in [`docs/glossary.md`](../../docs/glossary.md).

(Keep the folder name: the repo's `.gitignore` excludes any directory named `models/`,
`runs/`, `artifacts/` or `outputs/`, so a folder called `src/models/` would silently
never be committed.)

| File | What it does |
|---|---|
| `data.py` | Loads ACS targets (C1, C2), MIND inputs (C3) and the split (C4), aligned by GEOID, with read-side guards |
| `ridge_cp.py` | Chunked-penalty ridge on MIND (D8) with exact cross-validation from per-fold sums |
| `run_ridge_baseline.py` | Runs the D8 baseline over D6's 11 configurations and writes results to `data/runs/` |
| `run_coordinate_baseline.py` | The coordinate-only baseline (D8, #48): inverse-distance weighting on (lat, lon) alone, no MIND; also reports a leave-one-out training-side number for comparison |
| `run_poi_baseline.py` | Plain (unchunked) ridge on any flat feature cache with a `kind` in its manifest -- POI-distance by default, but also HGI's own cache or a hand-built combined one; the run id and report label come from the cache's own `manifest["kind"]`, not the script's name |
| `correlogram.py` | Residual correlogram by neighbor rank, and the k rule (U4) |
| `buffer_correlogram.py` | Chooses U4's buffer k (`build_splits.py --buffer-k`) from D8's out-of-fold residuals (#28) |
| `mlp.py` | The Matryoshka MLP (D1, D2, D7); fits on the split file's fit tracts and stops early on its stop tracts (D14) |
| `run_mlp.py` | Trains it on the split file's folds and scores the embedding with ridge probes (U5), like the baseline; `--train-targets` picks the training-target variant (D12(b); default `main`, the pruned design); `--input-kind` is `mind` (default), `hgi`, or `raw` (any other flat cache, e.g. a hand-built combined one -- width read from the cache's own array, no MIND-style chunk penalty); `--holdout-family F` is a held-out-family rotation (D17: F gets loss weight 0 but stays scored) |
| `build_poi_cache.py` | POI-distance features from Overture Places, pulled with DuckDB off Overture's public bucket: per category, log1p of the mean km to a tract's 3 nearest places (222 features); also caches the raw national pull (`data/raw/overture_poi/places_conus.parquet`) that the HGI graph builder reads |
| `build_hgi_graphs.py`, `train_hgi.py`, `run_hgi_training.sh` | HGI: per-state POI graphs, the self-supervised encoder, and the job that builds, trains and exports one vector per tract (see [HGI tract embeddings](#hgi-tract-embeddings-on-ec2)) |
| `build_combined_cache.py` | Concatenates feature caches (same tracts, aligned by GEOID) into one flat cache: POI-distance + HGI-64 is the final model's 286-d input. Script form of the notebook cell that first built it; `--compare` checks an existing cache against it |
| `run_training.sh`, `run_capacity_sweep.sh`, `run_transfer_d17.sh`, `run_heldout_eval.sh` | Unattended EC2 jobs that chain the scripts above and upload `data/runs/` to the team's S3 bucket (each is described in its section below). Outside the team, run the Python scripts they call directly |
| `predict_tracts.py` | Per-tract predictions for a finished `run_mlp.py` run (error maps, area/density correlation, worst-case tracts) -- reuses the run's own saved checkpoints and `mlp.py`'s `predict()`, so it can't drift from what the run actually did |
| `run_common.py` | What both runners share: the evaluation set, loss weights, and per-fold rows from the split file |
| `target_variants.py` | The main design, each variant's loss weights and the evaluation set, from `src/data_retrieval/analyze_targets.py`'s output for the same split |
| `ceiling_check.py` | Is the MLP or MIND what limits R^2? Ridge on MIND vs the full-information MLP (`run_mlp.py --full-info`, D3) vs the Matryoshka probe, with paired jackknife SEs |
| `capacity_sweep.py` | Selects one MLP setting from a sweep of runs by a rule fixed in advance (`--vary`): hidden layers (the capacity sweep, `run_capacity_sweep.sh`: fewest parameters within 1 SE), dropout and weight decay (the most within 1 SE), learning rate (the best), input width/gamma (D6's rule). D6 metric +- jackknife SE per run, a CSV, report, SVG plot and `selected.json` |
| `run_tuning_sweep.py` | D11's sequential tuning: learning rate -> dropout -> weight decay -> D6's 11 input configurations, each stage's winner (by `capacity_sweep.py`) fixed for the next; reuses runs whose settings match |
| `compare_inputs.py` | Compares two runs of the same model that differ only in their input cache (e.g. single vs multi-point MIND, D10's switch gate), paired over folds |
| `compare_runs.py` | Compares a comparison run with the main-design run: paired jackknife over folds, D12's decision rule |
| `transfer_report.py` | The held-out-family analysis (D17): each rotation's embedding on the family it never trained on, against ridge on the same input and the all-families embedding, at the widest prefix every rotation constrains; paired jackknife SEs, the fixed reading rule, per-variable transfer against max \|Spearman rho\| with the training targets |
| `test_modeling.py` | Offline tests: every ridge R^2 and out-of-fold prediction against a direct solve; the correlogram and its pool; loader guards; end-to-end runs |
| `reliability_ceiling.py` | How much R^2 is left to win: each target's ceiling from the ACS standard errors (the R^2 of a model that knows every true value), on the scores' own folds, against any runs (D11 step 2d) |
| `dims_to_90.py` | Dims-to-90% per variable from one or more `run_mlp.py` runs (one per seed): seed stability as Kendall tau (#52, criterion (iii), bar 0.6), Spearman and partial Spearman against Moran's I (#47, D16), and #20's proposed autocorrelation control; table-resampling intervals |
| `test_dims_to_90.py` | Offline tests of `dims_to_90.py` (hand cases, planted curves end to end, every refusal); no TensorFlow, seconds |
| `test_mlp.py` | Offline MLP tests (needs TensorFlow): loss, prefixes, transforms, early stopping, zero-weight targets, variant runs, `compare_runs.py` on real runs, the full-information MLP and `ceiling_check.py`, `reliability_ceiling.py` (U17, E13), and the held-out-family rotations with `transfer_report.py` on real runs (H1-H7) |
| `test_compare_runs.py` | Offline tests of the paired comparison against a hand computation |
| `test_transfer.py` | Offline tests of `transfer_report.py` (every number against a hand computation, every refusal) and of the held-out loss weights; no TensorFlow |
| `heldout_eval.py` | The one-time held-out-PUMA evaluation (D9, #49), the only code that reads the held-out targets: each method's settings from its own CV run, one refit on the whole training pool, scored once; paired PUMA-block bootstrap and the 3-of-4-regions rule against ridge on the same input, chunked ridge on full MIND and IDW. `--check` verifies everything without reading a held-out target |
| `test_combined_cache.py` | Offline tests of `build_combined_cache.py`: equal to the notebook cell it replaces, the refusals, overwrite protection, `--compare`, and an end-to-end load through `data.load_dataset()`; no TensorFlow, seconds |
| `test_heldout.py` | Offline tests of `heldout_eval.py` and `ridge_cp.fit_predict` (against `oof_predictions` and a direct solve; never reads the prediction rows' targets), the bootstrap against a reference loop, the verdict rule, the selections, the refusals; no TensorFlow |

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
3. A split file from the current `build_splits.py` (issue #34, D14): held-out PUMAs +
   buffer, PUMA-grouped CV folds, and per fold the fold buffer and the early-stopping set.
   Runs refuse an older split without the per-fold roles. For fast iteration, point
   `--split-file`, `--tracts` and `--cache` at `build_small_subset.py` + `build_splits.py`'s
   small output instead, with `--allow-incomplete-build`.
4. The target analysis for that split (`src/data_retrieval/analyze_targets.py`): it
   defines the evaluation set (the kept training targets; pruned targets are never
   scored) and the main design. Runs refuse a missing one or one from another split.
   `--all-targets` skips it for development runs (it scores every training target and
   says so; not for reporting).

## Running Training (EC2)

Once "Before a run"'s prerequisites are done, run everything for a milestone (the
ridge baseline's three CV comparisons, the MLP's main design and the full-information
MLP) in one unattended job
on EC2 (suggested reading: [Running a Job on an EC2 Instance](../../docs/AWS-Setup.md#running-a-job-on-an-ec2-instance)):

    cd src/modeling
    tmux new -s training
    ./run_training.sh ; sudo shutdown -h now

`run_training.sh` uploads `data/runs/` to S3 at the end regardless of whether any run
failed, so a crash partway through doesn't lose what already finished. It's a
convenience wrapper for the commands below while the pipeline is still being built;
once it's stable it may make more sense to launch each script separately instead.

## Running the ridge baseline

    cd src/modeling
    python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet --dry-run
    python run_ridge_baseline.py --split-file ../../data/processed/splits/splits.parquet
    python run_ridge_baseline.py --split-file ../../data/processed-small/splits/splits.parquet \
        --tracts ../../data/processed-small/ACS/acs_tracts_filtered.parquet \
        --cache ../../data/processed-small/mind_embeddings/mind_cache.npz --allow-incomplete-build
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

The split file brings its own PUMA-grouped folds (build_splits.py), recorded in
`run_info.json`. The report marks the configuration with
the highest score. It is picked on the same folds, so as a single "best configuration"
number it is slightly optimistic: say so where you report it, or list every
configuration.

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
fold in proportion to its variance. Means over targets use D12's weights (`--weights
uniform`, the default: every target counts equally, as in the loss and the D6 metric;
`--weights table`, each table's targets sharing one unit, is a sensitivity check only).
The +- is a jackknife over folds (each fold left out in turn); with 5 folds it's a rough
guide.

**Which number to report.** alpha is chosen per target two ways:

- held-out fold: for each fold, the alpha with the best pooled R^2 on the *other* folds,
  then the pooled R^2 of every fold's errors at its own alpha. **Report this one.**
- all folds: the alpha with the best pooled R^2 over all folds, scored on those same
  folds. It is optimistic; the gap to the held-out-fold number shows how much the
  selection inflates scores.

`summary.csv` also lists the mean of per-fold R^2 (the unstable old way) for comparison
only.

**Which folds.** `--cv split` (the default, and the number to report) uses the split
file's PUMA-grouped folds with the fold buffer (D14): when validating fold f, the other
folds' tracts among the 8 nearest of a fold-f tract are never fit on, so every validation
tract faces the same gap as the held-out-PUMA test (`ridge_cp.cross_validate(exclude=)`
subtracts their sums, so the fit stays exact). `--cv split-nobuffer` uses the same folds
without it, and `--cv random` puts each training tract in a random fold. The three
together show the leak the design removes (the partitioning section); only `split` is
reported as the baseline. U4's buffer correlogram also uses random folds (#28), on
purpose; `buffer_correlogram.py` below runs it.

**Which targets.** The evaluation set (`run_common.py`): the kept training targets plus
any headline subtotals, which are evaluation-only targets (scored, never trained; D15).
The report's means cover the scored training targets; the headline variables also get
an equal-weight mean of their own.

**Outputs**, in `data/runs/<run id>/artifacts/`:
- `report.txt`: summary;
- `summary.csv`: one row per configuration;
- `per_target.csv`: one row per target;
- `scores.npz`: every R^2, from which the tables recompute;
- `run_info.json`: provenance (command, inputs and their hashes, the BUILD_INFO settings
  ID, the cache manifest and reports, the split source, git commit, versions).

`data/runs/` isn't in Git. To share a run: `aws s3 cp data/runs/<run id>/ s3://cs-230-data/runs/<run id>/ --recursive`.

## Choosing the buffer k (U4, #28)

The rule (Overleaf notes, U4; D14 in `docs/design-decisions.md`): out-of-fold residuals
of chunked-penalty ridge on MIND from 5-fold CV over random training tracts, averaged
over training targets with the U2 weights (D12: uniform); k is the smallest neighbor rank
at which neighbors' residual correlation falls below 0.1.

    cd src/modeling
    python buffer_correlogram.py --dry-run
    python buffer_correlogram.py
    python buffer_correlogram.py --widths 3072    # one configuration, faster

It cross-validates the configurations on random folds, takes the one with the highest
weighted pooled R^2 and each fold's alpha chosen on the other folds, and predicts each
tract from the fit on the other folds. For neighbor rank j (the j-th nearest tract out
of *all* tracts in `acs_tracts_all.parquet`, the same neighbors `build_splits.py`'s
buffer drops), it correlates each tract's residual with its j-th neighbor's, per
target, then averages over targets with D12's uniform weights. The report gives k at the
cutoff (0.1) and at 0.05 and 0.2, to show how much the cutoff matters, with the median
distance at each rank and whether the curve rises back above a cutoff after crossing
it. The rank that first falls below the cutoff is itself buffered (the rule read
literally), one rank more conservative than the minimal buffer.

**The pool never includes the held-out PUMAs** (`--pool`, default `outside-held-out`):
every filtered tract outside the held-out PUMAs of `--split-file` (default the shared
split), i.e. its training and buffer tracts. `build_splits.py` draws the held-out PUMAs
before it uses k (they depend only on `--seed` and `--puma-holdout-frac`), so any split
built with the final seed and fraction gives the same pool, whatever its `--buffer-k`:
no circularity, and no test tract's target is used. Buffer tracts are in the pool because
the buffer itself depends on k; they aren't test tracts, and a held-out tract is never a
pair partner. `--pool train` (training tracts only) is a self-consistency check of a
split's k; `--pool all` (held-out PUMAs included) reproduces the first run, for
comparison only, and the report says not to rebuild from it.

If k differs from `build_splits.py`'s `TUNED_BUFFER_K`, rebuild the split with it and
update `TUNED_BUFFER_K`, D14 and the results file together:

    cd src/data_retrieval
    python build_splits.py --buffer-k <k>

A rebuilt split changes the training tracts and the CV folds, so everything computed on
the old split must be rerun on the new one: `select_variables.py --split-file`,
`analyze_targets.py` (`target_variants.py` refuses an analysis from another split), and
every run.

Time: on all filtered tracts, each full-width configuration takes about 7 minutes of
CV on a laptop, the refit at the chosen one about 7 more, and the correlogram about 2
(`--widths 3072`: about 16 minutes in all; D6's 11 configurations: about 45). `--dry-run`
estimates it, somewhat high. It needs about 3 GB of memory. Outputs, in
`data/runs/<time>-buffer-k-<outside|train|all>-<id>/artifacts/`: `report.txt`, `correlogram.csv`
(one row per rank, also per family), `correlogram.npz`, `oof_residuals.npz` (residuals
per pool tract and target) and `run_info.json`. Results so far:
[`docs/buffer-k-correlogram-results.txt`](../../docs/buffer-k-correlogram-results.txt)
(k = 8, the team's decision; it replaces 9 from the first run, which pooled every
filtered tract).

## Split-file format (build_splits.py, issue #34)

A parquet or CSV with:
- `GEOID`;
- `split`: `train`, `held_out_puma` or `buffer`;
- `cv_fold`: 0..K-1 for train rows, -1 otherwise;
- `fold0`..`fold<K-1>`: each tract's role in that fold, `val`, `gap`, `stop`, `stop_gap`
  or `fit` (`out` outside the training pool). Required by every training run; optional
  for loading (the correlogram needs none).

`read_split_file()` in `data.py` maps the split values to the loader's internal roles; if
`build_splits.py` changes its columns, that function is the only place to adapt. The
loader refuses:
- a filtered tract without a role;
- a train tract without a fold, or a non-train tract with one;
- per-fold roles that disagree with `cv_fold` (a tract is `val` exactly in its own fold),
  roles outside the training pool, unknown roles, or a fold without stop or fit tracts.

## Running the MLP

    python run_mlp.py --split-file ../../data/processed/splits/splits.parquet --dry-run
    python run_mlp.py --split-file ../../data/processed/splits/splits.parquet
    python run_mlp.py --split-file ... --train-targets all           # or reliability

Same split file, folds, evaluation set, scoring and outputs as the ridge baseline
(above), plus `training_log.csv` and per-fold checkpoints. Each fold fits on the split
file's `fit` tracts and stops early on its `stop` tracts (whole PUMAs with their own
buffer); the probes fit on the other folds outside the fold buffer. `--seed` changes only
initialization and batch order. `--allow-incomplete-build` works as for the baseline.

**Training targets** (`--train-targets`, D12(b)): `main` (the default) is the target
analysis's main design, `pruned` (or `all` under its fallback); `all` and `reliability`
are the comparisons. Only the loss weights change; every variant is scored on the same
evaluation set, so runs compare. Headline subtotals get loss weight 0 in every variant.

**Ceiling check: is the MLP or MIND the limit?** Before tuning the MLP, check how much a
better network could gain. `--full-info` trains the same network with no embedding
bottleneck (D3's full-information MLP: MIND -> hidden layers -> every target) on the same
fit / stop tracts, and scores its own predictions on each validation fold (no probes):

    python run_mlp.py --split-file ../../data/processed/splits/splits.parquet --full-info
    python ceiling_check.py --ridge ../../data/runs/<ridge --cv split run> \
        --full-info ../../data/runs/<mlpfull run> --matryoshka ../../data/runs/<mlp run>

It prints the three models' weighted mean R^2 and the paired differences (same folds, so
the SE is of the difference). If the full-information MLP barely beats ridge, the
network finds little that a linear model on MIND misses, and tuning it won't raise R^2
much; if the Matryoshka probe is well below the full-information MLP, that gap is what
MLP work can win back. The hyperparameter flags (`--hidden`, `--lr`, `--dropout`, ...)
apply to `--full-info` too; give both MLP runs the same ones.

**Choosing the architecture (capacity sweep).** `run_capacity_sweep.sh` trains the
Matryoshka MLP once per hidden-layer configuration (8 of them, 1 to 4 layers, about 2M to
12M parameters) on the PUMA-grouped CV folds with fold buffers, everything else fixed,
then runs `capacity_sweep.py` on those runs. On EC2:

    cd src/modeling && tmux new -s capacity
    ./run_capacity_sweep.sh ; sudo shutdown -h now

`capacity_sweep.py` scores each architecture by D6's metric (recomputed from `scores.npz`
and checked against the run's own) with a jackknife SE over folds, and selects by the
1-SE rule, fixed in advance: among the architectures within 1 SE of the best (the best's
SE), the one with the fewest parameters. It refuses runs that differ in anything but
`--hidden`. The plot (`capacity_sweep.svg`) shows the metric +- SE against parameters
with the 1-SE band; the justification in the write-up is the rule, consistent with D6's
input-width selection, not the curve's shape. To rerun the selection on existing runs:

    python capacity_sweep.py ../../data/runs/<run> ../../data/runs/<run> ...

**Tuning the other settings (D11).** With the architecture fixed (512,512, the
default), `run_tuning_sweep.py` tunes one setting at a time, each stage's winner fixed
for the stages after it:

| stage | values | rule (fixed in advance) |
|---|---|---|
| `lr` | 3e-4, 1e-3, 3e-3 | the best (no simpler direction) |
| `dropout` | 0, 0.1, 0.3, 0.5 | the most dropout within 1 SE of the best |
| `weight_decay` | 1e-5, 1e-4, 1e-3, 1e-2 | the most weight decay within 1 SE |
| `input` | D6's 11 (width, gamma) | D6's rule |

A planned run whose exact settings (`run_mlp.py --print-settings`) match an existing run
is reused, not retrained: the previous stage's winner, and any run given with `--reuse`
(e.g. the capacity sweep's 512,512 run, which is the lr stage's 1e-3). On EC2, about 18
new runs, 1.5 h:

    cd src/modeling && tmux new -s tuning
    python run_tuning_sweep.py --split-file ../../data/processed/splits/splits.parquet \
        --reuse ../../data/runs/<the 512,512 capacity run> --s3 s3://cs-230-data/runs/ \
        ; sudo shutdown -h now

`--plan` prints the first stage's runs (train or reuse) without training; `--stages` and
`--values STAGE=v1,v2` change the plan; other arguments go to every `run_mlp.py` run.
The result is `data/runs/<UTC>-tuning-sweep/`: one folder per stage (table, plot, report,
`selected.json`) and `summary.txt` with the final `run_mlp.py` arguments.

The 11/24 sweep selected lr 1e-3, dropout 0.3, weight decay 1e-2 and MIND width 128 at
gamma 1 (D11); these are now `run_mlp.py`'s defaults (width 128 applies to MIND only;
`--input-kind hgi`/`raw` use the whole vector, and their lr/dropout/weight decay are
MIND-tuned, not re-tuned). The input stage always searches
D6's grid over the whole cache (3072), not up to the default width. To repeat the sweep
from its original starting point, pass `--dropout 0.1 --weight-decay 1e-4 --width 3072`
(a `--width` given here also sets the cache width the input stage searches).

**How much is left to win (reliability ceiling, D11 step 2d).** ACS values are survey
estimates; even a model that knew every tract's true value would miss their sampling
noise. `reliability_ceiling.py` computes, per target, that model's pooled R^2 on the
same validation folds, rows and SST as the runs (1 - sum of SE^2 / SST; SE / value for
logged targets), and sets runs against it. CPU only, a minute or two; on EC2 (where the
current split file and target analysis are):

    cd src/modeling
    python reliability_ceiling.py --split-file ../../data/processed/splits/splits.parquet \
        --run ../../data/runs/<the w128 run> --run ../../data/runs/<the old-default w3072 run> \
        --run ../../data/runs/<a ridge --cv split run> --run ../../data/runs/<a full-info run>
    aws s3 cp ../../data/runs/ s3://cs-230-data/runs/ --recursive --exclude "*" \
        --include "*-reliability-ceiling/*"

Each run's SST must match the one recomputed here (same split, data and targets), or it
stops. Output in `data/runs/<UTC>-reliability-ceiling/`: `report.txt` (mean ceiling +-
SE, by family, each run's gap and share, the noisiest targets), `per_target.csv`,
`summary.json` and `ceiling_vs_r2.svg`. It bounds sampling noise only: what MIND can't
see lowers the reachable R^2 further.

**Dimensions needed, seed stability and smoothness (#52, #47, D16).** Dims-to-90% is
the smallest probe width m whose validation R^2 reaches 90% of the variable's best over
every m; it needs runs made with `--probe-widths all` (the default). Give one run per
seed, same configuration otherwise (it refuses anything else, and held-out-family runs).
CPU only, under a minute; on EC2:

    cd src/modeling
    python dims_to_90.py --split-file ../../data/processed/splits/splits.parquet \
        --run ../../data/runs/<main run, seed 0> --run ../../data/runs/<same, --seed 1>
    aws s3 cp ../../data/runs/ s3://cs-230-data/runs/ --recursive --exclude "*" \
        --include "*-dims-to-90/*"

`report.txt` gives (1) Kendall tau-b between the seeds' dims-to-90% with a 95% interval
from resampling whole tables, against #20's bar of 0.6; (2) Spearman(dims-to-90%,
Moran's I) and the partial Spearman given reliability, over the geometric mean across
seeds; (3) #20's proposed control: the residual SD of log2 dims-to-90% after regressing
on Moran's I, against the seed-to-seed SD (a ratio above 1 passes). Also
`per_target.csv`, `summary.json` and `dims_vs_moran.svg`. Read (2) only if (1) passes.

**Comparing variants** (the decision rule is fixed in D12):

    python compare_runs.py --main ../../data/runs/<main (pruned) run> \
        --variant ../../data/runs/<all run> --variant ../../data/runs/<reliability run>

It needs runs on the same split (same folds) and full runs (every fold), scores each on
the kept training targets (the decision set) and the headline variables, and uses a
paired jackknife over folds. A comparison replaces the main design only if it wins on
the decision set by more than one paired SE and a second seed pair agrees.

**Held-out family (D17).** One run per family, each the main model with that family's
loss weights set to 0, plus the all-families run and plain ridge on the same input:

    python run_mlp.py --split-file ... <the all-families run's exact arguments>
    for F in demographics economic housing; do
        python run_mlp.py --split-file ... <the same arguments> --holdout-family $F
    done
    python run_poi_baseline.py --split-file ... --cache <the same cache>
    python transfer_report.py --all ../../data/runs/<all-families run> \
        --holdout ../../data/runs/<...-heldout-demographics-...> \
        --holdout ../../data/runs/<...-heldout-economic-...> \
        --holdout ../../data/runs/<...-heldout-housing-...> \
        --ridge ../../data/runs/<ridge run on the same cache>

`run_transfer_d17.sh` does all of it in one job, on EC2 or anywhere with the aws CLI:
downloads the inputs, checks them by SHA-256 against Abhi's 11/26 all-families run (it
stops before training if any differs), runs the five jobs on the one machine, writes the
report and uploads every run, plus its logs to `s3://cs-230-data/runs/<UTC>-d17-logs/`:

    source .venv/bin/activate
    tmux new -s d17 'bash src/modeling/run_transfer_d17.sh; sudo shutdown -h now'

`--holdout-family F` zeroes F's weights in the training and the early-stopping loss, so F
can't shape the embedding (`test_mlp.py` H2 checks it: permuting F's values leaves every
weight and every epoch's loss bit-identical); F stays in the evaluation set, so the probes
score transfer. It is not `--exclude-family`, which also stops scoring F. The family is
stored in the run's settings, so the tuning sweep never reuses a rotation as an
all-families run, and `compare_runs.py`, `compare_inputs.py`, `capacity_sweep.py` and
`ceiling_check.py` refuse to mix a rotation with an all-families run.

`transfer_report.py` checks that each rotation is the all-families run with only F's loss
weights changed (settings, split, folds, cache, tract file, variables, target analysis
and variant all equal), and that ridge read the same cache on the buffered folds. It
compares at m*, the widest ladder prefix no wider than every rotation's training-target
count (64 under pruning: 71/118/111), because wider prefixes have directions no
rotation's loss checks (D2). The reading rule is fixed in D17. The per-variable
correlation loads the data the runs were made on (and refuses local files whose SHA-256
differs); `--no-correlation` skips it. Outputs: `report.txt`, `transfer_summary.csv`,
`transfer_curves.csv`, `transfer_per_target.csv`, `transfer.svg`, `run_info.json`, in
`data/runs/<UTC>-transfer-<id>/artifacts/`.

## HGI tract embeddings on EC2

Run these commands from the repository root on EC2. Download the
[raw HGI inputs](../../data/README.md#raw-inputs-for-hgi) and the
[processed ACS data and splits](../../data/README.md#download-from-s3) first.
Use the same project `.venv` for graph building, HGI training, and Matryoshka.
On EC2, install both requirements files to get PyTorch for HGI and TensorFlow
with GPU support for Matryoshka. Check that PyTorch can see the GPU before
building the graphs.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-gpu.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

From the repo root on EC2, launch the complete job in `tmux`:

```bash
tmux new -s hgi 'bash src/modeling/run_hgi_training.sh; sudo shutdown -h now'
```

The script builds or reuses the nationwide graphs, profiles three steps on
California, trains HGI for 100 passes, then runs Matryoshka on the buffered
PUMA folds. Each stage starts after the previous stage succeeds. The script
uploads its log, any HGI checkpoint and embeddings, and the Matryoshka outputs
to `s3://cs-230-data/runs/<job-id>/`, even when a training stage fails.
Graph files stay on the instance for reuse.

Keep the shutdown command **inside the quoted session command**. It runs
after the script and its upload attempt finish, whether the job succeeds or
fails.

Detach with `Ctrl-b`, then `d`. The job keeps running if you disconnect from SSH.
After reconnecting to EC2, return to the session with:

```bash
tmux attach -t hgi
```

To continue a job whose files are still on the instance, use its directory
name from `data/runs/`:

```bash
tmux new -s hgi 'bash src/modeling/run_hgi_training.sh --resume JOB_ID; sudo shutdown -h now'
```

The graph builder can also take `--states 06` for a smaller preflight build. It uses
shared-border tracts and a configurable Delaunay search halo (`--halo-km`, default 25)
for cross-border context. The halo approximates the POI neighborhood in sparse areas.
One graph worker is the default to limit peak CPU memory. Increase `--workers` if the
instance has room for concurrent triangulations.

The trainer makes one optimizer update per state or D.C. graph and saves a
checkpoint after each complete pass. A resumed job continues from the last saved
pass. The 100-pass budget is a starting point. The profile
command measures step time and peak allocated GPU memory without writing a checkpoint.
The default HGI input has 64 dimensions, as in the paper. The downstream model
uses the entire HGI vector and still learns a 128-dimensional Matryoshka output.
`run_hgi_training.sh --width N` retrains at a different embedding width (a checkpoint
only resumes at the width it was started with); `--pool-chunk N` bounds peak GPU memory
during the attention-pooling step (default 131,072 -- lower it if a wider embedding runs
out of memory). Use `compare_inputs.py --a <MIND run> --b <HGI run>` for paired scores at
the shared prefix widths after both runs finish on the same buffered folds.

**Combining POI-distance and HGI (the final model's input).** `build_combined_cache.py`
concatenates the two caches into one flat feature vector (GEOID-aligned, same tracts),
POI-distance first:

    cd src/modeling
    python build_combined_cache.py \
        --cache ../../data/processed/poi_distance_features/poi_cache.npz \
        --cache ../../data/runs/<HGI job id>/embeddings/hgi_cache.npz
    # writes data/processed/poi_hgi_combined/combined_cache.npz (refuses to overwrite)

The team's cache (`s3://cs-230-data/processed/poi_hgi_combined/combined_cache.npz`) was
built by the notebook cell this script replaces; to confirm they match, run the same
command with `--compare <that file>`. It compares the arrays, not the file's SHA-256, which
differs on every write. Score the cache with `run_poi_baseline.py` (plain ridge; it accepts
any cache with a `kind` in its manifest) or `run_mlp.py --input-kind raw` (the Matryoshka
MLP on any flat cache, input width read from the cache itself). The full comparison of
inputs is in `src/notebooks/hgi_vs_poi_pertarget.ipynb`: at width 64, the combined cache
through the Matryoshka MLP is the strongest result there.

The adaptation follows [Huang et al.](https://doi.org/10.1016/j.isprsjprs.2022.11.021)
and the [HGI reference code](https://github.com/RightBank/HGI). It uses Overture basic
categories, state summaries for the city-level loss, and one shared encoder across
graphs. A tract without in-tract POIs can receive context from adjacent tracts. The
checkpoint exports one vector per home tract using the same final encoder weights.
Only POIs, boundaries, and tract identifiers are used to train HGI. The ACS labels
enter through the existing buffered-fold Matryoshka runner.

## Not here yet

Nothing. The held-out-PUMA evaluation (`heldout_eval.py`, below) ran once on 11/30
(`20261201-034421-heldout-eval-12bc24`; result in D9); D9 does not run it again.

## The held-out-PUMA evaluation (D9, #49)

The only step that reads the held-out PUMAs' targets, and it runs once. Every setting is
chosen on the CV folds from each method's own CV run (our size, probe alphas and epoch
count from the frozen model's run; the MIND ridge's gamma and alphas; the input ridge's
alphas; IDW's k), each method is refit once on the whole training pool, and the result
is scored on the held-out PUMAs against D9's rule (protocol in D9). On EC2, one job does
it all; by default it stops after the check, which reads no held-out target:

    source .venv/bin/activate
    tmux new -s h49 'bash src/modeling/run_heldout_eval.sh; sudo shutdown -h now'          # prepare + check
    tmux new -s h49 'bash src/modeling/run_heldout_eval.sh --final; sudo shutdown -h now'  # the evaluation

Or by hand, from CV runs already made:

    python heldout_eval.py --check --mlp <run_mlp.py run> --ridge-input <run_poi_baseline.py run> \
        --ridge-mind <run_ridge_baseline.py run, full width> --idw <run_coordinate_baseline.py run>
    python heldout_eval.py --final ...   # the same runs

`--final` refuses a second evaluation in the same `--out-root` unless `--rerun-reason`
says why (recorded; D9 reports both runs). Output in
`data/runs/<UTC>-heldout-eval-<id>/artifacts/`: `report.txt` (the verdict), `summary.csv`,
`comparisons.csv`, `regions.csv`, `distance.csv`, `per_target.csv`, `predictions.npz`, the
final model's checkpoint, `run_info.json`.

## Tests

    python test_modeling.py        # ridge, loader, correlogram, the baseline runner
    python test_mlp.py             # needs TensorFlow
    python test_compare_runs.py
    python test_transfer.py        # transfer_report.py's numbers and refusals
    python test_dims_to_90.py      # dims_to_90.py, seconds
    python test_heldout.py         # heldout_eval.py's statistics, selections and refusals
    python test_combined_cache.py  # build_combined_cache.py, seconds

Offline, about a minute each (`test_mlp.py` four or five); they write only to a temporary folder. The central test (R1)
compares every R^2 against a direct solve on the actual rows. Each guard was also checked
by breaking it on purpose and confirming a test fails.
