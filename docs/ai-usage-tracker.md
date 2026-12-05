Claude Code should automatically track AI usage for us to disclose here:

## 2026-11-07 — Claude Code (Sonnet 5), Abhi

- AWS setup: IAM user/policy design (scoped permissions, billing/self-tamper
  protections), EC2 launch steps, S3 bucket structure for the data pipeline.
  Documented in `docs/AWS-Setup.md`.
- Data organization: designed and reorganized the `data/` and S3 layout
  (`processed/ACS/`, `selection/`, `runs/`, `poc/`); fixed a path-anchoring
  bug across `src/data_retrieval/*.py` so scripts resolve the repo-root
  `data/` dir regardless of working directory. Documented in `data/README.md`.
- Wrote `src/poc/`: a proof-of-concept pipeline (download data from S3, train
  a small TensorFlow model, upload results back to S3) to validate the EC2 +
  S3 + IAM mechanics before real training exists.
- Debugging: diagnosed and fixed a `pip install` failure on EC2 caused by
  `/tmp` (RAM-backed, undersized) filling up from GPU-only dependencies on a
  non-GPU test instance; split `requirements-gpu.txt` out of `requirements.txt`
  to fix it structurally.
- Editing/organizing documentation across `README.md`, `docs/AWS-Setup.md`,
  and `data/README.md` (cross-reference links, removing redundant sections,
  clarifying stop-vs-terminate and tmux detach/reattach behavior).

## 2026-11-08 — Claude Code (Sonnet 5), Abhi

- Overleaf/GitHub documentation strategy: migrated the Overleaf notes doc
  (design decisions D1-D11, data inventory A-F) into `docs/design-decisions.md`
  and `docs/data-inventory.md`; converted the still-open decisions (U1-U6) and
  unowned work items into GitHub issues with `decision`/`implementation`/
  `analysis`/`optional`/`writing`/`infra` labels, blocking/sub-issue
  relationships, and milestone assignments (11/10 vs. 12/4); added issue
  links back into the Overleaf source and removed a table duplicated across
  two of its files.
- Wrote `src/data_retrieval/build_mind_cache.py` (MIND embedding cache),
  `build_splits.py` (test states / PUMA-holdout+buffer / state-grouped CV
  folds, C4), and `build_small_subset.py` (fast-iteration dataset
  subsetter). Found and fixed a path-convention bug in `build_splits.py`'s
  nearest-neighbor buffer computation (verified equivalence empirically
  against the original) and an empty-CV-fold edge case at small sample
  sizes.
- Diagnosed and fixed a regression on `main` introduced by a merge with a
  teammate's concurrent commit, where `build_mind_cache.py`'s documentation
  was silently dropped; deduplicated script-listing documentation that had
  drifted out of sync between `data/README.md` and
  `src/data_retrieval/README.md` into a single source of truth.
- Reviewed a teammate's addition of `check_mind_cache.py`, an extended
  `build_mind_cache.py`, and a new `src/modeling/` chunked-penalty ridge
  baseline (`data.py`, `ridge_cp.py`, `run_ridge_baseline.py`); found and
  fixed a real schema mismatch between `build_splits.py`'s output and
  `data.py`'s loader (`cv_fold` indexing and the non-train sentinel value),
  picked the better convention on the merits, and fixed it at the source
  rather than translating on read (PR #33).
- Added `.github/PULL_REQUEST_TEMPLATE.md`.

## 2026-11-09 — Claude Code (Sonnet 5), Abhi

- Issue #34 (PUMA-split rearchitecture): rewrote `build_splits.py` to drop the
  locked-test-state tier entirely and generalize CV fold assignment from
  state-grouping to PUMA-grouping; rewrote `data.py` to a single required
  split-file argument, deleting `make_dev_split()`, `read_test_states_file()`,
  `check_split_matches_lock()` and all lock-file plumbing; updated
  `run_ridge_baseline.py` (`--split-file` required, `--cv state` renamed to
  `--cv split`); deleted `pick_test_states.py`/`test_pick_test_states.py`
  (team decision to abandon locked-state holdout) and rewrote
  `test_modeling.py` against the new APIs (36/36 passing), catching a real
  default-mismatch bug (`data.py`'s target-weighting scheme defaulted to
  "uniform" instead of "table") along the way.
- Follow-up cleanup: removed `build_splits.py`'s now-unused `--fold-group
  state_fips` escape hatch and its CA/TX same-fold carve-out (no caller, no
  test coverage, no longer-needed comparison run) after confirming nothing
  in the codebase invoked it; tightened `build_small_subset.py`'s docstring,
  removing a stale reference to the deleted test-state-selection design.
- Updated `docs/design-decisions.md`'s "Global rule" and D9 (success
  criterion) to describe PUMA-based holdout instead of locked test states;
  replaced D9's "favors our model in >=4 of 5 test states" robustness check
  with a Census-region analogue (>=3 of 4 regions), since PUMA holdout has
  no per-state unit to check region-by-region robustness against.
- Regenerated `data/processed-small/splits/` and `data/processed/splits/`
  with the rewritten `build_splits.py`.


## 2026-11-09 — Claude Code (Opus 5.5), Anthony

- U4 buffer k (#28): wrote the residual-correlogram analysis that picks
  `build_splits.py --buffer-k`, following the rule in the Overleaf notes (U4).
  Added out-of-fold predictions to the D8 ridge (`ridge_cp.oof_predictions`),
  `src/modeling/correlogram.py` (neighbor ranks over all tracts, per-rank
  residual correlation, U2-weighted curve, k at a cutoff) and
  `src/modeling/buffer_correlogram.py` (the run, with k reported at cutoffs
  0.1, 0.05 and 0.2). `build_splits.py` now labels k as PLACEHOLDER only when
  `--buffer-k` is omitted.
- Interpretation choices made with the AI, to check: "neighbors" = the j-th
  nearest of all tracts (same as the buffer); per-rank Pearson correlation per
  target; the first rank below the cutoff is itself buffered (literal reading,
  one rank more conservative than the minimal buffer); ridge configuration =
  the highest weighted pooled R^2 on the random folds, alpha chosen on the
  other folds.
- Tests (`test_modeling.py` O1-O2, C1-C4, E6-E8): out-of-fold predictions
  against a direct solve, neighbor ranks against brute force, correlations
  against `np.corrcoef`, and a synthetic field with a known correlogram. Not
  yet run on the real data (no local data or AWS access in that session).

## 2026-11-09/10 — Claude (Opus 5.5, claude.ai), Cathy

- Variable selection and target side: Option B families in `acs_slice.py` (D13);
  `select_variables.py` (training tracts of the split only; found and fixed a bug where
  medians and density were never log-transformed, because `row.transform` on a pandas
  row is the `Series.transform` method; coded medians count as missing; 6 per family;
  breadth-first across tables, factored into `pick_family()`; rule 0 drops pruned
  targets); new `analyze_targets.py` (reliability, pruning flags, main design and
  evaluation set, Moran's I, the family clustering check). Decisions recorded in D12,
  D13, D15-D17; the team chose the options (Option B, pruning as the main design, coded
  medians as missing, 18 headline variables, fold buffers, deferring the family split).
- Reviewed a teammate's split, correlogram and MLP code: found the MLP runner crashing
  against the new loader, table weights contradicting D12 in the loss and reports, and
  the k correlogram pooling the held-out PUMAs (fixed: the pool is everything outside
  them, which doesn't depend on k).
- Fold buffers (D14): per-fold roles in `build_splits.py` (fold buffer, whole-PUMA
  early-stopping sets with their own buffer), exact per-fold exclusions in
  `ridge_cp.cross_validate`, loader validation in `data.py`, `run_common.py` shared by
  both runners, `run_mlp.py` / `mlp.py` reworked to use them, `check_splits.py` checks.
- Training-target variants (D12(b)): `target_variants.py`, `compare_runs.py` (paired
  jackknife, pre-registered decision rule); evaluation-only headline targets in
  `data.py`.
- Tests written and run offline on synthetic data (`test_target_analysis.py`,
  `test_splits.py`, `test_modeling.py`, `test_mlp.py`, `test_compare_runs.py`), each
  new guard also checked by breaking the code on purpose. Not run on the real data
  (no data access in these sessions).
- Docs: `design-decisions.md`, `data-inventory.md`, both READMEs, `docs/README.md`;
  factual updates to the milestone draft's method description (no results or
  interpretation written).

## 2026-11-09/10 — Claude Code (Sonnet 5), Abhi

- Fixed `mlp.py`/`run_mlp.py`/`test_mlp.py` (PR #37) against a teammate's `mlp v0`
  push that was itself written against the pre-#34 `data.load_dataset()` signature and
  grouped early stopping/CV by `state_fips`: renamed the early-stopping grouping from
  `states`/`inner_states` to `pumas`/`inner_pumas` (PUMA early stopping is meant to
  mirror the held-out-PUMA evaluation gap, not a state one), dropped the dead
  `--test-states-file`/`--dev-test-states` args, rewrote `test_mlp.py`'s runner tests
  against a real split file, and fixed an unrelated `np.trapezoid`/NumPy-version bug
  blocking verification. Reviewed a teammate's buffer-k PR (#36) for regressions
  against #34; found none.
- `src/modeling/README.md`/root `README.md`: added an EC2 training playbook
  (`run_training.sh`, mirroring `run_poc.sh`'s tmux + chained-shutdown pattern) and
  tightened the modeling README's prose. Rebuilt both after a teammate's large (27-file)
  direct-to-`main` push (target analysis, D14 per-fold roles, training-target variants)
  landed concurrently and changed `run_ridge_baseline.py`/`run_mlp.py`'s CLI; verified
  no conflict with the merged mlp.py fix.
- `data/README.md`'s "Data Generation" table had `select_variables.py` running before
  `build_splits.py`, but `select_variables.py` now reads `analyze_targets.py`'s pruning
  list, which needs the split first; reordered it and added the missing
  `analyze_targets.py`/`check_splits.py` rows (PR #40). Fixed a draft
  `build_data_from_scratch.sh` that had no shebang/exec bit, only ran from one cwd, had
  no error handling (a failed early step would still reach the shared S3 upload with
  bad data), and uploaded to a placeholder bucket; verified the fix with `python`/`aws`
  stubbed out.
- Diagnosed a stale EC2 instance before a training run: traced an `analyze_targets.py`
  refusal to `acs_slice.py`'s family-dict fix invalidating `acs_national.py`'s
  whole-file resumability hash, confirmed via diff that only 4 tables' family labels
  (not the exclusion threshold) had changed, and caught a stray `--buffer-k 9` split
  predating the tuned default of 8. Verified `build_splits.py`/`analyze_targets.py`/
  `check_mind_cache.py`'s real output against the project's own documented invariants
  (partition sums, the ~38% table-loss-share figure in D12) before green-lighting the
  training job.
- Moved `src/test_mind_usage.ipynb` to `src/notebooks/` and updated its two references.
- Report-writing help: wording and simplification passes on the partitioning-section
  paragraph, the held-out-PUMA-with-buffer method paragraph, and a results-table
  caption, plus a quantitative decomposition of the split/split-nobuffer/random $R^2$
  gap (not committed to this repo).
- Wrote `src/notebooks/explore_data.ipynb` (visualizes the held-out-PUMA/buffer/train
  split), plus a follow-up legend fix.

## 2026-11-20 — Claude Code (Opus 5.5), Anthony

- MLP ceiling check: added the full-information MLP (D3; `mlp.FullInfoMLP`, no embedding
  bottleneck, scored on its own validation predictions) as `run_mlp.py --full-info`, and
  `src/modeling/ceiling_check.py`, which compares ridge on full MIND, the full-information
  MLP and the Matryoshka probe on the same folds with paired fold-jackknife SEs, to tell
  whether a better MLP or the MIND embedding limits R^2. Added the full-information run to
  `run_training.sh`. Tests in `test_mlp.py` (U12-U14, E8-E9b): scoring against a hand
  computation, the model learning a known nonlinear signal, end-to-end runs and the
  check's refusals. Not yet run on the real data.
- Ran the ceiling check on the real data with Anthony (full-information MLP 0.158, ridge
  0.168, Matryoshka probe 0.174 R^2) and read the three ridge CV comparisons (random 0.262,
  split-nobuffer 0.184, split 0.168) to separate overfitting from spatial shift.
- Multi-point MIND input (D10): wrote `src/data_retrieval/build_multipoint_cache.py`
  (population-weighted mean of MIND over 2020 block-group centers of population; tracts
  without one keep their single point; a drop-in cache for `--cache`),
  `src/modeling/compare_inputs.py` (paired comparison of two runs differing only in their
  input, for D10's switch gate), data inventory A2b/C3b and README sections. Tests:
  `test_multipoint_cache.py` (M1-M6, synthetic block groups incl. the Connecticut remap,
  stand-in MIND) and `test_mlp.py` E10. Not yet run on real data; the block-group file's
  column names are assumed from the tract file's format.
- Read the multi-point run's log and outputs from S3 and compared the caches: the
  multi-point embeddings differ from the single-point ones by about 0.001 SD per tract
  (nearest tracts differ by about 0.04 SD), and ridge moved from 0.1679 to 0.1680.
  Found and fixed a column swap in `compare_inputs.py`'s table (test E10c).
- Recorded the team's decision (keep the single point) as D10's result in
  `docs/design-decisions.md` and the data inventory (A2b/C3b, D1).
- Capacity sweep: wrote `src/modeling/capacity_sweep.py` (D6 metric and jackknife SE
  per architecture, selection by the 1-SE rule as in D6, CSV/report/SVG plot) and
  `run_capacity_sweep.sh` (8 architectures on EC2, then the selection), following the
  team's plan to select by the rule rather than by eye; `run_mlp.py` now records n_params.
  Tests U15, E11, E11b in `test_mlp.py`. Documented in the modeling README and D11.
- (11/23) Anthony ran the sweep on EC2; Claude downloaded it, recomputed the selection
  locally (same result), moved an overlapping plot label, and recorded the result in D11
  (512,512 selected; the curve is flat within about 2 SE).
- (11/23) Made 512,512 the default. Generalized `capacity_sweep.py` to other settings
  (`--vary`: the most dropout/weight decay within 1 SE, the best learning rate, D6's
  input rule) and wrote `run_tuning_sweep.py` (D11's sequential stages, reusing runs with
  matching settings via the new `run_mlp.py --print-settings`). Tests U16 and E12. The
  team chose to run D11's tuning next; the stage values and rules were proposed by Claude
  and are recorded in D11 (step 2c).
- (11/24) Anthony ran the tuning sweep on EC2; Claude recomputed every stage's selection
  locally (same results), added paired comparisons against full width, fixed overlapping
  plot labels, and recorded the result in D11 (w128, dropout 0.3, weight decay 1e-2).
- (11/25) The team adopted the tuned settings; Claude made them `run_mlp.py`'s defaults and
  made the tuning sweep's input stage always search the whole MIND width.
- (11/25) Claude proposed and built `reliability_ceiling.py` (D11 step 2d): each target's
  R^2 ceiling from the ACS standard errors, on the scores' own folds and SST, set against
  runs, with tests U17 (synthetic noise of known size) and E13 (hand computation, refusals).
  The estimator and the reading rule are recorded in D11; not yet run on real data.

## 2026-11-25 — Claude Code (Sonnet 5), Abhi

- Fixed two stale-copy bugs found while chasing a tract-count mismatch: the team's
  S3 `processed/splits/` was the pre-correlogram k=9 split (correct k=8 split only
  ever existed on EC2's local disk; pushed it to S3), and `processed/target_analysis/`
  had never been pushed to S3 at all (pushed it from EC2).
- Merged the capacity-sweep/multi-point/ceiling-check stack into `main` (#55):
  #53 and #54 had been merged into their stacked intermediate branches instead of
  being retargeted to `main` first, so their commits never actually landed; opened
  a corrective PR from the tip of the stack to pick up everything still missing.
- Wrote `src/modeling/predict_tracts.py`: per-tract predictions from a finished
  `run_mlp.py` run's checkpoints (no retraining), for error analysis (maps, area
  correlation, family slices) the run's own aggregated `scores.npz` can't answer.
  Used it (`src/notebooks/check_outputs.ipynb`) to find a moderate relationship
  (Spearman rho ~ -0.5) between tract area and squared error.
- Coordinate-only baseline (D8, #48): wrote `src/modeling/run_coordinate_baseline.py`
  (inverse-distance weighting on (lat, lon) alone, no MIND; k tuned per target by
  reusing `ridge_cp.py`'s selection/jackknife machinery with k standing in for ridge's
  alpha) and ran it on the production split. Validation R^2 0.1616 +- 0.0038, close to
  ridge-on-full-MIND's ~0.168-0.174 (within noise of this run's own SE) -- MIND does
  not clearly beat raw location by more than noise. Added a leave-one-out
  training-side number (each fit tract predicted from its k nearest other fit tracts,
  never itself): 0.3608 +- 0.0012, a large gap from validation for a MIND-free method
  -- evidence the held-out-PUMA generalization gap is a geographic-extrapolation
  problem inherent to the task and to D14's fold buffer, not specific to MIND's
  representation. Recorded as D8's result in `docs/design-decisions.md`. PR #56.
  No dedicated unit tests yet; reuses `ridge_cp.py`'s already-tested scoring functions
  rather than reimplementing them.

## 2026-11-25 — Codex, Abhi

- Adapted Huang et al.'s HGI architecture and loss into a shared encoder trained
  across state and D.C. graphs. Implemented Overture-to-tract graph construction
  with a configurable cross-border POI halo, sparse graph operations, batched
  attention pooling, and precomputed hard-negative candidate IDs. Chose state
  summaries for the global contrastive term and Overture basic categories for
  POI inputs. Added checkpoint resume and export into the existing tract cache
  format, then integrated HGI inputs with buffered-PUMA Matryoshka evaluation.
- Ran a synthetic graph-to-Matryoshka smoke test on 480 tracts including a
  checkpoint restart, and a CPU graph-build and embedding-export pilot on
  205 D.C. tracts using real Overture and Census data. The existing MLP and
  modeling suites passed (34/34 and 59/59). No EC2 or nationwide run completed.
- Added the EC2 HGI job wrapper and documented the S3 inputs and launch command.
  Tested the wrapper with simulated training and S3 commands, including graph
  reuse, training failure, checkpoint resume, and upload failure. No instance
  was launched or shut down during testing.

## 2026-11-26 — Claude Code (Sonnet 5), Abhi

- Added training-side (in-sample) R^2 reporting to `run_mlp.py`, reusing
  `ridge_cp.cross_validate`'s `include_train` option added earlier; factored the
  validation/training report-line loops into one shared `probe_curve_lines` helper.
- After Abhi trained HGI on EC2 (PR #60), diagnosed why it underperforms the POI-distance
  baseline: read the HGI paper directly to check specific design claims rather than
  assume them, then built `src/notebooks/hgi_vs_poi_pertarget.ipynb` with real executed
  per-target, per-density, and geographic diagnostics (mirroring `check_outputs.ipynb`'s
  conventions). Found the shortfall is selective (worst on race/language/migration
  composition and median home value, not uniform), and -- contrary to the initial
  hypothesis -- gets *worse* in dense tracts, not sparse ones (Spearman rho = 0.256),
  consistent with a fixed-width embedding running out of room in POI-dense areas rather
  than the GCN having too little to work with in sparse ones.
- Fixed `run_poi_baseline.py`'s run-id/report labeling, hardcoded to "POI" even when
  scoring a different cache (e.g. HGI): now reads the tag and label from the cache's own
  `manifest["kind"]`.
- Widened HGI to 256 dimensions to test an information-bottleneck hypothesis; hit a CUDA
  OOM on EC2. First fix (chunking the attention-pooling forward pass) was verified
  correct on synthetic CPU data but proved insufficient on the real GPU run -- it only
  bounded forward-only memory, since `torch.utils.checkpoint`'s backward recompute still
  needed every chunk's activations alive at once. Diagnosed this from the second
  traceback (now inside `.backward()`, not the forward `pool()` line) and implemented the
  correct fix: checkpointing each pooling chunk individually (`train_hgi.py`), mirroring
  the existing `pair_loss` chunking pattern already in the file. Re-verified forward and
  gradient equivalence (float32 ~3e-7 relative, float64 ~1e-14, confirming pure rounding)
  including nested inside the outer `encode()` checkpoint, plus an empty-tract edge case.
  Renamed `--pool-batch` to `--pool-chunk` per feedback (it's deterministic chunking, not
  stochastic batching). PR #61.
- Rewrote `run_hgi_training.sh`'s argument parsing (a rigid two-token shape accepting
  only one of `--resume`/`--width`) into a proper flag loop supporting `--resume`,
  `--width`, and `--pool-chunk` in any combination; verified directly via a temp copy of
  the script. Pushed the initial `--width` addition directly to `main` instead of via
  PR -- a process mistake, corrected for the rest of this session (all further HGI
  changes went through PRs #61/#62).
- After Abhi reran HGI at width 256 (fixed), extended the per-target notebook: a
  combined POI+HGI cache test (concatenate both, re-score with `run_poi_baseline.py`,
  no retraining) found HGI carries real complementary signal at width 64 (0.2591, 0.2510
  alone -> 0.2899 combined) but destabilizes at width 256 (0.2899 -> 0.2221, jackknife SE
  up ~14x). Traced this to two of five folds collapsing specifically for the combined
  cache while POI-distance alone stayed stable on the identical folds -- a held-out-fold
  alpha-selection instability from collinearity between the two feature blocks at a wider
  second input, not a genuine loss of signal.
- Ran `run_coordinate_baseline.py` again for IDW-on-raw-(lat,lon) context (reproduced the
  already-documented D8 result exactly: 0.1616 validation, 0.3608 leave-one-out training,
  PR #56) and added `run_mlp.py --input-kind raw`, a third option alongside `mind`/`hgi`
  for any flat embedding cache (unit-scaled, width read from the cache's own array, no
  manifest contract required) -- `--input-kind hgi` and the MIND path both reject a
  cache of this shape outright (a hard `chunk_edges`/manifest-key error, not a silent
  mismatch). Used it to run the Matryoshka MLP on the combined POI+HGI-64 cache: 0.3803
  validation / 0.4649 training R^2, the best result in the project so far, beating plain
  ridge on the identical input by 0.09 R^2 and revising the apparent ~0.3 training
  ceiling (which turned out to be the ceiling of what either representation, or a linear
  combination of them, could resolve -- not of the information available).
- Reorganized the notebook for team handoff: a documented setup section (which S3
  artifacts a fresh clone needs and the exact pull commands), explicit HGI-64-vs-HGI-256
  labeling throughout (variable and column renames, chart/axis titles), reordered
  sections into a coherent narrative, and a closing summary of what's established and
  open next steps. Committed `predict_tracts.py` and `check_outputs.ipynb` alongside it
  (both finished from the 11/25 work above but never actually committed) since the new
  notebook's diagnostics follow their conventions directly. Updated the modeling README
  (new table rows, the `--width`/`--pool-chunk` flags from PR #61 that were never
  documented, the new `--input-kind raw` option). PR #62.
- Uploaded the new combined-cache MLP run to S3
  (`s3://cs-230-data/runs/20261126-161928-mlp-split-w286g1-pruned-ef2c3b/`).

## 2026-11-26 — Claude (Opus 5.5, claude.ai), Cathy

- Reviewed the repo, issues and Abhi's HGI/POI notebook for context, and proposed the
  held-out-family protocol now recorded in D17 (rotations, the comparison width m*, the
  comparisons and the reading rule). Flagged that under pruning every rotation trains
  fewer than D = 128 targets (71/118/111), which led to comparing at m* = 64 rather than
  m = 128. Cathy approved implementing it; the protocol was fixed before any
  held-out-family run.
- Added `run_mlp.py --holdout-family F` (`target_variants.holdout_weights`): F's loss
  weights set to 0 in the training and early-stopping loss, F kept in the evaluation set;
  recorded in the run's settings (only when used, so existing runs and the tuning sweep's
  reuse matching are unchanged), run id and `run_info.json`. Guards so rotations can't be
  mixed with all-families runs in `compare_runs.py`, `compare_inputs.py`,
  `capacity_sweep.py` and `ceiling_check.py`.
- Wrote `transfer_report.py` (D17's table, paired jackknife SEs, reading rule, curves,
  headline variables, per-variable max-|rho| analysis with table-resampled intervals, SVG
  plot) and its refusals.
- Tests: `test_transfer.py` (11; every reported number against a hand computation on
  hand-made run artifacts, 13 refusals, the Spearman and bootstrap statistics against
  scipy and a reference loop, the data-path rule) and `test_mlp.py` H1-H7 (end to end on a
  synthetic repo with a flat cache: three rotations, ridge and the report; permuting the
  held-out family's values leaves every trained weight and every epoch's loss
  bit-identical, while the same permutation changes the all-families model; an --all run
  from another machine). Existing suites unchanged and passing.
- Mutation checks: 17 deliberate breaks of the new safeguards, all caught. Two only after
  strengthening a test: T2 couldn't tell the smallest from the largest rotation count,
  and H2 missed an early-stopping loss that ignored the loss weights (with 3 epochs the
  restored epoch happened not to change), now caught by comparing every epoch's losses.
  Not covered by a mutation: `run_mlp.py`'s refusal when none of F's targets is in the
  evaluation set (unreachable with the synthetic fixture).
- Audit pass (Cathy asked for a full re-check): found that the per-variable step read
  --all's recorded data paths, which for a run made on another machine don't exist, so it
  fell back to the repo's default MIND cache and crashed with a raw traceback when the
  files didn't load. It now reads the paths the local rotations recorded first and
  refuses cleanly (tests T6, A4, H7; A4 confirmed failing on the old code). Also aligned
  the report's table columns and fixed stale comments and docs (the Global rule, D17's D13
  reading, the plot description, test runtimes).
- Updated D17, D2 and the Global rule in `docs/design-decisions.md`, `docs/README.md` and
  the modeling README. Nothing was run on the real data.
- (11/26, after Cathy ran the tests on her Mac) H7 failed there: macOS temp folders sit
  behind a symlink (/var -> /private/var) and run_mlp.py records its default paths
  resolved, so H7's plain path comparison failed although both named the same file. Fixed
  the test to compare resolved paths (reproduced on Linux with a symlinked TMPDIR: fails
  before, passes after); the code under test was unchanged.
- (11/26) The laptop download of the 529 MB tract file failed, so the D17 runs moved to
  EC2: wrote `src/modeling/run_transfer_d17.sh` (download, SHA-256 check against Abhi's
  reference run, the five runs, the report, uploads, logs always uploaded). Tested end
  to end against a stand-in for the aws CLI on synthetic data, including a changed input
  (stops before training) and a missing one (stops at the download).
- (11/27) Cathy ran `run_transfer_d17.sh` on `cs-230-gpu`; it finished (inputs matched
  Abhi's 11/26 run, which the all-families run reproduced exactly). Claude checked the
  report's numbers, read them by D17's fixed rule (all three families beat ridge) and
  D13's (disagreement: transfer across topic groups sharing one dominant factor), and
  drafted D17's result entry, the report's table and paragraph, and the PR comment.
- (11/27) #49, the held-out-PUMA evaluation (D9), built but not run. Claude proposed the
  protocol (now in D9: ridge on the same input as a third required baseline, each
  method's settings from its own CV run, one refit on the whole training pool for the
  median CV best epoch count, the R^2 convention, the bootstrap and region rule) and
  Cathy approved it; the protocol was fixed before any held-out result. Claude wrote
  `heldout_eval.py`, `ridge_cp.fit_predict`, `mlp.train_fold(fixed_epochs=...)` and the
  EC2 job `run_heldout_eval.sh`; tests `test_heldout.py` (11) and `test_mlp.py` X1-X5,
  including that every method's held-out predictions are bit-identical whatever the
  held-out targets are. The EC2 job was tested against a stand-in for the aws CLI.
- (11/29) `heldout_eval.py --check` on the real runs refused them: no headline variable
  was scored. Claude traced it to step 7 of the data pipeline (`select_variables.py
  --write-variables`) never having run on the shared build; Cathy ran it on EC2 (D15's
  fixed rule, training tracts only), Claude checked the 18 against D15's rules, and the
  flagged `variables.csv` went to S3 (old file kept). The frozen model's seed-0 CV run
  was rerun with it (`…0206b0`, the new reference for #49); D9, D15 and
  `run_heldout_eval.sh` updated. Still no held-out target read.

## 2026-11-27 — Claude Code (Opus 5.5), Anthony

- Reviewed the open issues with Anthony and recommended #52 (seed stability) then #47
  (dims-to-90% vs Moran's I) before the one-time held-out-PUMA evaluation (#49).
- Wrote `src/modeling/dims_to_90.py` (dims-to-90% per variable from `run_mlp.py` runs;
  Kendall tau between seeds against #20's 0.6 bar; Spearman and partial Spearman against
  Moran's I with table-resampling intervals; #20's proposed autocorrelation control made
  concrete as residual SD vs seed-to-seed SD) and `src/modeling/test_dims_to_90.py`
  (22 tests: hand cases, planted curves end to end, every refusal). Documented it in the
  modeling README and D16. Nothing was run on the real data; the reading of the results
  and the confirmation of criterion (iii)'s definition are the team's.
- (11/27) Anthony ran `dims_to_90.py` on EC2 (`20261127-213128-dims-to-90`). Claude checked
  the report on S3, summarized the per-target file (ranges and family medians), and
  drafted D16's result entry by the rules fixed beforehand: seed stability passes (tau
  0.87), no dims-vs-smoothness relation (Spearman -0.06, interval spans 0), #20's control
  passes. Claude also drafted the #52/#47 issue comments.

## 2026-11-30 — Claude (Opus 5.5, claude.ai), Cathy

- #49's one-time held-out-PUMA evaluation: Cathy ran `run_heldout_eval.sh --final` on
  `cs-230-gpu` from main (`3e8abb5`) after the team confirmed the setup. Claude checked the
  run against the plan reviewed beforehand, read it by D9's fixed rule (criterion (iv)
  met: ours beats all three baselines on the bootstrap and in all four regions), and
  drafted D9's result entry, the issue comment and the report text. Nothing chosen after
  seeing the result.

## 2026-12-04 — Claude (Opus 5.5, claude.ai), Cathy

- Public-release preparation, reviewed by Cathy. Claude read every doc and the code they
  describe, installed `requirements.txt` in a fresh Python 3.12 venv, and ran all 10
  non-TensorFlow test suites (197 tests, all passing) before changing anything.
- Removed from the public tree: copies of Ed forum posts (other students' names,
  course-internal links), the course template zips, raw chat screenshots, a stale S3
  screenshot, and an unused screenshot showing a teammate's IP address. Redacted the AWS
  account ID, username and ARN in four console screenshots and in `docs/AWS-Setup.md`
  (now placeholders, marked as team infrastructure).
- Rewrote `README.md` (problem, held-out result with caveats, the switch from MIND to
  POI + HGI-64, model, pipeline, quickstart, reproduction from public sources with the
  commands taken from the job scripts, status, conventions, sources). Added
  `docs/glossary.md`; rewrote `docs/README.md` as a reading order; added `context/README.md`.
  Fixed stale content checked against the code: `data-inventory.md` A1's family list
  (contradicted `TABLES` in `acs_slice.py` and D13), its "provisional" and "not yet decided"
  notes, `design-decisions.md`'s "D1-D11" header, and `data/README.md`'s folder list and
  S3-only instructions. Verified the HGI citation and its reference code's license (MIT)
  against the paper's record and the repository.
- Added `src/modeling/build_combined_cache.py`, the script form of the notebook cell that
  built the final model's 286-d input, and `test_combined_cache.py` (8 tests: equal to the
  notebook's code copied verbatim, the refusals, overwrite protection, `--compare`, a load
  through `data.load_dataset()`). Mutation-tested: 9 deliberate breaks, all caught; one
  (dropping the float32 cast) first went unnoticed, which led to an added all-float16 case.
- Found while verifying the README: the POI and HGI feature code (`build_poi_cache.py`,
  `build_hgi_graphs.py`, `train_hgi.py`) has no tests; the README now says so rather
  than claiming every component is tested.
- Checks after the edits: all 11 suites pass (205 tests); every relative link and anchor
  in the markdown resolves; no invisible-Unicode characters in the touched files. Not
  verified here: `test_mlp.py` (TensorFlow), the Mermaid diagram's rendering on GitHub,
  anonymous access to Overture's bucket, the git history and the GitHub issues.
