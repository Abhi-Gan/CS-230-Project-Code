# Glossary

The docs, code comments and commit messages use short IDs and project terms. This page
says what each one means and where it is defined.

## IDs

| ID | Meaning | Where |
|---|---|---|
| **D1-D17** | Design decisions, each with options, choice, reasons and (where run) the result | [`design-decisions.md`](design-decisions.md) |
| **U1-U6** | Decisions that were open in the original design notes, then moved to GitHub issues. U1 headline variables (now D15); U2 loss weighting (D12); U3 PUMA-grouped CV folds (C4, D14); U4 buffer size k (D14); U5 probe protocol (ridge probes on the frozen embedding); U6 defining success criterion (i), still open (issue #20) | `design-decisions.md`, GitHub issues |
| **A1-A8, B1-B2** | Source datasets (Census files, MIND weights) | [`data-inventory.md`](data-inventory.md) |
| **C1-C4** | Datasets we build: tract files, `variables.csv`, MIND cache, split file | `data-inventory.md` |
| **D1-D2 in the data inventory** | Optional datasets (section D of the inventory). **Not** design decisions D1 and D2 | `data-inventory.md` |
| **E1-E3** | Findings from the national ACS build | `data-inventory.md` |
| **#NN** | A GitHub issue or pull request | [Issues](https://github.com/Abhi-Gan/CS-230-Project-Code/issues) |
| **RQ1-RQ3** | Research questions: (1) which attributes are captured at which embedding sizes; (2) whether census supervision beats general Earth embeddings at equal size; (3) whether the embedding transfers to held-out variables and held-out places | Proposal, `context/submitted_reports/` |
| **Criteria (i)-(iv)** | Success criteria: (i) beat PCA and reduced-rank regression at equal size; (ii) lose little to fixed-size models; (iii) order variables by the dimensions they need, robust to spatial autocorrelation; (iv) generalize geographically, revised in D9 to "beat the size-free baselines on held-out PUMAs" | Proposal; D9, D16 |
| **R1, E3b, H1-H7, X1-X5, K1-K7, ...** | Labels of individual test cases inside the `test_*.py` files | The test files |

**Run ids** name every output folder under `data/runs/`:
`<UTC date-time>-<what>-<details>-<random suffix>`. For the MLP the details are
`w<input width>g<gamma>-<training-target variant>`, plus `heldout-<family>` for a
held-out-family rotation. Example: `20261130-051700-mlp-split-w286g1-pruned-0206b0` is
`run_mlp.py` on the split file's folds, a 286-d input at gamma 1, pruned targets. Ridge
runs are `ridge-<cv mode>`; `run_poi_baseline.py` runs take the cache's kind (e.g.
`poi_distance_hgi`).

## Geography and census data

| Term | Meaning |
|---|---|
| **Tract** | A census tract: the unit of every row (about 4,000 people). 83,763 in the contiguous US + DC; 82,708 after exclusions (C1). |
| **GEOID** | A tract's 11-character ID (state, county, tract). Always a string. |
| **PUMA** | Public Use Microdata Area: at least 100,000 people. Tracts nest within PUMAs, so PUMAs are the blocks for the test set, the CV folds and the bootstrap. Its ID here is state FIPS + PUMA code (7 characters). |
| **ACS** | American Community Survey, 2020-2024 5-year estimates. 26 tables pulled; every estimate has a margin of error. |
| **MOE, SE** | Margin of error (a 90% interval) and standard error, SE = MOE / 1.645. |
| **Coded median** | A median the Census reports only as an open-ended bound (e.g. "250,000+"). Kept, flagged, no SE. |
| **98xx tracts** | Special-land-use tracts (parks, bases, industrial areas), excluded even when populated (C1). |
| **Family** | One of three topic groups of tables: demographics, economic, housing, from the ACS Data Profiles (D13). |
| **Leaf / subtotal** | A table's finest cell / a sum of cells. Leaves, medians and density are training targets; subtotals are not. |

## Targets

| Term | Meaning |
|---|---|
| **Target** | One ACS variable the model predicts (a rate, a log median, or log density). 389 in all. |
| **Reliability** | 1 - mean(SE^2) / Var(y) over training tracts: the share of a variable's spread that is not survey noise. |
| **Pruned targets** | Targets with reliability below 0.3, or rare rates (mean under 1% and exactly zero in more than half the tracts). They get loss weight 0 and are never scored (D12). |
| **Main design** | Training on the targets left after pruning: 150 kept training targets (D12). The comparisons are "all" (389) and "reliability"-weighted. |
| **Headline variables** | 18 variables (6 per family) picked by fixed rules before any model result, reported one by one and averaged for the primary metric (D15). |
| **Evaluation-only target** | A headline subtotal: scored but never trained on (loss weight 0). There are 3. |
| **Moran's I** | Spatial autocorrelation of a variable over each tract's 8 nearest neighbors: high means smooth across space. |

## Splits

| Term | Meaning |
|---|---|
| **Held-out PUMAs** | About 10% of PUMAs (8,368 tracts), the test set. Read once, by `heldout_eval.py`. |
| **Buffer** | Each held-out tract's k = 8 nearest tracts, dropped from training so no training tract is a close neighbor of a test tract (D14). |
| **Training pool** | Every tract outside the held-out PUMAs and buffer (68,810 tracts). |
| **CV folds** | 5 PUMA-grouped folds over the training pool, used for every model choice. |
| **Fold roles** | Per fold, each training tract is `val` (scored), `gap` (the fold buffer: never fit on when validating that fold), `stop` (the MLP's early-stopping PUMAs), `stop_gap` (their buffer) or `fit`. Columns `fold0`-`fold4` of the split file. |
| **Fold buffer** | The same k = 8 buffer applied around each validation fold, so tuning faces the same gap as the test (D14). |

## Inputs and models

| Term | Meaning |
|---|---|
| **MIND** | A pretrained coordinate encoder: (lat, lon) to a 3072-d embedding with nested prefixes. The original input; now a baseline. |
| **Width, gamma** | For MIND inputs: how many of its dimensions are used (truncation), and the chunked penalty that down-weights later chunks (D5-D7). |
| **POI-distance features** | For each Overture Places category with at least 2,000 CONUS places, log(1 + mean km from the tract point to its 3 nearest places of that category). 222 features. |
| **HGI** | Hierarchical Graph Infomax (Huang et al., 2023): a self-supervised graph embedding of each tract's POIs, trained without census labels. We use width 64. |
| **Combined cache** | POI-distance features followed by HGI-64: the final model's 286-d input (`build_combined_cache.py`). |
| **Matryoshka MLP** | Our model: an MLP from the input to a D = 128-d embedding, with a linear head on each prefix (first m dimensions, m = 1, 2, 4, ..., 128) trained jointly (D1, D2). |
| **Prefix, m, ladder** | The first m dimensions of the embedding; the ladder is the set of m with a training head. |
| **Probes** | Ridge regressions fit on the frozen first m dimensions to score the embedding at every m from 1 to 128 (U5). |
| **Full-information MLP** | The same network with no bottleneck, predicting every target directly: an upper reference (D3). |
| **Chunked-penalty ridge** | Ridge on MIND with the gamma penalty: the MIND paper's baseline (D8). |
| **IDW** | Inverse-distance weighting on coordinates alone: each tract predicted from its k nearest training tracts (D8). |

## Metrics and statistics

| Term | Meaning |
|---|---|
| **Pooled R^2** | 1 - (sum of squared errors over folds) / (sum of each fold's variance around its own mean), per target. |
| **Held-out-fold alpha** | Ridge's alpha chosen per fold on the other folds. The number to report; the "all folds" choice is optimistic. |
| **D6 metric** | Area under the R^2-vs-log(m) curve over the ladder, averaged over targets. The tuning metric. |
| **Primary metric** | Equal-weight mean R^2 over the 18 headline variables (D9). |
| **Jackknife SE, paired** | Standard error from leaving out one fold at a time; "paired" means computed on the difference between two runs on the same folds. |
| **1-SE rule** | Among settings within one SE of the best, take the simplest (fewest parameters, most regularization, narrowest input). |
| **PUMA-block bootstrap** | Resampling held-out PUMAs with replacement to put an interval on a difference between methods (D9). |
| **Dims-to-90%** | The smallest m whose probe R^2 reaches 90% of a variable's best over all m (D16). |
| **m\*** | The widest prefix that every held-out-family rotation's loss constrains: 64 (D17). |
| **Reliability ceiling** | The R^2 of a model that knew every tract's true value, limited only by survey noise (D11 step 2d). |
