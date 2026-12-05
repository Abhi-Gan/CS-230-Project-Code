# Design decisions

Migrated from the team's design notes. D1-D11 keep the numbering used there and in
commit/PR references; D12-D17 were added here. Still-open decisions are tracked as GitHub
issues, not in this file. New to the project? Read the [Summary](#summary) table, then
any entry it points you to; [`glossary.md`](glossary.md) explains the IDs (D, U, A-F,
C) and terms such as fold buffer, headline variable and dims-to-90%.

Each entry lists the options considered, the choice and why, and, where it has run, the
result. Results are recorded with their run ids; the runs themselves are in the team's
S3 bucket.

**Global rule.** Every model and design choice below uses only training tracts
(outside the held-out PUMAs and their buffers, see U4), validation folds (PUMA-grouped
cross-validation with fold buffers, see U3 and D14) and training-family targets. The
held-out PUMAs are used once, at the end. A rotation's held-out variable family (D17) is
never used for any model or design choice: it is scored once per rotation, on the
validation folds, and only reported (the main model trains every family). Pruned targets (D12) are never
trained on or scored, in validation or test. Variable selection (U1) is the one
step that uses every family, and it uses only data properties on training tracts, never
model results. The buffer size k (D14) is the one step that also uses buffer tracts,
because the buffer itself depends on k; it never uses the held-out PUMAs. These rules are fixed before any experiment is run. Decisions not yet
made are tracked as GitHub issues (U1-U6).

## Summary

| Decision | Choice |
|---|---|
| D1 Prefix ladder | Train $m \in \{1,2,4,\ldots,128\}$, uniform $w_m$; probe every $m$ |
| D2 Output width | $D = 128$ |
| D3 Predict-then-compress | Cut from scope (11/24): not in the milestone report's remaining-work plan; no code, no tracking issue |
| D4 MIND reconstruction | Pre-registered ablation (stretch goal) |
| D5 Input width | Sweep $\{64,\ldots,3072\}$ as a core experiment |
| D6 Input selection | 1-SE rule within two families, on PUMA-grouped validation |
| D7 Input regularization | Chunk rescaling by $\gamma^{-j/2}$ + AdamW; $\gamma$ sweep always run |
| D8 Baselines | Chunked-penalty ridge on MIND; coordinate IDW with tuned $k$; IDW result (11/25): validation 0.162 vs ridge's ~0.17, within noise; training (leave-one-out) 0.36, a large train/val gap pointing at geographic extrapolation, not MIND specifically |
| D9 Success criterion (iv) | Beat size-free baselines on held-out PUMAs (paired test); primary metric over the 18 headline variables while D17 defers the family split. Protocol for #49 fixed 11/27 (before any held-out result): ridge on the same input added as a required baseline; each method's settings from its own CV run; one refit on the whole training pool; run once (`heldout_eval.py`). Result 11/30: criterion (iv) met, headline R^2 0.650 vs 0.523 / 0.298 / 0.287, all 4 regions |
| D10 Point per tract | 2020 population-weighted centroid; multi-point tested 11/20, not adopted (+0.0001 R^2) |
| D11 Staging | Time one run; tune sequentially with all families trained (D17) |
| D12 Loss weighting | Uniform across targets; main design trains on the pruned targets (comparisons: all 389, reliability-weighted); pruned targets never scored; inverse-variance deferred |
| D13 Target families | Option B: the ACS Data Profiles; data-driven clustering as a robustness check only |
| D14 Buffer size k (U4) | Residual correlogram, cutoff 0.1, on every tract outside the held-out PUMAs; k = 8; the same buffer around every CV fold and early-stopping set |
| D15 Headline variables (U1) | 18 (6 per family) by fixed rules: missingness incl. coded medians, reliability, redundancy, Moran's I thirds, breadth-first tables; subtotals scored as evaluation-only targets |
| D16 Dimensions vs. smoothness | Dims-to-90% against Moran's I over the kept training targets; Spearman, partial on reliability, tables resampled; result (11/27): stable across seeds (tau 0.87), but no relation to Moran's I (Spearman -0.06 [-0.44, +0.09]) |
| D17 Family split | Main model trains every family; held-out-family rotations (protocol fixed 11/26, before any run): loss weight 0 on one family, probes at the widest prefix every rotation constrains (64 under pruning), against ridge on the same input. Result 11/27: all three beat ridge (+0.035 to +0.041 R², 84-91% of the all-families R² retained) |

## A. Output embedding

### D1. Prefix ladder (sizes $m$ supervised by the Matryoshka loss)

- **Options:** $\{64,\ldots,2048\}$ (method section); $\{32,\ldots,2048\}$ (problem
  description); geometric from 1: $\{1,2,4,8,16,32,64,128\}$.
- **Chosen:** train heads at $\{1,2,4,8,16,32,64,128\}$ with uniform weights $w_m = 1$;
  fit ridge probes at *every* $m$ from 1 to 128.
- **Why:** RQ1 and the dims-to-90% analysis need resolution at small $m$. Dense
  evaluation gives dims-to-90% more than 8 possible values for the Moran's I
  correlation. Uniform weights are the Matryoshka default; in the idealized limit
  weights do not matter, because the top-$m$ principal subspaces are nested and every
  prefix reaches its optimum at once.
- **Revisit if:** the 128-prefix trails the fixed-size 128 model by more than the error
  bars on validation -> down-weight the 1-4-d heads.
- **Note:** the 1-d prefix will approximate the first principal component of the
  predicted targets (likely an urban-rural axis); interpret it from data.

### D2. Output embedding width $D$

- **Options:** 2048 (current); $D = V$ (number of training targets); 256; 128; 64.
- **Chosen:** $D = 128$.
- **Why:** a linear head $W_m z_{1:m}$ to $V$ targets has rank $\le V$, so prefixes
  beyond $V$ are unconstrained by the loss. This rules out 2048 and anything above $V$.
  The national build has $V = 389$ targets, and under the current family assignments at
  least 181 remain in any family rotation, so 128 is below $V$ everywhere. 64 risks
  cutting real signal before we have measured anything. 128 is also above the likely
  predictable rank (ACS variables are highly collinear).
- **Recheck under Option B (D13) and pruning (D12):** the per-rotation counts above were
  computed under the provisional families. With the family split deferred (D17), the
  model trains on every family's kept targets; `analyze_targets.py` reports the count,
  and the main design falls back to all targets if it is below $D$ (D12(b)).
- **Rotations (11/26):** under pruning, holding out one family leaves 71, 118 or 111
  training targets, all below $D = 128$. $D$ stays 128 (the rotations must be the main
  model with only the loss weights changed); D17 instead compares transfer at the widest
  ladder prefix no wider than every rotation's count, where each rotation's loss checks
  every direction of the prefix.
- **Revisit if:** the predict-then-compress validation curve (D3) is still rising at
  $m = 128$ -> raise $D$, but not above the smallest per-rotation target count (181
  under the current families), since prefixes beyond $V$ are unconstrained. Not
  raw-target PCA at 99% variance (inflated by sampling noise); not reduced-rank
  regression (linear rank only).
- **Revised 11/24:** D3 is cut from scope (no predict-then-compress curve will exist),
  so this revisit condition does not apply unless D3 is revived.

### D3. Predict-then-compress baseline

- **Options:** include; skip.
- **Chosen:** include. Train the full-information MLP (MIND -> all targets, no
  bottleneck), fit PCA to its training-tract predictions in the same standardized,
  weighted target space as the loss (weighting pending U2), project to $m$ dims, and
  probe it exactly like $z_{1:m}$.
- **Why:** isolates whether nesting adds anything beyond nonlinear regression. Nearly
  free: the full-information MLP is needed anyway as the upper reference.
- **Expectation:** a near-tie. In the idealized limit the nested optimum is the ordered
  principal components of the predictions (Rippel et al., 2014; reduced-rank regression
  is the linear case). Our contribution rests on the analyses (RQ1-3), not on Matryoshka
  beating this baseline.
- **Revised 11/24, cut from scope:** not in the milestone report's "Remaining work"
  plan (tune the MLP; the D12(b) target-weighting comparison; dims-to-90% vs. smoothness;
  the coordinate-only baseline; one held-out-PUMA eval), and no code or GitHub issue
  implements it. Treat as dropped for the final report unless revived with its own issue.

### D4. MIND-reconstruction term

- **Options:**
  - census-only ($\lambda = 0$)
  - census + reconstruction from the start
  - add it if held-out-family transfer is weak -- *rejected*: tunes on the test
    variables
  - add it if tables held out inside the training families transfer poorly --
    *rejected*: within-family transfer is too easy, so it would rarely fire
  - pre-registered ablation reporting both variants
- **Chosen:** pre-registered ablation (stretch goal). Report $\lambda = 0$ and
  $\lambda > 0$, both at the same $D$ (D2), so only one factor differs.
- **$\lambda$ rule:** the largest $\lambda$ on a log grid whose validation score (D6
  metric) is within 1 SE of $\lambda = 0$. If no $\lambda > 0$ qualifies, report that as
  a result; do not enlarge $D$ after seeing it.
- **Why:** choosing $\lambda$ uses no transfer information, and holding census
  performance fixed attributes any change in transfer to reconstruction.

## B. MIND input and baselines

### D5. Role of the MIND input width

- **Options:** full 3072 only; a fixed truncation chosen in advance; sweep.
- **Chosen:** sweep MIND's nested widths $\{64, 128, 256, 512, 1024, 2048, 3072\}$ as a
  core experiment; never below 64.
- **Why:** in MIND's socioeconomic results (MIND paper), full MIND beats the 128-d
  prefix at 2-degree blocks ($R^2$ 0.379 vs. 0.347) but loses at 10-degree blocks (0.133
  vs. 0.173). PUMA holdouts likely fall in between, and buffered tracts behave like
  random folds, so the best width cannot be predicted. MIND degrades below 64 dims.
  Cheap: cache MIND once, then truncate.

### D6. Selecting the input configuration

- **Options:** pick on held-out PUMAs (*rejected*: leakage); best validation score;
  1-SE rule.
- **Chosen:** two families, not crossed (as in the MIND paper), 11 configurations in
  total:
  - truncation: 7 widths at $\gamma = 1$ -> smallest width within 1 SE of the family's
    best
  - penalty: $\gamma \in \{3, 10, 100, 1000\}$ at full width -> largest $\gamma$ within
    1 SE of the family's best
  - between the two winners, take the higher validation score
- **Metric:** area under the $R^2$-vs-$\log m$ curve over the ladder, averaged over all
  training targets with the same weights as the loss (U2), on the PUMA-grouped
  validation folds (U3).
- **Why:** among near-ties, prefer the smoother input (MIND: smoother representations
  generalize better across geographic gaps). One number per configuration; it is the
  proposal's area-under-the-curve metric; not tied to the headline set.

### D7. Regularizing the MLP's use of later MIND chunks

- **Options:**
  - none, or truncation only
  - per-chunk L2 term in the loss -- *rejected*: Adam's normalization distorts the
    relative scaling between chunks (Loshchilov & Hutter, 2019)
  - per-chunk AdamW weight-decay groups -- works, but needs a split first layer
  - input rescaling + AdamW
  - penalize only if truncation beats the full input -- *rejected*: at 2-degree blocks
    MIND's chunked penalty (0.397) beat both full (0.379) and truncated (0.347)
- **Chosen:** after standardization, multiply chunk $j$ ($j = 0,\ldots,6$) by
  $\gamma^{-j/2}$; train with AdamW (one uniform decoupled weight decay); always run the
  $\gamma$ sweep (D6); tune $\gamma$ separately for ridge and for the MLP.
- **Why:** for ridge this is exactly MIND's chunked penalty
  ($\alpha \gamma^{j} \|w_j\|^2$), so the baseline and our model share one preprocessing
  step; for the MLP it is an approximation (downscaled chunks learn more slowly and
  contribute less). One line of code. MIND itself trained with AdamW, so we switch the
  proposal's Adam to AdamW.
- **Implementation:** no input normalization layer after rescaling (BatchNorm, or
  LayerNorm's learnable gain, can undo it).

### D8. Baselines from the MIND paper

- **Chunked-penalty ridge on MIND:** the paper's grid, $\gamma \in \{1, 3, 10, 100,
  1000\}$ and $\alpha$ from $10^{-4}$ to $10^{6}$ in half-decade steps; features
  standardized with training statistics; unpenalized intercept (`fit_ridge_cp`).
- **Coordinate IDW, options:** fixed $k = 50$ (MIND paper); tune $k$.
- **Chosen:** tune $k$ per split with the same validation protocol; inverse great-circle
  distance, power 1.
- **Why:** a fixed $k$ can only weaken the baseline in expectation, which would flatter
  our model; the best $k$ differs by split (random vs. PUMA blocks); tuning costs
  seconds. Use $k = 50$ only on CoordBench tasks run through geo-eval-harness, where
  CoordBench now lives.
- **Note:** CoordBench's CDC PLACES targets sit at ZCTA centroids (not tracts), and its
  USAVars income is ACS-derived (circular). PLACES is the less circular downstream test.
- **Result (11/25/2026, #48; `run_coordinate_baseline.py`):** validation (held-out fold,
  k chosen per target) 0.1616 +- 0.0038, close to ridge-on-full-MIND's ~0.168-0.174
  across prior runs -- a ~0.01 gap, near this run's own SE, so MIND does not clearly
  beat raw location by more than noise (a paired test, `compare_inputs.py`, would give a
  definitive answer if needed; not run, since the practical conclusion doesn't change
  either way). Also reports a training-side number -- each fit tract predicted
  leave-one-out from its k nearest other fit tracts -- of 0.3608 +- 0.0012, a large gap
  from validation for a method that uses no MIND at all. This argues the
  held-out-PUMA generalization gap seen elsewhere is a geographic-extrapolation problem
  inherent to the task (and to D14's fold buffer, which deliberately removes each
  validation tract's closest neighbors), not specific to MIND's representation. Run
  `20261125-195715-idw-723937`, on S3.

## C. Success criterion

### D9. Success criterion (iv): geographic generalization

- **Options:**
  - keep "held-out-PUMA $R^2$ close to in-distribution $R^2$" -- *rejected*: likely
    unreachable (every method drops sharply under MIND's regional holdouts) and depends
    on how leaky the in-distribution split is
  - "smaller drop *and* higher held-out $R^2$" -- *rejected*: fails a model that is much
    better in-distribution and slightly better held-out
  - beat the size-free baselines on held-out PUMAs
- **Chosen:** on the held-out PUMAs, our model at its best size (chosen on validation)
  beats chunked-penalty ridge on full MIND and tuned IDW on the primary metric: mean
  $R^2$ over each rotation's training-family headline variables, averaged over the
  three family rotations (held-out-family results belong to the variable-transfer
  analysis). While the family split is deferred (D17), the primary metric is the
  equal-weight mean $R^2$ over all 18 headline variables (D15). "Beats" requires both:
  - a paired spatial-block bootstrap: resample PUMA blocks, recompute both models'
    metric on each resample, and the 95% interval of the difference excludes zero
  - the same metric, computed by Census region over the held-out PUMAs, favors our
    model in >= 3 of the 4 regions
- **Why:** the block bootstrap alone misses the uncertainty of which PUMAs were held
  out. Equal-size comparisons (reduced-rank regression and census PCA, with MIND
  prefixes as a sanity check) belong to criterion (i), defined in U6.
- **Reported, not required:** the generalization gap; $R^2$ vs. distance to the nearest
  training tract; the full-information MLP and predict-then-compress (fine only if we do
  not claim the nested objective beats alternatives); out-of-fold held-out-PUMA results
  from PUMA-grouped CV (supplementary, slightly optimistic because also used for
  tuning).
- **Revised 11/24:** the reduced-rank-regression and census-PCA baselines for criterion
  (i), and the predict-then-compress baseline (D3), have no code and no tracking issue,
  and are not in the milestone report's remaining-work plan. Criterion (i)-(iii) remain
  open per issue #20 (optional); until that's resolved, treat these specific baselines
  as out of scope for the final report rather than pending work.
- **Protocol for #49 (fixed 11/27, before any held-out-PUMA result).** Built and tested;
  run once, when the team decides the model is final.
  - *Amendment:* plain ridge on the model's own input (POI + HGI-64) joins the required
    baselines. After the input switch, beating ridge on MIND and IDW says little about
    the model; beating ridge on the same input does. "Beats" must hold against all
    three; criterion (iv) holds when it does.
  - *Run once.* Nothing is chosen from held-out results. If a bug is found after the
    run, the fix and the rerun are both reported (`--rerun-reason`).
  - *Every setting comes from each method's own CV run*, chosen on the CV folds by the
    primary metric (held-out-fold selection):
    - our model: the frozen main design (POI + HGI-64; 512,512; dropout 0.3; weight
      decay 1e-2; lr 1e-3; pruned; seed 0), CV run
      `20261130-051700-mlp-split-w286g1-pruned-0206b0` (the same design and seed as
      `…875b34`, rerun 11/29 once `variables.csv` carried D15's headline flags, so the
      18 headline variables are scored; 150 training + 3 evaluation-only targets; R^2
      0.3800 against 0.3803, headline mean 0.6311 at m = 128). Size: the ladder width with
      the highest CV primary metric (ties: the smaller). Probes: alpha per target at that
      width, the run's all-fold choice. Epochs: the median of its CV folds' best epochs.
      The probes' alpha can't be re-chosen by CV on the refit model: its embedding has
      seen every training tract's labels, so CV there would favor too little shrinkage.
    - chunked-penalty ridge on full MIND: the gamma, among D8's at full width, with the
      highest CV primary metric (ties: the first); alpha per target there.
    - ridge on the same input: alpha per target. IDW: k per target, power 1 (D8).
  - *Refit on the whole training pool* (68,810 tracts; buffer tracts never used): our
    model trains exactly that many epochs (`mlp.train_fold(fixed_epochs=...)`; the split
    file defines no early-stopping set for a full-pool fit), then ridge probes on its
    first m dimensions; the ridge baselines fit once (`ridge_cp.fit_predict`, which never
    reads the held-out targets); IDW predicts from each held-out tract's k nearest
    training-pool tracts.
  - *Metric:* per target, pooled R^2 over the held-out tracts, SST around their own mean
    (as in CV, so the two compare), on the model's scale; primary: the equal-weight mean
    over the 18 headline variables (D15).
  - *"Beats":* (a) a paired PUMA-block bootstrap (the held-out PUMAs resampled with
    replacement, 2000 times, seed 0; the same draws for every method): the 95%
    percentile interval of ours minus the baseline lies above zero; and (b) the primary
    metric within each Census region favors ours in at least 3 of the 4 (a region with
    no held-out tract counts against). Both, for each baseline.
  - *Reported, not required:* the CV-to-held-out gap per method; the mean over all scored
    targets and by family; the primary metric by distance from each held-out tract to
    its nearest training-pool tract (quartiles). The held-out-family transfer is not
    repeated on the held-out PUMAs; D17 stands on CV.
  - *Code:* `src/modeling/heldout_eval.py` (`--check` verifies every input and prints the
    plan without reading a held-out target; `--final` runs it), the EC2 job
    `run_heldout_eval.sh` (prepares and checks; evaluates only with `--final`); tests in
    `test_heldout.py` and `test_mlp.py` (X1-X5), among them that every method's held-out
    predictions are bit-identical whatever the held-out targets are.
- **Result (11/30, the one run; `20261201-034421-heldout-eval-12bc24`).** From main
  (`3e8abb5`, no uncommitted changes), by the protocol above, unchanged. Plan as checked
  beforehand: our model at m = 128 (highest CV headline mean, 0.6311), refit for 26 epochs
  (median of the reference run's best epochs 24, 26, 26, 28, 31); MIND ridge at gamma 1;
  IDW k per target from 20 to 200; 8,368 held-out tracts in 245 PUMAs (Midwest 1,858,
  Northeast 1,605, South 3,116, West 1,789); 18 headline variables, 153 targets scored.
  - *Primary metric* (headline mean R^2, held-out PUMAs; CV in brackets): ours **0.6503**
    (0.6311); ridge on the same input 0.5229 (0.5133); chunked ridge on full MIND 0.2983
    (0.3030); IDW 0.2865 (0.2842). Over all scored targets: 0.3993, 0.3004, 0.1673,
    0.1627.
  - *Ours against each baseline* (paired PUMA-block bootstrap, 2000 resamples, seed 0):
    ridge on the same input **+0.1273 [+0.1171, +0.1423]**; MIND ridge +0.3519
    [+0.3247, +0.3804]; IDW +0.3637 [+0.3346, +0.3960]. Ours wins all four regions
    against each (ours 0.566-0.617 by region; same-input ridge 0.315-0.485).
    **Criterion (iv): met.**
  - *CV vs held out:* within 0.02 for every method (ours +0.019, same-input ridge +0.010,
    MIND ridge -0.005, IDW +0.002): no sign of optimism from the choices made on CV.
    Ours gains most, consistent with the final refit training on all 68,810 training-
    pool tracts against about 42,000 per CV fold.
  - *By distance to the nearest training-pool tract* (quartiles): ours 0.593, 0.591,
    0.568, 0.490 (0.6-4.2 km to 18.2-146 km); same-input ridge 0.447, 0.444, 0.279,
    0.045; IDW 0.294, 0.126, -0.004, 0.047. The nonlinear model's advantage is largest
    where interpolation fails. Distance also tracks rurality, so this is "farther and
    more rural", not distance alone.
  - *Caveats:* one seed; settings tuned on MIND (D11); HGI's self-supervised training
    saw every tract's POIs, held-out ones included (no labels): transductive
    pretraining, to be stated wherever this is reported.
  - *Runs (on S3):* the evaluation above; its CV runs `20261201-031408-poi_distance_hgi-
    99bc84` (ridge, same input), `20261201-033932-ridge-split-b8c24c` (MIND ridge),
    `20261201-034402-idw-5865aa` (IDW), and the reference `…0206b0`.

## D. Representative points

### D10. Which point represents a tract

- **Options:** geometric centroid; TIGER internal point; 2020 population-weighted
  centroid (Census Centers of Population); population-weighted average of MIND over
  2020 blocks; multiple population-weighted points as separate training examples.
- **Chosen:** the population-weighted centroid.
- **Why:** centroids and internal points ignore where people live (a large rural
  tract's centroid can sit in forest). The population-weighted centroid is one file and
  matches single-point queries at inference. Block averaging gives smoother inputs than
  any single point, a train/query mismatch (acceptable only if queries are areas).
  Multiple points as examples avoids the mismatch but needs block-level data, so we
  adopt it only on evidence.
- **Diagnostic:** flag centroids outside their own tract polygon (crescent-shaped
  tracts) and snap them to the nearest interior point.
- **Switch gate (threshold fixed in advance):** for a sample of urban and rural tracts,
  embed ~20 uniform points per tract with full 3072-d MIND. If (mean within-tract
  spread) / (embedding distance to adjacent tracts) > 0.5, pilot multiple points in 2-3
  states; adopt only if validation ridge $R^2$ improves beyond the error bars. If
  adopted, score a tract by population-weighting its per-point predictions.
- **Note:** Connecticut's 2020-coded Centers of Population are remapped to the ACS's
  2022 codes through the crosswalk (data inventory A4); done in the national build.
- **Result (11/20/2026): multi-point tested, not adopted; the single point stays.** Each
  tract's input was replaced by the population-weighted mean of MIND at its 2020
  block-group centers of population (data inventory A2b, C3b; 237,381 points, median 3
  per tract; `build_multipoint_cache.py`). Ridge on held-out-PUMA folds with the fold
  buffer, width 3072, gamma 1: 0.1679 (single point) vs 0.1680 (multi-point), +0.0001
  paired over folds (3.8 paired SE; better on 135 of 150 targets). This clears "beyond
  the error bars" read as > 2 paired SE, but the gain is negligible, so the simpler
  single point is kept. Why: averaging within a tract moves its MIND embedding by about
  0.001 SD per dimension, while the nearest tracts (median 1.5 km apart) differ by about
  0.04 SD, so the within-tract spread is far below the grid check's 0.5 threshold. MIND
  varies on scales coarser than a tract, which also bounds how much tract-level detail
  any model on MIND can recover. Runs: `20261110-183400-ridge-split-f36763` (single) and
  `20261120-234322-ridge-split-b6bac8` (multi-point), on S3; compared with
  `src/modeling/compare_inputs.py`.

## E. Experiments

### D11. Experiment staging

- **Options:** full factorial (7 widths x 3 rotations x 5 folds x 3 seeds ~= 315
  main-model runs, more with fixed-size baselines and tuning); staged, sequential
  tuning.
- **Chosen:**
  1. Time one run first.
  2. Tune sequentially with every family trained (the family split is deferred, D17;
     when it is added, on one rotation named with the family assignments), one seed, the
     5 PUMA-grouped folds with fold buffers (U3, D14), on the main design (D12(b)):
     learning rate at full width and $\gamma = 1$
     (3 values, 15 runs) -> the 11 input configurations (55 runs) -> $\lambda$ for D4
     (~4 values, 20 runs). About 90 runs, ~3 h at an estimated 2 min per run.
  2b. Architecture (hidden layers) by a capacity sweep with the other settings fixed,
     selected by the 1-SE rule as in D6: D6's metric with a jackknife SE over folds; among
     the architectures within 1 SE of the best, the fewest parameters
     (`src/modeling/capacity_sweep.py`, `run_capacity_sweep.sh`).
     **Result (11/23/2026):** 8 architectures, 1.7M-10.9M parameters, MIND width 3072,
     $\gamma = 1$, everything else fixed. Metric ± SE: 512 0.1298 ± 0.0033;
     **512,512 0.1353 ± 0.0025 (best, selected, 2.0M parameters)**; 1024 0.1309 ± 0.0033;
     1024,1024 0.1347 ± 0.0030; 1024×3 0.1331 ± 0.0023; 1024×4 0.1308 ± 0.0018;
     2048,1024,512 0.1339 ± 0.0026; 2048,2048 0.1330 ± 0.0027. The 1-SE threshold is
     0.1328, and five architectures clear it. Two hidden layers beat one at both widths,
     and depth or width beyond that doesn't help, so the curve is flat. The previous
     default (1024,1024) is within 1 SE, and its 11/10 run gave 0.1355 against 0.1347
     here, which is seed noise well under the SE. Selected by the 1-SE rule, consistent
     with D6's input-width selection. Runs `20261123-212115` … `20261123-215544` and
     `20261123-220101-capacity-sweep` (table, report, plot) on S3 under `runs/`.
  2c. With the architecture fixed, the rest of step 2 in one chained run
     (`src/modeling/run_tuning_sweep.py`): learning rate {3e-4, 1e-3, 3e-3} (the best) ->
     dropout {0, 0.1, 0.3, 0.5} and weight decay {1e-5, 1e-4, 1e-3, 1e-2} (each: the most
     regularization within 1 SE of the best; the 1-SE rule's direction, as in D6, prefers
     the simpler model) -> D6's 11 input configurations (D6's rule). Dropout and weight
     decay were added because training loss keeps falling while the early-stopping loss
     barely improves after the first epoch. Runs whose settings match an earlier run are
     reused, not retrained.
     **Result (11/24/2026):** 18 new runs (plus 4 reused), D6 metric ± jackknife SE.
     Learning rate: 3e-4 0.1350, **1e-3 0.1353**, 3e-3 0.1269. Dropout: 0 0.1346, 0.1 0.1353,
     **0.3 0.1348**, 0.5 0.1292. Weight decay: 1e-5 0.1346, 1e-4 0.1348, 1e-3 0.1349,
     **1e-2 0.1351**. The regularization stages are flat: everything but dropout 0.5 lies
     within 1 SE, and the tuned regularization at full width scores the same as the old
     default (−0.0002 ± 0.0007 paired). Input, truncation family: w64 0.1367, **w128
     0.1387**, w256 0.1395, w512 0.1406 (best), w1024 0.1386, w2048 0.1372, w3072 0.1351;
     penalty family: γ3 0.1365, γ10 0.1381, γ100 0.1378, γ1000 0.1370. D6's rule selects
     **w128, γ 1** (the smallest width within 1 SE of the truncation best, which beats the
     penalty winner γ10). Final settings: `--lr 1e-3 --dropout 0.3 --weight-decay 1e-2
     --width 128 --gamma 1`, 497k parameters; R² at m = 128 0.1759 vs 0.1733 before
     tuning. Paired differences against full width (same folds): w512 +0.0055 ± 0.0010,
     w1024 +0.0034 ± 0.0002, w256 +0.0044 ± 0.0029, w128 +0.0036 ± 0.0040; w512 − w128
     +0.0019 ± 0.0033. So truncating MIND clearly helps, at 512 and 1024 beyond doubt;
     the rule's pick (w128) is within noise of w512 but its own gain over full width isn't
     separable from noise. The rule was fixed in advance, as in D6, and selects w128.
     Runs on S3 under `runs/`: `20261124-233055-tuning-sweep` (per-stage tables, plots,
     `summary.txt`) and `20261124-233115` … `20261125-005104`.
     Adopted 11/25 as `run_mlp.py`'s defaults: `--lr 1e-3 --dropout 0.3 --weight-decay
     1e-2 --width 128 --gamma 1` (497k parameters). Every later MLP run (fixed-size
     baselines, seeds, family holdout) uses them unless stated otherwise.
     Width 128 is MIND-specific: HGI and the POI+HGI combined input (`--input-kind
     hgi`/`raw`, 11/26) use their whole vector, and the lr/dropout/weight decay above
     were tuned on MIND, not on those inputs.
  2d. Reliability ceiling (11/25, before more model work): how much R^2 is left to
     win. ACS values are survey estimates with published SEs; a model that knew every
     tract's true value would still miss the sampling noise. Per target and validation
     fold, on the scores' own rows and SST, the oracle's expected SSE is
     $\sum_i \mathrm{SE}_i^2$ (on the model's scale: SE / value for logged targets), so
     its pooled $R^2$ is $1 - \sum_f \sum_i \mathrm{SE}_i^2 / \sum_f \mathrm{SST}_f$ (U1's
     reliability on the scored folds). Tracts with a value but no SE take the fold's mean
     $\mathrm{SE}^2$; a target with SEs on under half its tracts gets no ceiling. Reported:
     the weighted mean ceiling (report weights, jackknife SE), and for each run the gap
     to it (paired jackknife), the share reached, and Spearman($R^2$, ceiling) over
     targets. It bounds only sampling noise; what MIND can't see lowers the reachable
     $R^2$ further. How to read it, fixed now: a large gap (the model reaches well under
     half the ceiling) keeps input work (neighborhood MIND, other inputs) worthwhile; a
     small one means the write-up says the model is near the noise limit and further
     tuning stops. Code: `reliability_ceiling.py`.
  3. Fixed-size (non-Matryoshka) baselines only at the selected input configuration and
     $m \in \{4, 16, 64, 128\}$.
  4. Seeds (3) only on final models; final runs on all 3 rotations for both D4 variants.
     Bootstrap error bars need no retraining.
- **Why:** avoids a combinatorial grid and keeps iteration fast. Risk: a configuration
  chosen on one rotation may not be best on the others; if time allows, check two
  configurations on a second rotation.

**Open empirical checks** (settled by measurement, not argument): time per run (D11);
where census signal saturates (D2). (D10's check is settled: see its result.)

## F. Loss weighting

### D12. Loss weighting across targets and by uncertainty (U2)

- **Options (a, across targets):** none/uniform (389 targets equal, largest tables
  dominate); equal weight per table; equal weight per family.
- **Chosen (a):** uniform. Every target counts equally; already supported in code
  (`data.py`'s `target_weights(scheme="uniform")`), no changes needed.
- **Why:** simpler to implement and reason about than per-table weighting, given the
  team's broader move toward faster iteration over additional methodological
  precision at this stage.
- **Consequence to track:** the largest tables (C24010, B27010, B01001 -- about 38% of
  targets combined) dominate the pooled R^2 more than a per-table scheme would have
  allowed. Revisit if family/table-level results look skewed by this.
- **Options (b, by uncertainty):** none; inverse-variance per tract+target with a
  variance floor; per-target weights from reliability.
- **Chosen (b), revised 11/2026 before any run:** the main design trains on the *pruned*
  targets; two comparisons, decided by the rule below. All three change only the MLP's
  per-target loss weights $u$:
  - *pruned (main):* $u_v = 0$ if reliability $< 0.3$ (U1's statistic), or the target is
    a rate with mean $< 1\%$ and more than half the tracts exactly zero; else 1;
  - *all (comparison):* $u_v = 1$ for every training target (the proposal's "full
    distributions within families");
  - *reliability (comparison):* $u_v = \mathrm{clip}(\text{reliability}_v, 0, 1)$, 1 where
    it can't be computed.

  Rules and floors fixed now, computed once on training tracts with no model
  (`src/data_retrieval/analyze_targets.py`, which runs before headline selection and every
  model run; it reports whether leaving out any CV fold would change a flag, so one list
  is safe). Inverse-variance per tract stays deferred: it needs per-observation weights
  through the training loop, the per-target versions only a weight vector.
- **Evaluation set, fixed now:** pruned targets are never scored, in validation or test,
  in any variant; every variant, and the ridge baseline, is scored on the kept training
  targets plus the evaluation-only headline subtotals (D15). The all and reliability
  comparisons still *train* on the pruned targets, which is what makes them comparisons.
  Code: `src/modeling/target_variants.py`, `run_common.py`.
- **How it's decided (fixed before any run; `src/modeling/compare_runs.py`):** decision
  metric: the D6 curve height on the kept training targets, each weighted equally; also
  reported on the headline variables and for small prefixes ($m \le 8$). A comparison
  replaces the main design only if it beats it by more than one *paired* jackknife SE
  (the difference recomputed with each fold left out) and a second seed pair agrees;
  otherwise pruning stays.
- **When it runs, fixed now:** after D11's tuning (on the main design), at the selected
  configuration, with no re-tuning for the comparisons, so the loss weights are the only
  difference. Seed 0 for all three; seed 1 for the main design and any comparison that
  clears the rule. Code: `run_mlp.py --train-targets main|all|reliability` (`main`
  resolves to the analysis's main design).
- **Fallback, fixed now:** if pruning leaves fewer than $D = 128$ training targets,
  prefixes beyond that count would be unconstrained (D2), so the main design reverts to
  all targets with $D$ unchanged, and the evaluation set becomes all of them.
  `analyze_targets.py` decides this and records it (`main_design`). Don't change the
  floors or $D$.
- **Why pruning as the main design:** under uniform weights the three largest tables
  (C24010, B27010, B01001) carry about 38% of the loss, and they are also the most finely
  cross-classified (occupation by sex, insurance by age, age by sex), where small cells
  are noisiest. Targets below 0.3 reliability are more than 70% survey noise, so training
  on them mostly teaches noise; and the decision set, the Moran's I analysis (D16) and the
  training targets are then one set. Against: it departs from the proposal's full
  distributions, may discard some signal, and leaves pruned tables' cells not summing to
  1; the all-targets comparison measures whether that matters. The write-up states the
  departure.

## G. Target families

### D13. Which family each ACS table belongs to

- **Options:** A, a judgment-based assignment of the provisional tables; B, the Census
  Bureau's ACS Data Profiles (DP02/DP05 -> demographics, DP03 -> economic, DP04 ->
  housing); C, clusters learned from the data.
- **Chosen:** B. Population density, in no profile, stays with housing as built
  environment. Changes from the provisional assignment: commuting (B08301, B08303) to
  economic; educational attainment (B15003) to demographics; housing costs (B25063,
  B25064, B25075, B25077) to housing.
- **Why:** an external, citable rule, so no placement is a judgment call. C is rejected
  as the rule because the families define the held-out-family experiment: clusters built
  to minimize cross-family correlation would make transfer as hard as possible by
  construction, and depend on choices (similarity, linkage) we'd have to defend.
- **Robustness check (does not change the decision):** `analyze_targets.py` clusters the
  tables on training tracts (RV coefficient, average linkage, 3 clusters) and reports
  agreement with B (adjusted Rand index against a permutation reference), the tables
  placed elsewhere, and two sensitivity versions fixed in advance (reliable targets only;
  complete linkage). Reading, fixed now: clear agreement -> one sentence of support;
  disagreement -> report the tables that move, and describe held-out-family results as
  transfer across topic groups, not across uncorrelated groups.

## H. Evaluation split

### D14. Buffer size k around the held-out PUMAs (U4)

- **Rule (U4, fixed before evaluation):** out-of-fold residuals of chunked-penalty ridge
  on MIND (D8) from 5-fold CV over random tracts; for each neighbor rank j (the j-th
  nearest tract among all tracts, the same ranks the buffer drops), the correlation
  between a tract's residual and its j-th neighbor's, averaged over targets with D12's
  uniform weights; k = the first rank where it falls below 0.1. That rank is itself
  buffered, so the nearest training tract a held-out tract can have is at rank k + 1:
  one rank more conservative than the minimal reading. Also reported at cutoffs 0.05 and
  0.2. Code: `src/modeling/buffer_correlogram.py`.
- **Pool:** every filtered tract outside the held-out PUMAs (training and buffer tracts).
  `build_splits.py` draws the held-out PUMAs from the seed and holdout fraction before k
  is used, so the pool is the same for every k: no circularity, and no held-out tract's
  target enters the choice. Buffer tracts are used because the buffer depends on k; they
  are not test tracts, and held-out tracts are never pair partners.
- **Rejected:** every filtered tract (the first run): it uses the held-out PUMAs' targets
  to make a design choice, against the global rule, and there is no need, since the
  held-out PUMAs don't depend on k. Training tracts only: depends on k (circular); kept as
  a self-consistency check (`--pool train`).
- **Result:** k = 8, decided by the team (11/2026; `TUNED_BUFFER_K` in
  `build_splits.py`; `docs/buffer-k-correlogram-results.txt`). It replaces k = 9 from the
  first run, which pooled every filtered tract, the held-out PUMAs included. Any change
  to k means updating `TUNED_BUFFER_K`, this entry and the results file together,
  rebuilding the split, and rerunning everything computed on the old split (headline
  selection, the target analysis, every run).
- **Fold buffers (decided 11/2026):** the same buffer around every CV fold, so tuning faces
  the same gap as the test. Without it, about half of the validation tracts had a fitting
  tract among their 8 nearest (synthetic map; `check_splits.py` gives the real numbers),
  which would reward settings that interpolate from neighbors, input width among them
  (D5). For fold f (`build_splits.py`, stored per fold in the split file):
  - *gap:* other folds' tracts among the k nearest (of all tracts) of a fold-f tract:
    never fit on when validating fold f (ridge, the MLP, and the probes on its embedding);
  - *stop:* the MLP's early-stopping set, whole PUMAs drawn (seeded) from the other folds'
    tracts outside the gap, about 8% of them; *stop_gap:* tracts among the k nearest of a
    stop tract, which the MLP doesn't fit on, so early stopping faces the same gap
    (ridge and the probes do use them);
  - *fit:* the rest.

  Same k and neighbor ranks as the test buffer; not applied to the correlogram (its rule
  uses random folds on purpose) or to the data-property steps (selection, the target
  analysis). Cost on the synthetic map: 13--14% of each fold's training tracts; reported
  per fold in `split_report.txt`. The inner sets use their own seeded generator, so the
  held-out PUMAs, the buffer and the folds are unchanged by them. `run_ridge_baseline.py
  --cv split-nobuffer` and `--cv random` reproduce the leakier alternatives, for the
  partitioning section.

## I. Headline variables and analyses

### D15. Headline variables (U1)

- **What they are for:** the variables reported one by one, and the primary metric (D9).
  So the set should be balanced across topics, tilted neither toward easy nor hard
  variables, and made of distinct concepts.
- **Rules, in order** (`src/data_retrieval/select_variables.py`; training tracts of the
  split only; ties by variable ID; every number a command-line option):
  0. drop training targets the D12 rule prunes (read from `analyze_targets.py`'s output
     for the same split; it refuses another split's);
  1. missingness $\le 5\%$, counting a median's *coded* tracts as missing (reported only
     as an open-ended bound such as "3,500+": the value is a floor and its SE unknown);
     a common missing-data rule of thumb, and no new threshold for coded medians;
  2. reliability $\ge 0.7$, $1 - \overline{\mathrm{SE}^2}/\mathrm{Var}(y)$ on the
     transformed scale (log for medians and density); the measurement convention;
  3. within each family, complete-linkage clustering cut so every pair has
     $|\rho_\text{Spearman}| \ge 0.8$; keep the most reliable per cluster;
  4. Moran's I (8 nearest neighbors) thirds over all survivors; each family picks
     round-robin across the thirds, low first, the most reliable eligible each time;
  5. 6 per family (18 in all), breadth-first across tables (within the third being
     filled, a table not yet picked wins; a second pick from a table only when no other
     table can fill the slot), at most 2 per table, never a subtotal together with one
     of its own cells. A family short of eligible survivors keeps fewer; slots never move.
- **Why these choices:** 6 per family gives each topic the same weight in the primary
  metric (proportional quotas would tie it to how many tables we pulled; no quota would
  let the most reliable topics take most slots), splits exactly 2/2/2 across the
  thirds, and lets every pick come from a different table even in the smallest family
  (7 tables); close to the proposal's "about 20". The thirds counteract the link between
  reliability and smoothness, which would otherwise tilt the set toward easy variables.
  Breadth-first gives topic breadth within a family without leaving slots empty. The
  nested-pair rule removes overlap by construction that rule 3 misses below 0.8.
- **Subtotals as headline variables:** only leaves, medians and density are training
  targets. A headline subtotal (e.g. the foreign-born share) is loaded as an
  *evaluation-only* target: scored, loss weight 0, kept out of the all-target averages
  and the D6 metric (`src/modeling/data.py`).
- **Status:** the thresholds (5%, 0.7, 0.8, 8 neighbors) are conventions; the coverage
  choices are design choices. Posted for the team's confirmation on issue #3.
- **Applied to the final data 11/29** (`select_variables.py --split-file ...
  --write-variables`, default settings; training tracts only). Step 7 of the pipeline
  had never been run on the shared build, so until then `variables.csv` on S3 had no
  headline flags and no run scored the headline set: every earlier "mean R^2" is over
  the 150 kept training targets, not this primary metric (D9). Found by
  `heldout_eval.py --check`, which refuses a run with no headline variable. The flagged
  `variables.csv` and `processed/selection/` are on S3; the unflagged file is kept as
  `processed/ACS/variables.before_selection_20261127.csv`. The 18 (Moran's I tertile
  cut points 0.490 and 0.704; 2/2/2 per family):
  - demographics: B01001_007, B01001_031 (low); B11001_003, B05002_026 (medium);
    B03002_003, C16002_002 (high)
  - economic: B27010_051, B23025_007 (low); B19013_001, B19001_017 (medium);
    B08301_002, B08301_010 (high)
  - housing: B25034_004, B25024_010 (low); B25003_003, pop_density (medium);
    B25034_011, B25077_001 (high)
  Three are subtotals, scored as evaluation-only targets. Runs made before 11/29
  (D17's included) used the unflagged file; their results don't depend on the flags,
  but a rerun must point at runs made with the flagged file (e.g. `REF` in
  `run_transfer_d17.sh`).

### D16. Dimensions needed against spatial smoothness (RQ1)

- **What:** for each variable, dims-to-90% (the smallest prefix $m$ whose probe $R^2$
  reaches 90% of the variable's maximum over $m$), against its Moran's I (8 nearest
  neighbors among training tracts; `analyze_targets.py`). Expected: smooth variables are
  captured by the first dimensions, patchy ones need later ones.
- **Variables:** the kept training targets (the D12 evaluation set), not all 389 and not
  only the 18 headline variables. Survey noise lowers Moran's I (observed $\approx$
  true $\times$ reliability) and makes dims-to-90% arbitrary, so noisy targets would
  create a relationship driven by reliability; pruned targets are not scored anyway.
  Targets whose best $R^2 \le 0$ have no meaningful 90% point and are excluded (count
  reported).
- **Statistic:** Spearman rank correlation; its interval from resampling *tables*
  (cells of one table share a denominator); a partial Spearman controlling for
  reliability as the check on the remaining attenuation (reliability 0.3--0.7).
- **Model and folds:** whichever design D12(b) selects; CV folds for the milestone.
- **Open:** success criterion (iii)'s "autocorrelation control" is not yet defined; it
  needs a definition before the final report.
- **Code (11/27):** `src/modeling/dims_to_90.py`. Dims-to-90% over every probe width
  (`--probe-widths all`, m = 1..D), held-out-fold alpha selection, the run's scored
  training targets. Reads, before any result: (1) seed stability (#52): Kendall tau-b
  between two seeds of the same configuration, trusted if tau >= 0.6 (#20); (2) the
  Spearman and partial Spearman above, on the geometric mean over seeds, 95% intervals
  from 2000 table resamples (seed 0); (3) #20's proposed control, made concrete: OLS of
  log2 dims-to-90% on Moran's I across variables; criterion (iii) holds if the residual
  SD exceeds the seed-to-seed SD (each seed's log2 dims-to-90% about the seeds' mean,
  pooled over variables). (3) uses #20's wording and is still the team's to confirm; (2)
  is read only if (1) passes.
- **Result (11/27, validation folds, POI+HGI-64, inherited MIND-tuned settings, seeds 0
  and 1):** 150 scored training targets, all with a 90% point (none excluded).
  - *(1) Seed stability (#52): passes.* Kendall tau-b **0.868 [0.793, 0.898]**, the whole
    interval above 0.6. Only 27% get the identical m, but the seed-to-seed SD is 0.16
    log2 m (about a factor of 1.1). The ordering is a property of the embedding, not
    of one fit. Seeds vary initialization and batch order only (same folds and data).
  - *(2) Dims-to-90% vs Moran's I (#47): the expected negative relation is not found.*
    Spearman **-0.061 [-0.442, +0.085]**; partial on reliability **+0.088 [-0.291,
    +0.248]**; each seed alone -0.06. Dims-to-90% spans 1 to 42 (median 14.5, IQR
    8-21); Moran's I 0.05-0.91 (median 0.40). Between families the order runs against
    the hypothesis: demographics is the least smooth (median Moran 0.21) yet needs the
    fewest dimensions (median 12.9); housing is the smoothest (0.45) and needs the most
    (17.9). Within family (exploratory, chosen after seeing (2), no intervals): economic
    -0.38 (32), housing -0.33 (39), demographics -0.08 (79). The interval is wide and
    lopsided because a few large tables (e.g. B01001) dominate the table resamples.
  - *(3) #20's control: passes* (residual SD 1.038 vs seed-to-seed SD 0.162, ratio
    6.4; slope -0.25 log2 m per unit Moran's I, about -0.09 across the interquartile
    range). It passes mostly because Moran's I explains almost none of the spread.
  - *Reading, by the rules above:* RQ1's prediction (smooth variables need fewer
    dimensions) is not supported. The embedding orders variables reliably by the
    dimensions they need, and smoothness is not what sets that order. No variable
    needs more than 42 of 128 dimensions.
  - *Caveats:* validation folds only; one input and configuration; the interval
    resamples tables, not folds or tracts; criterion (iii)'s definition still needs the
    team's confirmation (#20). Seed 0 here is `…ef2c3b`, not D9's later reference
    `…0206b0` (same design and seed, rerun 11/29 for the headline flags): the same 150
    training targets, which are all this analysis reads (R^2 0.3800 vs 0.3803).
  - *Run (on S3):* `20261127-213128-dims-to-90` from
    `20261126-161928-mlp-split-w286g1-pruned-ef2c3b` (seed 0) and
    `20261127-185526-mlp-split-w286g1-pruned-e62830` (seed 1).

### D17. Family split (held-out family)

- **Chosen:** deferred; every family trains. It is added later, if time allows, as
  supplementary results.
- **What changes now:** D9's primary metric is the mean over all 18 headline variables;
  D11 tunes with every family trained; D2's per-rotation limit is suspended; D4 (its
  motivation was transfer) and the family clustering check's reading wait with it.
  Option B (D13) still defines the families for headline coverage, redundancy clustering
  and by-family reporting.
- **Caveat when it is added:** the settings will have been tuned with every family as a
  training target, so every held-out family will have informed tuning (weakly, through
  a few settings). The transfer results are then labelled supplementary.
- **Why:** none of the four success criteria depends on it (it serves the held-out-
  variable half of RQ3); deferring it removes the rotation tuning leak from the main
  results and cuts the final runs to a third. The report says it was deferred, and why.
- **Revised 11/26, before any held-out-family run: the rotation protocol.** The main
  model still trains every family (everything above stands); the rotations are separate
  runs of that same model.
  - *Rotations:* all three families (D13). Each trains the main design with loss weight
    0 on the held-out family's targets, in the training and the early-stopping loss
    alike, and changes nothing else: same input, settings, seed, split and folds as the
    all-families run. The held-out family's kept targets stay in the evaluation set, so
    the frozen embedding's ridge probes (U5) score them on the validation folds, fit on
    the held-out family's labels on training tracts only (the usual probe protocol).
    Held-out PUMAs are not used; the held-out-PUMA evaluation (#49) may add the same
    table once, at the end.
  - *Comparison width:* $m^*$, the widest ladder prefix no wider than every rotation's
    training-target count (pruned design: 71/118/111, so $m^* = 64$). A head from an
    $m$-prefix to $V$ targets has rank $\le V$ (D2), so a wider prefix has directions no
    loss checks; they can carry leftover input information that a probe on the held-out
    family could use, inflating transfer for reasons unrelated to the census
    supervision. Full curves are reported; the all-families run loses almost nothing at
    64 (0.3789 vs 0.3803 at 128 on POI + HGI-64).
  - *Per rotation $F$* (uniform weights over $F$'s kept training targets; jackknife over
    folds; every difference paired): transfer, $E_{-F}(F)$ at $m^*$ against plain
    ridge on the full input for $F$; retention, $E_{-F}(F)$ against $E_\text{all}(F)$
    (ratio and difference); $F$'s headline variables one by one; and what holding $F$
    out cost the families still trained.
  - *Reading, fixed now:* $E_{-F}(F)$ more than one paired SE above ridge: the
    embedding learned features that help variables it never saw; within one SE: it
    kept the input's linear information about $F$ in $m^*$ dimensions without
    supervision; more than one SE below: the bottleneck specialized to the training
    families. All three are results; nothing is tuned on them.
  - *Per variable (the proposal's analysis):* transfer $R^2$ at $m^*$ against the
    variable's highest $|\rho_\text{Spearman}|$ with any of the rotation's training
    targets (training tracts only, no model); a Spearman correlation, its interval from
    resampling whole tables, as in D16.
  - *Caveat (unchanged):* the input, settings and target design were chosen with every
    family trained, so each held-out family informed tuning weakly; stated wherever
    reported. Main text or supplementary: the team's call.
  - *Reading the families (D13):* the family-clustering check's reading, which waited
    for this, now applies: `analyze_targets.py`'s `report.txt` (adjusted Rand index with
    Option B, and the tables placed elsewhere, also in `table_clusters.csv`). Clear
    agreement: one sentence of support. Disagreement: name the tables that move, and
    describe these results as transfer across topic groups, not across uncorrelated
    groups. D4 (the reconstruction term) stays a stretch goal.
  - *Why |Spearman| for the per-variable analysis:* the proposal says only "highest
    correlation"; Spearman is what D15's redundancy rule and D16 use, and it is robust
    to the heavy-tailed medians. Fixed with the rest of this protocol.
  - *Code:* `src/modeling/run_mlp.py --holdout-family F` and
    `src/modeling/transfer_report.py` (refuses rotations that differ from the
    all-families run in anything but the held-out family's loss weights); tests in
    `test_transfer.py` and `test_mlp.py` (H1-H7); the whole job is
    `src/modeling/run_transfer_d17.sh`. First run on the real data 11/27 (below).
- **Result (11/27/2026, validation folds; the protocol above, unchanged).** One job
  (`run_transfer_d17.sh`) on `cs-230-gpu`, seed 0, the POI + HGI-64 input (286-d) and
  the settings of Abhi's 11/26 all-families run. Its inputs matched that run by SHA-256,
  and its all-families run reproduced it exactly (0.3803 ± 0.0017 at m = 128, D6 metric
  0.2942). $m^* = 64$ (the rotations train 71, 118 and 111 targets).
  - *Transfer at $m^*$* (held-out embedding vs ridge on the full input, ± jackknife SE;
    differences paired): demographics (79 targets) 0.2609 ± 0.0019 vs 0.2264 ± 0.0021,
    **+0.0346 ± 0.0014**; economic (32) 0.3883 ± 0.0032 vs 0.3473 ± 0.0032,
    **+0.0410 ± 0.0016**; housing (39) 0.4075 ± 0.0043 vs 0.3714 ± 0.0038,
    **+0.0361 ± 0.0016**. All three **beat ridge**, by 23-26 paired SEs: a 64-d
    embedding never trained on a family predicts it better than linear access to the
    whole 286-d input.
  - *Retention:* against the all-families embedding at $m^*$ (0.3070, 0.4271, 0.4850),
    85.0%, 90.9% and 84.0% (differences -0.0460 ± 0.0016, -0.0387 ± 0.0014,
    -0.0776 ± 0.0019).
  - *Cost to the families still trained:* none. Holding out demographics, economic or
    housing changed the others by +0.0046 ± 0.0006, +0.0017 ± 0.0004 and
    +0.0002 ± 0.0006. A plausible reason for the small gains: fewer targets share the
    64 dimensions (demographics is 79 of the 150).
  - *Beyond $m^*$:* from 64 to 128 the held-out curves still rise (+0.006, +0.010,
    +0.016) while the all-families curves are flat (+0.001 to +0.002), consistent with
    the unconstrained directions that set $m^*$.
  - *Per variable:* transfer $R^2$ rises with the variable's highest |Spearman rho| with
    a training target: Spearman +0.660 [+0.394, +0.847] (demographics, 7 tables),
    +0.734 [+0.293, +0.913] (economic, 7 tables), +0.829 [+0.526, +0.906] (housing, 11
    tables); 2000 table resamples, seed 0.
  - *D13 reading: disagreement.* Adjusted Rand index with Option B -0.013 (permutation
    p = 0.84; sensitivity, fixed in advance: reliable targets only -0.009, complete
    linkage 0.053). The clustering puts 24 of the 26 tables in one cluster; only B25034
    (year structure built) and B08303 (travel time to work) stand apart, so the tables
    share one dominant factor rather than separating by topic. By D13's rule, these are
    results on transfer across topic groups that share that factor, not across
    uncorrelated groups, which fits the per-variable correlations.
  - *Caveats:* one seed; jackknife over 5 folds; validation folds only; the input and
    settings were chosen with every family trained, and the learning rate, dropout and
    weight decay were tuned on MIND, not on this input (D11). "Beats ridge" shows the trained
    nonlinear embedding beats linear access to the same input; it does not separate
    what the other families' supervision taught from nonlinearity alone (an
    untrained-network embedding would, as a check added after these results, labeled
    so).
  - *Runs (on S3):* all families `20261127-202308-mlp-split-w286g1-pruned-875b34`;
    held out `20261127-202651-...-heldout-demographics-0460e5`,
    `20261127-203012-...-heldout-economic-0088a8`,
    `20261127-203341-...-heldout-housing-1b4510`; ridge
    `20261127-203705-poi_distance_hgi-beda7e`; report
    `20261127-203708-transfer-7a6f22`; logs `20261127-202247-d17-logs`.
  - *If the main design changes* (input, settings or target variant), edit `ARGS` and
    `REF` in `run_transfer_d17.sh` and rerun it (about 15 min on `cs-230-gpu`); the
    report refuses runs whose settings don't match.
