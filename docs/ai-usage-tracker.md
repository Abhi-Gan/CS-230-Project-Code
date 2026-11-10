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
