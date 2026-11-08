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

