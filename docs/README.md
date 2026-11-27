# Docs

This folder contains files like: design notes/architecture decisions, setup or data-pipeline instructions, experiment logs or model cards, figures/tables pulled out of the report

- [`data-inventory.md`](data-inventory.md) — A-F: source files, derived datasets, and national build results for the census/MIND data pipeline.
- [`design-decisions.md`](design-decisions.md) — D1-D17: locked modeling/experiment decisions (prefix ladder, output width, baselines, success criteria, staging, loss weighting and the training-target comparison, families, the buffer and fold buffers, headline variables, the dimensions-vs-smoothness analysis, the family split and its held-out-family rotation protocol) and the reasoning behind each.
- [`buffer-k-correlogram-results.txt`](buffer-k-correlogram-results.txt) — the residual correlogram runs behind the buffer size k (U4, D14).
- Still-open decisions and work items that need an owner are tracked as [GitHub issues](https://github.com/Abhi-Gan/CS-230-Project-Code/issues), not here.
- [`AWS-Setup.md`](AWS-Setup.md) — logging into the AWS console and running a training job on an EC2 instance.
- [`ai-usage-tracker.md`](ai-usage-tracker.md) — log of AI coding agent usage, for the course's AI disclosure requirement.

