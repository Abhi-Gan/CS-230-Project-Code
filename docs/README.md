# Docs

New to the project? Read the [root README](../README.md) first, then, in this order:

1. [`glossary.md`](glossary.md): what the IDs (D1-D17, U1-U6, A-F, C1-C4) and project terms
   mean. Every other file uses them.
2. [`design-decisions.md`](design-decisions.md): D1-D17, every modeling and evaluation
   decision with the options considered, the choice, the reasons and, where it has run, the
   result. Start with its Summary table. The headline result is D9; the analyses are D16
   (dimensions vs. spatial smoothness) and D17 (held-out families).
3. [`data-inventory.md`](data-inventory.md): every source file and derived dataset (A-F),
   with caveats, and the national build's findings.

Reference:

- [`buffer-k-correlogram-results.txt`](buffer-k-correlogram-results.txt): the residual
  correlogram runs behind the buffer size k = 8 (U4, D14).
- [`AWS-Setup.md`](AWS-Setup.md): the team's EC2 and S3 setup. Not needed to use the repo.
- [`ai-usage-tracker.md`](ai-usage-tracker.md): log of AI coding-agent use, for the course's
  AI disclosure requirement (see [`AGENTS.md`](../AGENTS.md)).

Per-script usage lives next to the code: [`src/data_retrieval/README.md`](../src/data_retrieval/README.md)
and [`src/modeling/README.md`](../src/modeling/README.md). Still-open decisions and work items
are [GitHub issues](https://github.com/Abhi-Gan/CS-230-Project-Code/issues), not docs.
