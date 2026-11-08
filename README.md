# CS-230-Project-Code

This repo tracks code and tasks (via GitHub issues). For the writeup, view the report on overleaf:
https://www.overleaf.com/project/6ac7fd23b59fd5766a5794c2

## Organization

```
AGENTS.md          - AI policy + instructions for coding agents (Claude Code, Codex, etc.)
requirements.txt   - pip dependencies (pip freeze from the project venv)
src/               - code (scripts, notebooks)
data/              - local datasets and downloaded model weights (gitignored — see data/README.md)
docs/              - design notes, experiment logs, docs/ai-usage-tracker.md
```

## Setup

1. Clone the repo.
2. Create and activate a virtual environment, e.g.:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. `data/` is gitignored (except `data/README.md`) so large files don't get committed. If you need the MIND model weights, download them yourself (see `src/test_mind_usage.ipynb` for the exact download + inference snippet). See `data/README.md` for information about the data generation/upload process.

If you add new packages, regenerate `requirements.txt` with `pip freeze > requirements.txt` before committing, so everyone's venv stays in sync.

## Running a Job on the Cloud (Training)
See the sections "Logging into the AWS Console" and "Running a Job on an EC2
Instance" in `docs/AWS-Setup.md` for the full EC2 setup process.

### Proof of concept
`src/poc/` is a lightweight pipeline for testing the EC2 + S3 mechanics (not
real training yet -- see `src/poc/train.py`'s docstring): download data from
S3 (bash), train a placeholder model (python), upload results back to S3
(bash). `run_poc.sh` runs all three in sequence; any step can also be run on
its own once the data's downloaded, e.g. `python src/poc/train.py`.

#### Running the PoC Locally
```bash
export AWS_PROFILE=cs230   # once per terminal session
src/poc/run_poc.sh
```

#### Running the PoC on EC2
See "Running a Job on an EC2 Instance" in `docs/AWS-Setup.md`.

## AI Usage
AI coding agents working in this repo (Claude Code, Codex, etc.) are expected to log its own usage in `docs/ai-usage-tracker.md` to assist with AI disclosure (see `AGENTS.md`). If you're a human and the agent you're using doesn't do this automatically, prompt it to.
