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
4. `data/` is gitignored (except `data/README.md`) so large files don't get committed. If you need the MIND model weights, download them yourself (see [`src/notebooks/test_mind_usage.ipynb`](src/notebooks/test_mind_usage.ipynb) for the exact download + inference snippet). See [`data/README.md`](data/README.md) for information about the data generation/upload process.

If you add new packages, regenerate `requirements.txt` with `pip freeze > requirements.txt` before committing, so everyone's venv stays in sync.

## Running a Job on the Cloud (Training)
See the sections [Logging into the AWS Console](docs/AWS-Setup.md#logging-into-the-aws-console)
and [Running a Job on an EC2 Instance](docs/AWS-Setup.md#running-a-job-on-an-ec2-instance)
in `docs/AWS-Setup.md` for the full EC2 setup process.

### Proof of concept
`src/poc/` is a lightweight pipeline for testing the EC2 + S3 mechanics, and simple training via TensorFlow. It will: download a small
standard dataset from S3 (bash), train a linear regression model on it for
1 epoch (python), upload results back to S3 (bash). Deliberately small/fast,
since the point is proving the mechanics work, not model quality. `run_poc.sh`
runs all three in sequence.

The POC dataset (sklearn's standard `diabetes` regression dataset) is staged
in S3 by `src/poc/generate_upload_dataset.py`. This is a separate one-off script (not part of the regular run); you only need to run this if the data doesn't already exist in S3 (`s3://cs-230-data/poc/data/`) yet.

#### Running Locally (Personal Laptop)
```bash
export AWS_PROFILE=cs230   # once per terminal session
src/poc/run_poc.sh
```

#### Running on EC2
See [Running a Job on an EC2 Instance](docs/AWS-Setup.md#running-a-job-on-an-ec2-instance) in `docs/AWS-Setup.md`.

### Training (EC2)

See [Running Training](src/modeling/README.md#running-training-ec2) in `src/modeling/` to train the baselines and the MLP and get stats.

## AI Usage
AI coding agents working in this repo (Claude Code, Codex, etc.) are expected to log its own usage in [`docs/ai-usage-tracker.md`](docs/ai-usage-tracker.md) to assist with AI disclosure (see [`AGENTS.md`](AGENTS.md)). If you're a human and the agent you're using doesn't do this automatically, prompt it to.
