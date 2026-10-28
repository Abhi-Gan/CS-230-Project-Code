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
4. `data/` is gitignored (except `data/README.md`) so large files don't get committed. If you need the MIND model weights, download them yourself — see `src/test_mind_usage.ipynb` for the exact download + inference snippet, or `data/README.md` for data instructions in general.

If you add new packages, regenerate `requirements.txt` with `pip freeze > requirements.txt` before committing, so everyone's venv stays in sync.

## AI Usage
AI coding agents working in this repo (Claude Code, Codex, etc.) are expected to log its own usage in `docs/ai-usage-tracker.md` to assist with AI disclosure (see `AGENTS.md`). If you're a human and the agent you're using doesn't do this automatically, prompt it to.
