#!/usr/bin/env python3
"""
pick_test_states.py -- draws and locks the five test states (C4), by a rule fixed before
the draw.

Usage:
    # 1. Show the rule applied to our data: slots per region, eligible states, how many
    #    valid sets of five exist, and the range of test shares. Does NOT draw.
    python pick_test_states.py

    # 2. After the team agrees on a seed (in the team chat, before anyone runs this):
    python pick_test_states.py --lock --seed <seed>

The rule:
  1. Slots: 5 test states, divided among the four Census regions in proportion to their
     filtered tract counts (largest remainder), with 1 or 2 per region (the proposal:
     "one or two per region"; D9's sign test assumes five).
  2. Eligible states: --min-tracts to --max-tracts filtered tracts (default 500 to
     3,500). The floor gives each test state enough tracts and PUMAs for a stable
     per-state R^2 (D9's 4-of-5 rule) and the PUMA-block bootstrap; the ceiling keeps the
     test share near 10% and the largest states (CA, TX, FL, NY) in training.
  3. A region with two slots takes them from two different Census divisions.
  4. The draw: every set of states satisfying 1-3 is listed in a fixed order, and the
     set at index SHA-256(seed + the rule and pool) mod (number of sets) is chosen. A hash
     rather than a random-number generator, because generators may change between Python
     or numpy versions; the hash gives the same draw on any machine, and anyone can
     recompute it (draw_index() below).

Why no draw in the dry run: showing the result for any seed would let anyone try seeds
until one gives states they like, which is exactly what drawing by rule prevents. Agree
on the seed first; draw once.

--lock writes data/processed/splits/test_states.json: the five states, the seed, the
rule's settings, the eligible pool, the number of valid sets and the drawn index, the
test share, and the tract file's hash and BUILD_INFO settings ID. It refuses to run if
that file already exists: replacing a lock is a team decision, recorded in the notes,
and done by deleting the file deliberately.

Reads data/processed/ACS/acs_tracts_filtered.parquet (state_fips, region, division) and
refuses an unfinished or subset build (no BUILD_INFO.txt, or one that says SUBSET). DC is
in the data but below the 500-tract floor, so it is never a test state; it stays in the
training pool and CV folds (South), which settles the open DC question (U3, issue #30).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_TRACTS = REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "splits" / "test_states.json"
N_TEST = 5
REGION_ORDER = ("Midwest", "Northeast", "South", "West")  # fixed order for listing sets

sys.path.insert(0, str(HERE))
from acs_national import ABBR  # noqa: E402  (FIPS -> postal abbreviation)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def allocate(counts: dict, n: int = N_TEST, lo: int = 1, hi: int = 2) -> dict:
    """Largest-remainder apportionment of n slots by tract count, each region in [lo, hi].
    On a tie, the region earlier in REGION_ORDER gets (or keeps) the slot."""
    total = sum(counts.values())
    quota = {r: n * counts[r] / total for r in counts}
    alloc = {r: min(max(int(quota[r]), lo), hi) for r in counts}
    order = [r for r in REGION_ORDER if r in counts]
    while sum(alloc.values()) < n:
        cand = [r for r in order if alloc[r] < hi]
        if not cand:
            raise ValueError("can't place all slots within the per-region limits")
        r = max(cand, key=lambda k: (quota[k] - alloc[k], -order.index(k)))
        alloc[r] += 1
    while sum(alloc.values()) > n:
        cand = [r for r in order if alloc[r] > lo]
        if not cand:
            raise ValueError("too many regions for the slots at the per-region minimum")
        r = min(cand, key=lambda k: (quota[k] - alloc[k], -order.index(k)))
        alloc[r] -= 1
    return alloc


def state_table(tracts: pd.DataFrame) -> pd.DataFrame:
    """One row per state: filtered tract count, region, division."""
    t = (tracts.groupby("state_fips")
         .agg(tracts=("state_fips", "size"), region=("region", "first"),
              division=("division", "first"))
         .reset_index())
    t["abbr"] = t["state_fips"].map(ABBR)
    return t.sort_values("state_fips").reset_index(drop=True)


def valid_sets(states: pd.DataFrame, alloc: dict, lo: int, hi: int):
    """Every set satisfying the rule, in a fixed order: regions in REGION_ORDER, each
    region's choices as combinations of its eligible states sorted by FIPS (two slots:
    only pairs from different divisions), then the product over regions."""
    elig = states[(states["tracts"] >= lo) & (states["tracts"] <= hi)]
    pool, per_region = {}, []
    for r in REGION_ORDER:
        if r not in alloc:
            continue
        st = elig[elig["region"] == r].sort_values("state_fips")
        pool[r] = st["state_fips"].tolist()
        div = dict(zip(st["state_fips"], st["division"]))
        combos = [c for c in itertools.combinations(pool[r], alloc[r])
                  if len({div[s] for s in c}) == len(c)]
        if not combos:
            raise SystemExit(f"No valid choice for {r}: {len(pool[r])} eligible states for "
                             f"{alloc[r]} slot(s) from different divisions. Widen "
                             "--min-tracts/--max-tracts, as a team decision.")
        per_region.append(combos)
    sets = [tuple(s for part in prod for s in part) for prod in itertools.product(*per_region)]
    return pool, sets


def draw_index(seed: int, alloc: dict, pool: dict, lo: int, hi: int, n_sets: int) -> int:
    """The drawn set's position: SHA-256 of the seed, the rule's settings and the pool,
    as an integer, mod the number of valid sets. Recompute by hand with the same JSON."""
    canonical = json.dumps({"seed": seed, "allocation": alloc, "pool": pool,
                            "min_tracts": lo, "max_tracts": hi}, sort_keys=True)
    return int(hashlib.sha256(canonical.encode()).hexdigest(), 16) % n_sets


def check_build(tracts_path: Path) -> str | None:
    info = tracts_path.parent / "BUILD_INFO.txt"
    if not info.exists():
        sys.exit(f"No BUILD_INFO.txt next to {tracts_path.name}: the national build didn't "
                 "finish. Rerun acs_national.py first.")
    text = info.read_text()
    if "SUBSET" in text:
        sys.exit(f"{info} describes a SUBSET build; test states must come from the full one.")
    return next((ln.split(":", 1)[1].strip() for ln in text.splitlines()
                 if ln.startswith("Settings ID:")), None)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracts", type=Path, default=DEFAULT_TRACTS)
    p.add_argument("--min-tracts", type=int, default=500)
    p.add_argument("--max-tracts", type=int, default=3500)
    p.add_argument("--lock", action="store_true",
                   help="draw and write the lock file (needs --seed); without it, show the "
                        "rule and pool only")
    p.add_argument("--seed", type=int, help="the seed agreed by the team before the draw")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if args.lock and args.seed is None:
        sys.exit("--lock needs --seed: the seed the team agreed on before the draw")
    if not args.lock and args.seed is not None:
        sys.exit("--seed is only used with --lock (the dry run never draws)")
    if args.lock and args.out.exists():
        sys.exit(f"{args.out} already exists: the test states are locked. Replacing a lock "
                 "is a team decision; record it in the notes, then delete the file.")

    settings_id = check_build(args.tracts)
    tracts = pd.read_parquet(args.tracts, columns=["state_fips", "region", "division"])
    tracts["state_fips"] = tracts["state_fips"].astype(str)
    states = state_table(tracts)
    n_total = int(states["tracts"].sum())
    counts = states.groupby("region")["tracts"].sum().to_dict()
    alloc = allocate(counts)
    pool, sets = valid_sets(states, alloc, args.min_tracts, args.max_tracts)
    size = dict(zip(states["state_fips"], states["tracts"]))
    shares = sorted(sum(size[s] for s in st) / n_total for st in sets)

    print(f"Filtered tracts: {n_total:,} in {len(states)} states (build {settings_id})")
    print(f"Rule: {N_TEST} test states; 1-2 per region in proportion to tracts; eligible "
          f"{args.min_tracts:,}-{args.max_tracts:,} filtered tracts; a region with two slots "
          "takes them from different divisions\n")
    for r in REGION_ORDER:
        if r not in alloc:
            continue
        sub = states[states["region"] == r]
        names = ", ".join(f"{ABBR.get(s, s)} {size[s]:,} ({d})" for s, d in
                          zip(sub["state_fips"], sub["division"]) if s in pool[r])
        print(f"  {r}: {counts[r]:,} tracts ({counts[r] / n_total:.1%}), quota "
              f"{N_TEST * counts[r] / n_total:.2f} -> {alloc[r]} slot(s); eligible: {names}")
    print(f"\n{len(sets):,} valid sets of {N_TEST}; their test share ranges "
          f"{shares[0]:.1%}-{shares[-1]:.1%} (median {shares[len(shares) // 2]:.1%}) of "
          "filtered tracts")

    if not args.lock:
        print("\nNo draw (dry run). Once the team agrees on a seed: "
              "python pick_test_states.py --lock --seed <seed>")
        return

    idx = draw_index(args.seed, alloc, pool, args.min_tracts, args.max_tracts, len(sets))
    chosen = sorted(sets[idx])
    share = sum(size[s] for s in chosen) / n_total
    record = {
        "locked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_states": chosen,
        "test_states_abbr": [ABBR.get(s, s) for s in chosen],
        "test_tracts": int(sum(size[s] for s in chosen)), "test_share": round(share, 4),
        "seed": args.seed, "rule": {"n_test": N_TEST, "per_region": [1, 2],
                                    "min_tracts": args.min_tracts, "max_tracts": args.max_tracts,
                                    "two_slots_from_different_divisions": True,
                                    "draw": "sha256(canonical JSON) mod number of valid sets"},
        "allocation": alloc, "eligible_pool": pool, "n_valid_sets": len(sets),
        "drawn_index": idx, "tracts_file": str(args.tracts),
        "tracts_sha256": sha256_file(args.tracts), "build_settings_id": settings_id,
        "script_sha256": sha256_file(Path(__file__)), "locked": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"\nLOCKED with seed {args.seed}: set {idx} of {len(sets):,}")
    for s in chosen:
        row = states[states["state_fips"] == s].iloc[0]
        print(f"  {ABBR.get(s, s)} ({s}): {size[s]:,} tracts, {row['region']}, {row['division']}")
    print(f"Test share: {share:.1%} of filtered tracts. Written to {args.out}")
    print(f"As FIPS for other scripts: {','.join(chosen)}")


if __name__ == "__main__":
    main()
