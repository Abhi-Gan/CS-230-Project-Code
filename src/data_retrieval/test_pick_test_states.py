#!/usr/bin/env python3
"""
test_pick_test_states.py -- offline tests for pick_test_states.py.

Uses a synthetic filtered-tract file shaped like the national build: every state in
acs_slice.REGIONS, with roughly its real number of tracts (approximate 2020 counts,
for these tests only). Checks the rule (slots per region, eligibility band, different
divisions), that the dry run never draws, that a lock is reproducible from its record
and can't be overwritten, and the input guards.

Run from anywhere (seconds): python src/data_retrieval/test_pick_test_states.py
Exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pick_test_states as P  # noqa: E402
from acs_slice import REGIONS  # noqa: E402

APPROX_TRACTS = {  # approximate 2020 tract counts, for tests only
    "01": 1437, "04": 1765, "05": 823, "06": 9129, "08": 1447, "09": 884, "10": 262,
    "11": 206, "12": 5160, "13": 2796, "16": 456, "17": 3265, "18": 1696, "19": 896,
    "20": 829, "21": 1306, "22": 1388, "23": 407, "24": 1475, "25": 1620, "26": 3017,
    "27": 1505, "28": 878, "29": 1654, "30": 319, "31": 556, "32": 787, "33": 350,
    "34": 2181, "35": 612, "36": 5411, "37": 2672, "38": 228, "39": 3168, "40": 1206,
    "41": 1001, "42": 3446, "44": 250, "45": 1323, "46": 240, "47": 1701, "48": 6896,
    "49": 716, "50": 193, "51": 2198, "53": 1784, "54": 546, "55": 1542, "56": 162,
}
RESULTS, NAMES = [], []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond)); NAMES.append(name.split()[0])
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and detail != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2500:])


def make_tracts(folder: Path, counts=APPROX_TRACTS, build_info="Settings ID: abc (x)\nStates: all 49\n"):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [(st, *REGIONS[st]) for st, n in counts.items() for _ in range(n)]
    pd.DataFrame(rows, columns=["state_fips", "region", "division"]).to_parquet(
        folder / "acs_tracts_filtered.parquet", index=False)
    if build_info is not None:
        (folder / "BUILD_INFO.txt").write_text(build_info)
    return folder / "acs_tracts_filtered.parquet"


def run(*argv):
    r = subprocess.run([sys.executable, str(HERE / "pick_test_states.py"), *map(str, argv)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def tests(tmp: Path):
    tr = make_tracts(tmp / "acs")
    out = tmp / "splits" / "test_states.json"

    rc, log = run("--tracts", tr, "--out", out)
    ok("P1 the dry run shows the rule and pool, never draws, writes nothing",
       rc == 0 and "No draw (dry run)" in log and "LOCKED" not in log
       and "Test share:" not in log and "As FIPS" not in log
       and "South:" in log and "-> 2 slot(s)" in log and "valid sets of 5" in log
       and not out.exists(), log)

    rc, log = run("--tracts", tr, "--out", out, "--lock", "--seed", 12345)
    rec = json.loads(out.read_text()) if out.exists() else {}
    st = rec.get("test_states", [])
    regions = [REGIONS[s][0] for s in st]
    south_div = [REGIONS[s][1] for s in st if REGIONS[s][0] == "South"]
    in_band = all(500 <= APPROX_TRACTS[s] <= 3500 for s in st)
    share = sum(APPROX_TRACTS[s] for s in st) / sum(APPROX_TRACTS.values())
    ok("P2 lock: 5 states, South 2 from different divisions and 1 per other region, all "
       f"in the 500-3,500 band (share {share:.1%})",
       rc == 0 and len(st) == 5 and sorted(regions).count("South") == 2
       and {r: regions.count(r) for r in set(regions)} == {"South": 2, "West": 1,
                                                          "Midwest": 1, "Northeast": 1}
       and len(set(south_div)) == 2 and in_band and abs(rec["test_share"] - share) < 1e-4
       and rec["locked"] is True and rec["seed"] == 12345, log)

    canonical = json.dumps({"seed": rec["seed"], "allocation": rec["allocation"],
                            "pool": rec["eligible_pool"], "min_tracts": 500,
                            "max_tracts": 3500}, sort_keys=True)
    by_hand = int(hashlib.sha256(canonical.encode()).hexdigest(), 16) % rec["n_valid_sets"]
    out2 = tmp / "splits2" / "test_states.json"
    rc2, _ = run("--tracts", tr, "--out", out2, "--lock", "--seed", 12345)
    rec2 = json.loads(out2.read_text()) if out2.exists() else {}
    ok("P3 the draw is reproducible: recomputed by hand from the record, and the same seed "
       "gives the same states again", by_hand == rec["drawn_index"] and rc2 == 0
       and rec2.get("test_states") == st)

    sys.path.insert(0, str(HERE.parent / "modeling"))
    try:
        import data as loader
        got, _ = loader.read_test_states_file(out)
        same = got == sorted(st)
    except Exception as e:  # noqa: BLE001
        same = f"{type(e).__name__}: {e}"
    ok("P11 the lock file is what the training loader reads (src/modeling/data.py)",
       same is True, same)

    before = out.read_text()
    rc, log = run("--tracts", tr, "--out", out, "--lock", "--seed", 7)
    ok("P4 an existing lock is never overwritten", rc != 0 and "already exists" in log
       and out.read_text() == before, log)

    rc1, log1 = run("--tracts", tr, "--out", tmp / "x.json", "--lock")
    rc2, log2 = run("--tracts", tr, "--out", tmp / "x.json", "--seed", 5)
    ok("P5 --lock needs --seed, and --seed alone (a dry run) is refused",
       rc1 != 0 and "needs --seed" in log1 and rc2 != 0 and "only used with --lock" in log2
       and not (tmp / "x.json").exists(), log1 + log2)

    states = P.state_table(pd.read_parquet(tr))
    alloc = P.allocate(states.groupby("region")["tracts"].sum().to_dict())
    pool, sets = P.valid_sets(states, alloc, 500, 3500)
    idx = {P.draw_index(s, alloc, pool, 500, 3500, len(sets)) for s in range(30)}
    ok("P6 different seeds give different draws (30 seeds, >= 20 distinct sets)", len(idx) >= 20, idx)
    ok("P7 apportionment: proportional with largest remainders, 1-2 per region, ties to "
       "the earlier region",
       P.allocate({"Midwest": 18, "Northeast": 15, "South": 32, "West": 20}) ==
       {"Midwest": 1, "Northeast": 1, "South": 2, "West": 1}
       and P.allocate({"Midwest": 10, "Northeast": 10, "South": 10, "West": 50}) ==
       {"Midwest": 1, "Northeast": 1, "South": 1, "West": 2}
       and P.allocate({"Midwest": 1, "Northeast": 1, "South": 1, "West": 1}) ==
       {"Midwest": 2, "Northeast": 1, "South": 1, "West": 1}
       and sum(P.allocate({"Midwest": 1, "Northeast": 1, "South": 1, "West": 97}).values()) == 5)
    ok("P8 every valid set respects the rule (band, slots per region, South divisions)",
       all(len(s) == 5 and all(500 <= APPROX_TRACTS[x] <= 3500 for x in s)
           and len({REGIONS[x][1] for x in s if REGIONS[x][0] == "South"}) == 2 for s in sets))

    nb = make_tracts(tmp / "nobuild", build_info=None)
    rc1, log1 = run("--tracts", nb)
    sub = make_tracts(tmp / "subset", build_info="States: SUBSET, 2 of 49\n")
    rc2, log2 = run("--tracts", sub)
    ok("P9 an unfinished or subset build is refused", rc1 != 0 and "didn't finish" in log1
       and rc2 != 0 and "SUBSET" in log2, log1 + log2)

    rc, log = run("--tracts", tr, "--min-tracts", 3000, "--max-tracts", 3500)
    ok("P10 a band that leaves a region without a valid choice stops with a clear message",
       rc != 0 and "No valid choice for" in log, log)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pick_test_"))
    try:
        tests(tmp)
    except Exception:
        RESULTS.append(False)
        print(f"FAIL crashed after {NAMES[-1] if NAMES else 'setup'}:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
