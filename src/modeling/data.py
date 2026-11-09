"""
data.py -- loads the training data every model and baseline uses: ACS targets (C1, C2),
MIND inputs (C3) and the train/validation/test split (C4), aligned by GEOID.

    from data import load_dataset
    ds = load_dataset(split_file=..., or dev_test_states=[...])

What it returns (a Dataset):
    tracts   one row per filtered tract: GEOID, state_fips, region, division, puma_id,
             lat, lon, role ("train", "heldout", "buffer" or "test") and cv_fold (0..K-1
             for train tracts, -1 otherwise)
    X        MIND embeddings for those tracts, as stored in the cache (float16 by
             default), same row order (N x the cache's width, 3072 for MIND)
    Y        transformed targets, float64, same row order (N x V); NaN = missing. Rates
             stay as proportions; medians and population density are logged (values <= 0
             become NaN), per variables.csv's transform column
    targets  one row per target: variable_id, table, family, kind, transform, weight
    info     provenance: input paths and hashes, BUILD_INFO settings, cache manifest,
             split source

Targets are standardized per model (with each fold's training tracts), not here; ridge
doesn't need it, since R^2 and the per-target ridge fit don't depend on a target's scale.

Read-side guards (each refuses to load, because a bad input silently changes every
number downstream):
    - a split file whose test states differ from the locked ones in
      data/processed/splits/test_states.json (warns if there is no lock file);
    - BUILD_INFO.txt missing next to the tract file (the national build didn't finish), or
      describing a SUBSET build (override: allow_incomplete_build, for tests only);
    - mind_cache_check.txt or mind_cache_spotcheck.txt next to the cache saying FAIL
      (a report recording another file's SHA-256 is stale and ignored, with a warning);
    - any filtered tract without an embedding, or with NaN/inf in it;
    - a cache whose recorded coordinates differ from the tract file's (stale cache);
    - any filtered tract without a split role, a train tract in a test state, train
      tracts without a CV fold, or non-train tracts with one.
A cache without a current mind_cache_check.txt loads with a warning.

Split file (C4) format: build_splits.py's (PR #26, merged) actual output, a parquet or
CSV with:
    GEOID     11-digit string
    split     "train", "held_out_puma", "buffer" or "test_state"
    cv_fold   0-indexed fold for train rows; -1 for every other row
read_split_file() remaps the split column to this module's internal role/ROLES
vocabulary ("test", "heldout", "buffer", "train"); cv_fold passes through as is. If
build_splits.py's columns change again, change only read_split_file().
Tracts in the file that aren't filtered tracts are ignored.

Three split sources, exactly one per load:
    split_file          the C4 split file (build_splits.py, PR #26): the final experiments.
    test_states_file    data/processed/splits/test_states.json from pick_test_states.py:
                        the locked test states, with state-grouped CV folds built here by
                        U3's greedy rule. No held-out PUMAs or buffers (U4) yet, so the
                        training pool is ~10% larger than in the final split; its CV
                        numbers are valid for the milestone (validation states are never
                        seen in training) and labeled LOCKED_STATES.
    dev_test_states     placeholder test states, for development only (labeled DEV): the
                        real test states may be among its training or validation states,
                        so choose nothing from its results.

U2 target weights: "table" (default; each table's targets share one unit of weight, so a
median or population density counts as a table of its own) or "uniform". Weights are
normalized to sum to 1 over the targets in use.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/modeling -> src -> repo root
PROCESSED = REPO_ROOT / "data" / "processed"
DEFAULT_TRACTS = PROCESSED / "ACS" / "acs_tracts_filtered.parquet"
DEFAULT_VARIABLES = PROCESSED / "ACS" / "variables.csv"
DEFAULT_CACHE = PROCESSED / "mind_embeddings" / "mind_cache.npz"
DEFAULT_LOCK = PROCESSED / "splits" / "test_states.json"
ROLES = ("train", "heldout", "buffer", "test")
TRACT_COLS = ["GEOID", "state_fips", "region", "division", "puma_id", "lat", "lon"]


@dataclass
class Dataset:
    tracts: pd.DataFrame
    X: np.ndarray
    Y: np.ndarray
    targets: pd.DataFrame
    info: dict = field(default_factory=dict)

    def rows(self, role: str = "train") -> np.ndarray:
        """Row indices with the given role."""
        return np.flatnonzero(self.tracts["role"].to_numpy() == role)


class LoadError(RuntimeError):
    """An input that would silently corrupt results; the message says how to fix it."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------------------
def transform_targets(raw: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Apply variables.csv's transform to each target column: rate -> as is (a
    proportion), log -> natural log with values <= 0 as missing, none -> as is."""
    Y = np.empty((len(raw), len(targets)), dtype=np.float64)
    for j, (v, tr) in enumerate(zip(targets["variable_id"], targets["transform"])):
        col = pd.to_numeric(raw[v], errors="coerce").to_numpy(dtype=np.float64)
        if tr == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                col = np.where(col > 0, np.log(col), np.nan)
        elif tr not in ("rate", "none"):
            raise LoadError(f"unknown transform {tr!r} for {v} in variables.csv")
        Y[:, j] = col
    return Y


def target_weights(targets: pd.DataFrame, scheme: str) -> np.ndarray:
    """U2 weights over the targets in use, summing to 1."""
    if scheme == "uniform":
        w = np.ones(len(targets))
    elif scheme == "table":
        w = 1.0 / targets.groupby("table")["variable_id"].transform("count").to_numpy()
    else:
        raise LoadError(f"unknown weighting scheme {scheme!r} (use 'table' or 'uniform')")
    return w / w.sum()


def read_targets(variables: Path, exclude_families=(), weights: str = "table") -> pd.DataFrame:
    v = pd.read_csv(variables)
    need = {"variable_id", "table", "family", "kind", "transform", "is_target"}
    if not need <= set(v.columns):
        raise LoadError(f"{variables.name} lacks columns {sorted(need - set(v.columns))}")
    is_t = v["is_target"].astype(str).str.lower().eq("true")
    t = v.loc[is_t, ["variable_id", "table", "family", "kind", "transform"]].reset_index(drop=True)
    unknown = sorted(set(exclude_families) - set(t["family"]))
    if unknown:
        raise LoadError(f"--exclude-family {unknown} matches no target family; families are "
                        f"{sorted(t['family'].unique())}")
    t = t[~t["family"].isin(exclude_families)].reset_index(drop=True)
    if t.empty:
        raise LoadError("no targets left")
    t["weight"] = target_weights(t, weights)
    return t


# ---------------------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------------------
SPLIT_TO_ROLE = {"train": "train", "test_state": "test",
                 "held_out_puma": "heldout", "buffer": "buffer"}


def read_split_file(path: Path) -> pd.DataFrame:
    """Read a C4 split file into GEOID, role, cv_fold. build_splits.py (PR #26) writes a
    'split' column (values train/test_state/held_out_puma/buffer, remapped here to this
    module's role/ROLES vocabulary) and an already-0-indexed cv_fold (-1 for non-train)."""
    df = (pd.read_parquet(path) if path.suffix == ".parquet"
          else pd.read_csv(path, dtype={"GEOID": str}))
    missing = {"GEOID", "split", "cv_fold"} - set(df.columns)
    if missing:
        raise LoadError(f"split file {path.name} lacks columns {sorted(missing)}; see the "
                        "split-file format in data.py (adapt read_split_file to "
                        "build_splits.py's output)")
    df = df[["GEOID", "split", "cv_fold"]].copy()
    df["GEOID"] = df["GEOID"].astype(str)
    bad = sorted(set(df["split"]) - set(SPLIT_TO_ROLE))
    if bad:
        raise LoadError(f"split file 'split' values {bad} aren't among {sorted(SPLIT_TO_ROLE)}")
    df["role"] = df["split"].map(SPLIT_TO_ROLE)
    df["cv_fold"] = pd.to_numeric(df["cv_fold"], errors="coerce").fillna(-1).astype(int)
    df = df[["GEOID", "role", "cv_fold"]]
    if df["GEOID"].duplicated().any():
        raise LoadError(f"{int(df['GEOID'].duplicated().sum())} GEOIDs repeat in {path.name}")
    return df


def make_dev_split(tracts: pd.DataFrame, test_states, n_folds: int = 5, seed: int = 0):
    """Placeholder split for development: the given test states, everything else train,
    in state-grouped CV folds by U3's rule. States are taken largest first; each goes to
    the fold with the fewest tracts among folds still lacking a state from its Census
    region (all folds, if every fold has one), so the two largest states (CA, TX) land in
    different folds. Ties go to a seeded order of folds. No held-out PUMAs or buffers."""
    test_states = [s.zfill(2) for s in test_states]
    unknown = sorted(set(test_states) - set(tracts["state_fips"]))
    if unknown:
        raise LoadError(f"dev test states {unknown} aren't in the tract file")
    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(n_folds)  # rank of each fold for breaking ties
    train = tracts[~tracts["state_fips"].isin(test_states)]
    sizes = (train.groupby("state_fips").agg(n=("GEOID", "size"), region=("region", "first"))
             .sort_values("n", ascending=False, kind="stable"))
    fold_n = np.zeros(n_folds, dtype=int)
    fold_regions = [set() for _ in range(n_folds)]
    state_fold = {}
    for st, row in sizes.iterrows():
        open_folds = [f for f in range(n_folds) if row["region"] not in fold_regions[f]]
        pool = open_folds or list(range(n_folds))
        f = min(pool, key=lambda k: (fold_n[k], tie_order[k]))
        state_fold[st] = f
        fold_n[f] += row["n"]
        fold_regions[f].add(row["region"])
    roles = np.where(tracts["state_fips"].isin(test_states), "test", "train")
    folds = np.where(roles == "train", tracts["state_fips"].map(state_fold).fillna(-1), -1)
    return pd.DataFrame({"GEOID": tracts["GEOID"].to_numpy(), "role": roles,
                         "cv_fold": folds.astype(int)})


def read_test_states_file(path: Path):
    """The locked test states from pick_test_states.py, and the lock record."""
    rec = json.loads(Path(path).read_text())
    states = sorted(str(s).zfill(2) for s in rec.get("test_states", []))
    if not rec.get("locked") or not states:
        raise LoadError(f"{Path(path).name} isn't a lock file from pick_test_states.py "
                        "(no 'locked' flag or no test states)")
    return states, rec


def check_split_matches_lock(split: pd.DataFrame, tr: pd.DataFrame, lock: Path) -> None:
    """A split file's test states must be exactly the locked ones (pick_test_states.py),
    so the final experiments can't run on placeholder or mistyped test states. Without a
    lock file, warn: the split's test states can't be checked."""
    if not lock.exists():
        warnings.warn(f"no lock file {lock}: can't check the split file's test states "
                      "against the locked ones")
        return
    locked, _ = read_test_states_file(lock)
    st = tr.set_index("GEOID")["state_fips"]
    test_geo = split.loc[split["role"] == "test", "GEOID"]
    in_split = sorted(set(st.reindex(test_geo).dropna()))
    if in_split != locked:
        raise LoadError(f"the split file's test states {in_split} differ from the locked "
                        f"ones {locked} ({lock.name}); rebuild it with build_splits.py "
                        f"given the locked states {','.join(locked)}")


def validate_split(tr: pd.DataFrame, source: str) -> None:
    """Roles and folds that would leak or break CV, checked after the join."""
    if tr["role"].isna().any():
        raise LoadError(f"{int(tr['role'].isna().sum())} filtered tracts have no role in the "
                        f"split ({source}); every filtered tract needs one")
    train = tr["role"] == "train"
    if (tr.loc[train, "cv_fold"] < 0).any():
        raise LoadError("train tracts without a CV fold in the split")
    if (tr.loc[~train, "cv_fold"] >= 0).any():
        raise LoadError("non-train tracts with a CV fold in the split")
    test_states = set(tr.loc[tr["role"] == "test", "state_fips"])
    leak = train & tr["state_fips"].isin(test_states)
    if leak.any():
        raise LoadError(f"{int(leak.sum())} train tracts are in test states "
                        f"{sorted(test_states & set(tr.loc[leak, 'state_fips']))}")
    folds = sorted(tr.loc[train, "cv_fold"].unique())
    if folds != list(range(len(folds))) or len(folds) < 2:
        raise LoadError(f"CV folds must be 0..K-1 with K >= 2; got {folds}")


# ---------------------------------------------------------------------------------------
# read-side guards
# ---------------------------------------------------------------------------------------
def check_build_info(tracts_path: Path, allow_incomplete: bool) -> dict:
    p = tracts_path.parent / "BUILD_INFO.txt"
    if not p.exists():
        msg = (f"no BUILD_INFO.txt next to {tracts_path.name}: the national build didn't "
               "finish (acs_national.py writes it last)")
        if not allow_incomplete:
            raise LoadError(msg + "; rerun acs_national.py, or pass allow_incomplete_build")
        warnings.warn(msg)
        return {"build_info": None}
    text = p.read_text()
    if "SUBSET" in text:
        msg = f"{p} describes a SUBSET build, not the national files"
        if not allow_incomplete:
            raise LoadError(msg + "; rerun acs_national.py for a complete build")
        warnings.warn(msg)
    sid = next((ln.split(":", 1)[1].strip() for ln in text.splitlines()
                if ln.startswith("Settings ID:")), None)
    return {"build_info": text.strip(), "settings_id": sid}


def check_cache_reports(cache: Path) -> dict:
    """Apply mind_cache_check.txt and mind_cache_spotcheck.txt to the cache. A report that
    records a SHA-256 applies only if it matches this file; one written for another file
    (e.g. the cache was replaced by a download from S3) is ignored with a warning, and the
    cache counts as unchecked. Reports without a hash (written before hashes were
    recorded) apply as they are."""
    out, digest = {}, None
    for name in ("mind_cache_check.txt", "mind_cache_spotcheck.txt"):
        p = cache.parent / name
        out[name] = None
        if not p.exists():
            continue
        text = p.read_text()
        m = re.search(r"sha256 ([0-9a-f]{64})", text)
        if m:
            digest = digest or sha256_file(cache)
            if m.group(1) != digest:
                warnings.warn(f"{p.name} was written for a different cache file than "
                              f"{cache.name}; ignoring it (rerun the check)")
                out[name] = "STALE"
                continue
        failed = "Result: FAIL" in text
        out[name] = "FAIL" if failed else "PASS"
        if failed:
            raise LoadError(f"{p} says FAIL; fix or rebuild the cache before training")
    if out["mind_cache_check.txt"] in (None, "STALE"):
        warnings.warn(f"the MIND cache {cache} has no current mind_cache_check.txt: run "
                      "src/data_retrieval/check_mind_cache.py")
    return out


# ---------------------------------------------------------------------------------------
# the loader
# ---------------------------------------------------------------------------------------
def load_dataset(tracts_path: Path = DEFAULT_TRACTS, variables_path: Path = DEFAULT_VARIABLES,
                 cache_path: Path = DEFAULT_CACHE, split_file: Path | None = None,
                 dev_test_states=None, test_states_file: Path | None = None,
                 dev_folds: int = 5, dev_seed: int = 0,
                 exclude_families=(), weights: str = "table",
                 lock_file: Path = DEFAULT_LOCK,
                 allow_incomplete_build: bool = False, hash_inputs: bool = True) -> Dataset:
    given = [x is not None for x in (split_file, test_states_file, dev_test_states)]
    if sum(given) != 1:
        raise LoadError("give exactly one of split_file (C4), test_states_file (locked test "
                        "states) or dev_test_states (dev split)")
    tracts_path, variables_path, cache_path = map(Path, (tracts_path, variables_path, cache_path))
    info = {"tracts": str(tracts_path), "variables": str(variables_path),
            "cache": str(cache_path), "weights": weights,
            "exclude_families": list(exclude_families)}
    info.update(check_build_info(tracts_path, allow_incomplete_build))
    info["cache_reports"] = check_cache_reports(cache_path)

    targets = read_targets(variables_path, exclude_families, weights)
    available = set(pq.ParquetFile(tracts_path).schema.names)
    lacking = [c for c in TRACT_COLS + list(targets["variable_id"]) if c not in available]
    if lacking:
        raise LoadError(f"{tracts_path.name} lacks columns {lacking[:5]}"
                        f"{' ...' if len(lacking) > 5 else ''}")
    raw = pd.read_parquet(tracts_path, columns=TRACT_COLS + list(targets["variable_id"]))
    raw["GEOID"] = raw["GEOID"].astype(str)
    if raw["GEOID"].duplicated().any():
        raise LoadError(f"GEOIDs repeat in {tracts_path.name}")
    tr = raw[TRACT_COLS].reset_index(drop=True)
    Y = transform_targets(raw, targets)
    del raw

    # split
    if split_file is not None:
        split = read_split_file(Path(split_file))
        check_split_matches_lock(split, tr, Path(lock_file))
        info["split"] = {"source": "file", "path": str(split_file),
                         "sha256": sha256_file(Path(split_file)) if hash_inputs else None}
    elif test_states_file is not None:
        states, rec = read_test_states_file(test_states_file)
        split = make_dev_split(tr, states, dev_folds, dev_seed)
        info["split"] = {"source": "LOCKED_STATES", "path": str(test_states_file),
                         "sha256": sha256_file(Path(test_states_file)),
                         "test_states": states, "lock_seed": rec.get("seed"),
                         "n_folds": dev_folds, "fold_seed": dev_seed,
                         "note": "locked test states; state-grouped CV folds by U3's rule; "
                                 "no held-out PUMAs or buffers yet (U4)"}
        if rec.get("tracts_sha256") and hash_inputs and \
                rec["tracts_sha256"] != sha256_file(tracts_path):
            warnings.warn("the test states were locked on a different build of the tract file "
                          "(e.g. before a rebuild for families); the states still apply")
    else:
        split = make_dev_split(tr, dev_test_states, dev_folds, dev_seed)
        info["split"] = {"source": "DEV", "test_states": sorted(s.zfill(2) for s in dev_test_states),
                         "n_folds": dev_folds, "seed": dev_seed,
                         "note": "placeholder split: no held-out PUMAs or buffers (U4)"}
    tr = tr.merge(split, on="GEOID", how="left", validate="one_to_one")
    tr["cv_fold"] = tr["cv_fold"].fillna(-1).astype(int)
    validate_split(tr, info["split"]["source"])

    # MIND inputs, joined on GEOID (never by row position)
    npz = np.load(cache_path, allow_pickle=False)
    cache_geoid = pd.Index(npz["geoid"].astype(str))
    if cache_geoid.has_duplicates:
        raise LoadError(f"GEOIDs repeat in {cache_path.name}; run check_mind_cache.py")
    pos = cache_geoid.get_indexer(tr["GEOID"])
    if (pos < 0).any():
        raise LoadError(f"{int((pos < 0).sum())} filtered tracts have no MIND embedding "
                        f"(e.g. {tr.loc[pos < 0, 'GEOID'].iloc[0]}); rebuild the cache")
    if "lat" in npz.files and "lon" in npz.files:  # caches that record their points
        cached = np.column_stack([npz["lat"][pos], npz["lon"][pos]]).astype(float)
        here = tr[["lat", "lon"]].to_numpy(dtype=float)
        moved = int((np.abs(cached - here) > 1e-9).any(axis=1).sum())
        if moved:
            raise LoadError(f"{moved} tracts sit at different coordinates in the tract file "
                            "than when the MIND cache was built (stale cache); rebuild it")
    X = npz["embedding"][pos]
    if not np.isfinite(X).all():
        raise LoadError("NaN/inf in the MIND embeddings of filtered tracts; run "
                        "check_mind_cache.py")
    info["cache_manifest"] = (json.loads(str(npz["manifest"])) if "manifest" in npz.files
                              else None)
    if hash_inputs:
        info["sha256"] = {"tracts": sha256_file(tracts_path),
                          "variables": sha256_file(variables_path),
                          "cache": sha256_file(cache_path)}
    info["n_tracts_by_role"] = tr["role"].value_counts().to_dict()
    info["n_targets"] = int(len(targets))
    return Dataset(tracts=tr, X=X, Y=Y, targets=targets, info=info)
