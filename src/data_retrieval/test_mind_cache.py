#!/usr/bin/env python3
"""
test_mind_cache.py -- offline tests for check_mind_cache.py and build_mind_cache.py.

The MIND weights aren't needed: a stand-in ONNX model with MIND's interface
(input "latlon", float32 N x 2 -> output float32 N x 3072, smooth in location) is
built in a temporary folder when the onnx package is installed; otherwise the build
tests use a stand-in session object with the same interface. Synthetic tract points
cover several clusters in the contiguous US.

Run from anywhere (needs numpy, pandas, scipy, pyarrow; onnx + onnxruntime optional):
    python src/data_retrieval/test_mind_cache.py
Prints PASS/FAIL per test and exits 1 if any test fails. Never touches data/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_mind_cache as C  # noqa: E402

DIM = C.EMBED_DIM
RNG = np.random.default_rng(7)
W = RNG.normal(0, 4.0, size=(3, DIM))  # low-frequency random features: smooth in space
B = RNG.uniform(0, 2 * np.pi, size=DIM)


def smooth_embed(lat, lon):
    """Stand-in for MIND: a smooth function of location, float32 N x 3072."""
    return np.cos(C._unit_xyz(lat, lon) @ W + B).astype(np.float32)


def make_points(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([[37.7, -122.4], [40.7, -74.0], [41.9, -87.6], [29.8, -95.4],
                        [39.7, -105.0], [33.7, -84.4]])
    k = rng.integers(0, len(centers), n)
    lat = centers[k, 0] + rng.normal(0, 0.3, n)
    lon = centers[k, 1] + rng.normal(0, 0.3, n)
    geoid = [f"{s:02d}{c:03d}{t:06d}" for s, c, t in zip(rng.integers(1, 57, n),
                                                           rng.integers(1, 200, n),
                                                           np.arange(n))]
    return pd.DataFrame({"GEOID": geoid, "lat": lat, "lon": lon,
                         "point_source": "cenpop2020", "exclude": False})


def write_case(folder: Path, pts: pd.DataFrame, emb, geoid=None, extra=None, filtered=None):
    folder.mkdir(parents=True, exist_ok=True)
    pts.to_csv(folder / "tract_points.csv", index=False)
    arrays = {"geoid": np.asarray(pts["GEOID"] if geoid is None else geoid, dtype=str),
              "embedding": emb}
    arrays.update(extra or {})
    np.savez(folder / "mind_cache.npz", **arrays)
    fpath = folder / "filtered.parquet"
    (filtered if filtered is not None else pts[["GEOID"]]).to_parquet(fpath, index=False)
    return folder / "mind_cache.npz", folder / "tract_points.csv", fpath


def levels(results, check):
    return [lvl for lvl, chk, _ in results if chk == check]


RESULTS, NAMES = [], []


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond)); NAMES.append(name.split()[0])
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and detail:
        print("    " + str(detail).replace("\n", "\n    ")[-3000:])


def run_check_tests(tmp: Path):
    pts = make_points()
    good16 = smooth_embed(pts.lat.values, pts.lon.values).astype(np.float16)

    cache, points, filt = write_case(tmp / "good", pts, good16)
    res = C.run_checks(cache, points, filt)
    ok("C1 a correct float16 cache passes every check",
       not any(r[0] == "FAIL" for r in res) and levels(res, "geography") == ["PASS"]
       and levels(res, "float16") == ["PASS"], C.format_report(cache, res))

    shuffled = good16[np.random.default_rng(3).permutation(len(good16))]
    res = C.run_checks(*write_case(tmp / "shuffled", pts, shuffled))
    ok("C2 rows shuffled relative to their GEOIDs fail the geography check",
       levels(res, "geography") == ["FAIL"], C.format_report(cache, res))

    bad = good16.copy(); bad[10, 2000] = np.nan; bad[11, 5] = np.inf
    res = C.run_checks(*write_case(tmp / "nan", pts, bad))
    geo = [m for l, c, m in res if c == "geography"]
    ok("C3 NaN/inf fail the finite check, and the geography check skips those rows",
       levels(res, "finite") == ["FAIL"] and "2 NaN/infinite values in 2 rows" in str(res)
       and levels(res, "geography") == ["PASS"], geo)

    nan_all = good16.copy(); nan_all[:, 7] = np.nan
    res = C.run_checks(*write_case(tmp / "nancol", pts, nan_all))
    ok("C4 a NaN column fails, and the geography check cannot pass on NaN distances",
       levels(res, "finite") == ["FAIL"] and "FAIL" not in levels(res, "float16")
       and levels(res, "geography") in (["SKIP"], ["FAIL"]), C.format_report(cache, res))

    g = pts["GEOID"].to_numpy(dtype=str).copy(); g[5] = g[6]
    res = C.run_checks(*write_case(tmp / "dupgeo", pts, good16, geoid=g))
    ok("C5 a repeated GEOID fails", levels(res, "geoids") == ["FAIL"], res)

    g = pts["GEOID"].to_numpy(dtype=str).copy(); g[5] = "12345"
    res = C.run_checks(*write_case(tmp / "badgeo", pts, good16, geoid=g))
    ok("C6 a malformed GEOID fails", levels(res, "geoids") == ["FAIL"], res)

    res = C.run_checks(*write_case(tmp / "missing", pts, good16[:-5],
                                   geoid=pts["GEOID"].to_numpy(dtype=str)[:-5]))
    ok("C7 tracts missing from the cache fail coverage", "FAIL" in levels(res, "coverage"), res)

    filt = pd.concat([pts[["GEOID"]], pd.DataFrame({"GEOID": ["99999999999"]})])
    res = C.run_checks(*write_case(tmp / "filtmiss", pts, good16, filtered=filt))
    ok("C8 a filtered tract without an embedding fails coverage",
       "FAIL" in levels(res, "coverage") and "1 filtered tracts have no embedding" in str(res), res)

    extra = {"lat": pts.lat.to_numpy(), "lon": pts.lon.to_numpy()}
    res = C.run_checks(*write_case(tmp / "coords_ok", pts, good16, extra=extra))
    ok("C9 stored coordinates that match tract_points.csv pass",
       "stored coordinates match" in str(res) and "FAIL" not in levels(res, "coverage"), res)

    moved_pts = pts.copy(); moved_pts.loc[[3, 4], "lat"] += 0.01
    res = C.run_checks(*write_case(tmp / "coords_moved", moved_pts, good16, extra=extra))
    ok("C10 points that moved after the build fail coverage (stale cache)",
       "2 tracts have different coordinates" in str(res), res)

    near = good16.copy()
    near[:, 100] = (10.0 + 0.015 * RNG.standard_normal(len(near))).astype(np.float16)
    res = C.run_checks(*write_case(tmp / "warn16", pts, near))
    ok("C11 one dimension at 10 +- 0.015 (r about 0.15) warns on float16 rounding",
       levels(res, "float16") == ["WARN"], C.format_report(cache, res))

    far = good16.copy()
    far[:, 100] = (1000.0 + 0.2 * RNG.standard_normal(len(far))).astype(np.float16)
    res = C.run_checks(*write_case(tmp / "fail16", pts, far))
    ok("C12 one dimension at 1000 +- 0.2 (mostly rounding noise) fails float16 rounding",
       levels(res, "float16")[0] == "FAIL", C.format_report(cache, res))

    broad = good16.copy()
    broad[:, :300] = (10.0 + 0.008 * RNG.standard_normal((len(broad), 300))).astype(np.float16)
    res = C.run_checks(*write_case(tmp / "fail16_broad", pts, broad))
    ok("C12b 300 moderately degraded dimensions fail on total rounding noise",
       levels(res, "float16")[0] == "FAIL", C.format_report(cache, res))

    flat = good16.copy()
    flat[:, 100] = (1000.0 + 0.01 * RNG.standard_normal(len(flat))).astype(np.float16)
    res = C.run_checks(*write_case(tmp / "flat16", pts, flat))
    ok("C12c a dimension flattened by rounding is reported as constant, pointing to the "
       "spot check", "1 constant dimensions" in str(res) and "--spot-check" in str(res),
       C.format_report(cache, res))

    const = good16.copy(); const[:, 50] = 0.5
    res = C.run_checks(*write_case(tmp / "const", pts, const))
    ok("C13 a constant dimension warns", "1 constant dimensions" in str(res)
       and "FAIL" not in levels(res, "float16"), res)

    dup = good16.copy(); dup[20] = dup[21]
    res = C.run_checks(*write_case(tmp / "duprow", pts, dup))
    ok("C14 identical embeddings for two tracts warn", levels(res, "duplicates") == ["WARN"], res)

    good32 = smooth_embed(pts.lat.values, pts.lon.values)
    res = C.run_checks(*write_case(tmp / "f32", pts, good32))
    ok("C15 a float32 cache passes and skips the rounding check",
       levels(res, "float16") == ["SKIP"] and not any(r[0] == "FAIL" for r in res), res)

    wrong = np.zeros((len(pts), 64), dtype=np.float16)
    res = C.run_checks(*write_case(tmp / "shape", pts, wrong))
    ok("C16 a cache that isn't 3072 wide fails structure", levels(res, "structure") == ["FAIL"], res)

    man = {"manifest": np.array(json.dumps({"built_utc": "x", "n_tracts": 5, "dry_run": True,
                                            "limit": 5, "points_sha256": "0" * 64,
                                            "weights_sha256": {"mind.onnx": "a" * 64}}))}
    res = C.run_checks(*write_case(tmp / "manifest", pts, good16, extra=man))
    ok("C17 a dry-run manifest and a changed points file warn",
       "built as a dry run" in str(res) and "has changed since" in str(res), res)

    dpts = pts.copy(); dpts.loc[1, "GEOID"] = dpts.loc[0, "GEOID"]
    res = C.run_checks(*write_case(tmp / "dup_points", dpts, good16, geoid=pts["GEOID"]))
    ok("C18 a repeated GEOID in tract_points.csv fails cleanly",
       "repeat in tract_points.csv" in str(res), res)

    c20 = write_case(tmp / "hash", pts, good16)
    ok("C20 the report records the SHA-256 of the file it checked",
       f"sha256 {C.sha256_file(c20[0])}" in C.format_report(c20[0], C.run_checks(*c20)))

    r = subprocess.run([sys.executable, str(HERE / "check_mind_cache.py"),
                        "--cache", str(tmp / "shuffled/mind_cache.npz"),
                        "--points-csv", str(tmp / "shuffled/tract_points.csv"),
                        "--filtered", str(tmp / "shuffled/filtered.parquet")],
                       capture_output=True, text=True)
    ok("C19 the command line exits 1 on a failing cache and writes the report file",
       r.returncode == 1 and (tmp / "shuffled/mind_cache_check.txt").exists(), r.stdout + r.stderr)

    empty = tmp / "no_cache"; empty.mkdir()
    pts.to_csv(empty / "tract_points.csv", index=False)
    r = subprocess.run([sys.executable, str(HERE / "check_mind_cache.py"),
                        "--cache", str(empty / "mind_cache.npz"),
                        "--points-csv", str(empty / "tract_points.csv")],
                       capture_output=True, text=True)
    ok("C21 with no cache file, the check fails but writes no report (it would carry no "
       "file hash and stick to a cache added later)",
       r.returncode == 1 and "cache not found" in r.stdout
       and not (empty / "mind_cache_check.txt").exists(), r.stdout + r.stderr)



# ---------------------------------------------------------------------------------------
# build_mind_cache.py
# ---------------------------------------------------------------------------------------
def make_standin(weights_dir: Path, input_name: str = "latlon"):
    """A stand-in for MIND with its interface and file layout: mind.onnx plus external
    weights in mind.onnx.data; input float32 N x 2 in [lat, lon] order; output float32
    N x 3072, the same smooth function of location as smooth_embed()."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes = [
        helper.make_node("Mul", [input_name, "deg2rad"], ["rad"]),
        helper.make_node("Gather", ["rad", "i0"], ["lat"], axis=1),
        helper.make_node("Gather", ["rad", "i1"], ["lon"], axis=1),
        helper.make_node("Cos", ["lat"], ["clat"]), helper.make_node("Sin", ["lat"], ["slat"]),
        helper.make_node("Cos", ["lon"], ["clon"]), helper.make_node("Sin", ["lon"], ["slon"]),
        helper.make_node("Mul", ["clat", "clon"], ["x"]),
        helper.make_node("Mul", ["clat", "slon"], ["y"]),
        helper.make_node("Concat", ["x", "y", "slat"], ["xyz"], axis=1),
        helper.make_node("MatMul", ["xyz", "W"], ["proj"]),
        helper.make_node("Add", ["proj", "B"], ["ph"]),
        helper.make_node("Cos", ["ph"], ["embedding"]),
    ]
    inits = [numpy_helper.from_array(np.array([np.pi / 180], np.float32), "deg2rad"),
             numpy_helper.from_array(np.array([0], np.int64), "i0"),
             numpy_helper.from_array(np.array([1], np.int64), "i1"),
             numpy_helper.from_array(W.T.T.astype(np.float32), "W"),
             numpy_helper.from_array(B.astype(np.float32), "B")]
    g = helper.make_graph(nodes, "mind_standin",
                          [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, ["N", 2])],
                          [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", DIM])],
                          inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8  # readable by older onnxruntime releases too
    weights_dir.mkdir(parents=True, exist_ok=True)
    onnx.save_model(m, str(weights_dir / "mind.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="mind.onnx.data", size_threshold=0)


# Python run before main() in the build subprocess: wraps the real (stand-in) session so a
# test can change its inputs or outputs. IN and OUT are set per test.
WRAP = """
import numpy as np, build_mind_cache as B
_real = B.load_session
class _Wrap:
    def __init__(self, s): self.s = s
    def run(self, names, feed):
        x = IN(feed["latlon"]) if IN else feed["latlon"]
        y = self.s.run(names, {"latlon": x})[0]
        return [OUT(y) if OUT else y]
    def get_inputs(self): return self.s.get_inputs()
    def get_providers(self): return self.s.get_providers()
def _load(d, r):
    s, dl = _real(d, r)
    return _Wrap(s), dl
B.load_session = _load
"""


class BuildEnv:
    """A copy of the scripts laid out like the repo, with the stand-in weights and
    synthetic points under its own data/ folder."""

    def __init__(self, root: Path, pts: pd.DataFrame):
        self.repo = root / "repo"
        self.code = self.repo / "src" / "data_retrieval"
        self.code.mkdir(parents=True)
        for f in ("build_mind_cache.py", "check_mind_cache.py"):
            shutil.copy(HERE / f, self.code / f)
        self.acs = self.repo / "data" / "processed" / "ACS"
        self.acs.mkdir(parents=True)
        pts.to_csv(self.acs / "tract_points.csv", index=False)
        pts[["GEOID"]].to_parquet(self.acs / "acs_tracts_filtered.parquet", index=False)
        self.weights = self.repo / "data" / "mind_weights"
        make_standin(self.weights)
        self.real = self.repo / "data" / "processed" / "mind_embeddings"
        self.dry = self.repo / "data" / "processed" / "mind_embeddings_dryrun"

    def run(self, *argv, IN=None, OUT=None, pre=""):
        code = (f"import sys; sys.argv = ['build_mind_cache.py'] + {list(map(str, argv))!r}\n"
                + pre + "\n" + (f"IN = {IN}\nOUT = {OUT}\n" + WRAP if (IN or OUT) else "")
                + "\nimport build_mind_cache as B\nB.main()\n")
        r = subprocess.run([sys.executable, "-c", code], cwd=self.code, capture_output=True,
                           text=True)
        return r.returncode, r.stdout + r.stderr

    def files(self, folder):
        return {q.name: C.sha256_file(q) for q in sorted(folder.glob("*"))} if folder.exists() else {}


def run_build_tests(tmp: Path):
    tmp = tmp / "build_tests"  # own folder: the check tests use names like tmp/shuffled
    tmp.mkdir()
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        print("SKIP build tests: onnx and onnxruntime are needed for the stand-in model")
        return
    sys.path.insert(0, str(HERE))
    import build_mind_cache as BM

    # B0: exact rounding statistics, merged over batches, match a direct computation
    x32 = np.column_stack([RNG.normal(0, 1, 5000), 1000 + 0.3 * RNG.standard_normal(5000)]
                          + [RNG.normal(0, 1, 5000)] * (DIM - 2)).astype(np.float32)
    x16 = x32.astype(np.float16)
    acc = BM.RoundingStats()
    for a in range(0, 5000, 777):
        acc.update(x32[a:a + 777], x16[a:a + 777])
    direct = (x32.astype(np.float64) - x16.astype(np.float64)).std(axis=0) / x32.std(axis=0, dtype=np.float64)
    res = acc.result()
    ok("B0 batch-merged rounding statistics equal a direct computation",
       abs(res["max_r"] - direct.max()) < 1e-9 and abs(res["mean_r2"] - np.mean(direct ** 2)) < 1e-12,
       (res, direct.max(), np.mean(direct ** 2)))

    pts = make_points(n=1500, seed=4)
    env = BuildEnv(tmp / "build", pts)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(env.weights / "mind.onnx"), providers=["CPUExecutionProvider"])
    direct16 = sess.run(None, {"latlon": pts[["lat", "lon"]].to_numpy(np.float32)})[0].astype(np.float16)

    rc, log = env.run()
    npz = np.load(env.real / "mind_cache.npz", allow_pickle=False) if rc == 0 else None
    man = json.loads(str(npz["manifest"])) if npz is not None else {}
    check_txt = (env.real / "mind_cache_check.txt").read_text() if rc == 0 else ""
    ok("B1 full build: exact MIND output in float16, coordinates, manifest, checks and report",
       rc == 0 and np.array_equal(npz["embedding"], direct16)
       and list(npz["geoid"]) == list(pts["GEOID"])
       and np.array_equal(npz["lat"], pd.read_csv(env.acs / "tract_points.csv")["lat"].to_numpy())
       and man["weights_sha256"]["mind.onnx"] == C.sha256_file(env.weights / "mind.onnx")
       and man["points_sha256"] == C.sha256_file(env.acs / "tract_points.csv")
       and man["dry_run"] is False and man["limit"] is None
       and man["weights_downloaded_this_run"] is False
       and "exact, measured at build" in check_txt and "Result: PASS" in check_txt
       and (env.real / "mind_cache_report.txt").exists()
       and (env.real / "mind_cache_manifest.json").exists()
       and not (env.real / "mind_cache.tmp.npz").exists(), log)
    real_files = env.files(env.real)

    rc, log = env.run("--limit", "50")
    dman = json.loads(str(np.load(env.dry / "mind_cache.npz")["manifest"])) if rc == 0 else {}
    ok("B2 --limit is always a dry run: written to the dry-run folder, real cache untouched",
       rc == 0 and "so it is a dry run" in log and dman.get("limit") == 50
       and dman.get("dry_run") is True and (env.dry / "tract_points_subset.csv").exists()
       and "Result: PASS" in (env.dry / "mind_cache_check.txt").read_text()
       and env.files(env.real) == real_files, log)

    rc1, log1 = env.run("--limit", "50", "--out-dir", env.real)
    rc2, log2 = env.run("--dry-run", "--out-dir", env.real / ".." / "mind_embeddings")
    ok("B3 a partial or dry-run build can't target the real folder (any spelling)",
       rc1 != 0 and rc2 != 0 and "Refusing to write a dry-run or partial cache" in log1 + log2
       and env.files(env.real) == real_files, log1 + log2)

    nan_out = "lambda y: np.where(np.arange(len(y))[:, None] == 3, np.nan, y).astype(np.float32)"
    rc, log = env.run(OUT=nan_out)
    ok("B4 NaN from the model: stops before writing; real cache untouched",
       rc != 0 and "returned NaN/inf" in log and env.files(env.real) == real_files, log)

    rc, log = env.run(OUT="lambda y: (y * 1e5).astype(np.float32)")
    rc2, log2 = env.run("--dtype", "float32", "--out-dir", tmp / "f32",
                        OUT="lambda y: (y * 1e5).astype(np.float32)")
    f32 = np.load(tmp / "f32" / "mind_cache.npz") if rc2 == 0 else None
    ok("B5 float16 overflow stops the build; --dtype float32 handles it",
       rc != 0 and "beyond float16's range" in log and env.files(env.real) == real_files
       and rc2 == 0 and f32["embedding"].dtype == np.float32, log + log2)

    bad_filt = pd.concat([pts[["GEOID"]], pd.DataFrame({"GEOID": ["99999999999"]})])
    bad_filt.to_parquet(tmp / "bad_filtered.parquet", index=False)
    rc, log = env.run("--filtered", tmp / "bad_filtered.parquet")
    failed_kept = (env.real / "mind_cache.failed.npz").exists() and \
        (env.real / "mind_cache.failed_check.txt").exists()
    after = env.files(env.real)
    unchanged = all(after.get(k) == v for k, v in real_files.items())  # every old file intact
    rc2, log2 = env.run()
    ok("B6 a failing new cache never replaces the old one; the next good build cleans up",
       rc != 0 and failed_kept and unchanged and "was left unchanged" in log
       and rc2 == 0 and not (env.real / "mind_cache.failed.npz").exists()
       and not (env.real / "mind_cache.failed_check.txt").exists(), log + log2)
    real_files = env.files(env.real)

    flat = ("lambda y: np.concatenate([y[:, :100], (1000 + 0.01 * "
            "np.random.default_rng(len(y)).standard_normal((len(y), 1))).astype(np.float32), "
            "y[:, 101:]], axis=1)")
    rc, log = env.run(OUT=flat)
    ok("B7 a dimension flattened by float16 rounding fails (exact r about 1), old cache kept",
       rc != 0 and "exact, measured at build" in log and "FAIL  float16" in log
       and all(env.files(env.real).get(k) == v for k, v in real_files.items()), log)

    rc, log = env.run("--spot-check", "300")
    spot_txt = (env.real / "mind_cache_spotcheck.txt").read_text() if rc == 0 else ""
    ok("B8 spot check of a correct cache passes and records the cache's SHA-256",
       rc == 0 and "Result: PASS" in log
       and f"cache sha256 {C.sha256_file(env.real / 'mind_cache.npz')}" in spot_txt, log)

    sh = tmp / "shuffled"; sh.mkdir()
    z = dict(np.load(env.real / "mind_cache.npz"))
    z["embedding"] = z["embedding"][np.random.default_rng(1).permutation(len(z["embedding"]))]
    np.savez(sh / "mind_cache.npz", **z)
    rc, log = env.run("--spot-check", "300", "--out-dir", sh)
    ok("B9 spot check catches rows shuffled relative to their GEOIDs", rc == 1
       and "Result: FAIL" in log, log)

    swp = tmp / "swapped"
    rc1, log1 = env.run("--out-dir", swp, IN="lambda x: x[:, ::-1].copy()")
    rc2, log2 = env.run("--spot-check", "300", "--out-dir", swp)
    ok("B10 [lon, lat] input passes the cache checks (as documented) but fails the spot check",
       rc1 == 0 and "Result: PASS" in log1 and rc2 == 1 and "Result: FAIL" in log2, log1 + log2)

    old = tmp / "oldformat"; old.mkdir()
    np.savez(old / "mind_cache.npz", geoid=pts["GEOID"].to_numpy(dtype=str), embedding=direct16)
    rc1, log1 = env.run("--spot-check", "300", "--out-dir", old)
    res = C.run_checks(old / "mind_cache.npz", env.acs / "tract_points.csv",
                       env.acs / "acs_tracts_filtered.parquet")
    ok("B11 a cache in the original format (geoid + embedding) checks and spot-checks",
       rc1 == 0 and "tract_points.csv (the cache stores no coordinates)" in log1
       and not any(r[0] == "FAIL" for r in res), log1 + C.format_report(old, res))

    dpts = pts.copy(); dpts.loc[1, "GEOID"] = dpts.loc[0, "GEOID"]
    dpts.to_csv(tmp / "dup_points.csv", index=False)
    rc, log = env.run("--points-csv", tmp / "dup_points.csv", "--out-dir", tmp / "dup_out")
    ok("B12 repeated GEOIDs in the points file stop the build before embedding",
       rc != 0 and "GEOIDs repeat" in log and not (tmp / "dup_out" / "mind_cache.npz").exists(), log)

    noise = "lambda y: (y + {} * np.random.default_rng(1).standard_normal(y.shape)).astype(np.float32)"
    rc1, log1 = env.run("--spot-check", "300", OUT=noise.format(1e-5))
    ok("B16 float32 differences between machines (~1e-5 of the values' size) pass the spot "
       "check (the old one-float16-step tolerance failed this: values near zero)",
       rc1 == 0 and "Result: PASS" in log1, log1)
    rc2, log2 = env.run("--spot-check", "300", OUT=noise.format(0.02))
    ok("B17 differences of ~3% of a dimension's spread still fail the spot check",
       rc2 == 1 and "Result: FAIL" in log2, log2)

    (env.real / "mind_cache_spotcheck.txt").write_text("Result: FAIL; rebuild it\n")
    rc, log = env.run()
    ok("B15 a successful rebuild removes the old cache's spot-check report",
       rc == 0 and not (env.real / "mind_cache_spotcheck.txt").exists(), log)

    make_standin(tmp / "wrong_input", input_name="coords")
    rc, log = env.run("--weights-dir", tmp / "wrong_input", "--out-dir", tmp / "wi_out")
    ok("B13 a model without a 'latlon' input stops with a clear message",
       rc != 0 and "expected 'latlon'" in log, log)

    fake_hf = ("import types, shutil, sys\n"
               "m = types.ModuleType('huggingface_hub')\n"
               f"def hf_hub_download(repo_id, filename, local_dir, revision):\n"
               f"    shutil.copy({str(env.weights)!r} + '/' + filename, local_dir)\n"
               "m.hf_hub_download = hf_hub_download\nsys.modules['huggingface_hub'] = m\n")
    rc, log = env.run("--weights-dir", tmp / "fresh_weights", "--out-dir", tmp / "dl_out",
                      pre=fake_hf)
    dl = json.loads(str(np.load(tmp / "dl_out" / "mind_cache.npz")["manifest"])) if rc == 0 else {}
    ok("B14 weights downloaded in this run are recorded with their revision",
       rc == 0 and dl.get("weights_downloaded_this_run") is True
       and dl.get("hf_revision_downloaded") == "main", log)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mind_cache_test_"))
    try:
        run_check_tests(tmp)
        run_build_tests(tmp)
    except Exception:
        RESULTS.append(False)
        print(f"FAIL crashed after {NAMES[-1] if NAMES else 'setup'}:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
