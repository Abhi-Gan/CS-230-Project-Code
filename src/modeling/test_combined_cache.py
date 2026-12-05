#!/usr/bin/env python3
"""
test_combined_cache.py -- offline tests for build_combined_cache.py on synthetic caches:
the output equals the notebook cell it replaces (its code copied verbatim below), the
concatenation order and dtype, the refusals, overwrite protection, --compare both ways, and
an end-to-end load through data.load_dataset() with rows aligned by GEOID.

Run from anywhere (seconds; no TensorFlow): python src/modeling/test_combined_cache.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_combined_cache as B  # noqa: E402
import data as D  # noqa: E402
from test_modeling import Repo, write_split  # noqa: E402

RESULTS = []
SCRIPT = HERE / "build_combined_cache.py"


def ok(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond and str(detail) != "":
        print("    " + str(detail).replace("\n", "\n    ")[-2000:])


def cli(*args):
    r = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def write_cache(path: Path, geoid, emb, lat, lon, kind, seed):
    """A cache in build_poi_cache.py / train_hgi.py's layout, rows in a shuffled order."""
    order = np.random.default_rng(seed).permutation(len(geoid))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, geoid=np.asarray(geoid, dtype=str)[order], embedding=emb[order],
             lat=np.asarray(lat, float)[order], lon=np.asarray(lon, float)[order],
             manifest=np.array(json.dumps({"kind": kind})))
    return path


def notebook_reference(poi_cache, hgi_cache):
    """The notebook cell, copied verbatim (minus the print and the file write)."""
    def load_cache(path):
        with np.load(path, allow_pickle=False) as npz:
            return (npz["geoid"].astype(str), npz["embedding"], npz["lat"].astype(float),
                    npz["lon"].astype(float))

    geoid_a, emb_a, lat_a, lon_a = load_cache(poi_cache)
    geoid_b, emb_b, lat_b, lon_b = load_cache(hgi_cache)
    assert set(geoid_a) == set(geoid_b), 'the two caches cover different tracts'

    order_a, order_b = np.argsort(geoid_a), np.argsort(geoid_b)
    geoid_a, emb_a, lat_a, lon_a = geoid_a[order_a], emb_a[order_a], lat_a[order_a], lon_a[order_a]
    geoid_b, emb_b, lat_b = geoid_b[order_b], emb_b[order_b], lat_b[order_b]
    assert (geoid_a == geoid_b).all()
    assert np.abs(lat_a - lat_b).max() < 1e-9, 'the two caches disagree on tract coordinates'

    combined64 = np.concatenate([emb_a.astype(np.float32), emb_b.astype(np.float32)], axis=1)
    return geoid_a, combined64, lat_a, lon_a


def main():
    tmp = Path(tempfile.mkdtemp(prefix="test_combined_"))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rp = Repo(tmp)
        tr = rp.tracts
        g, lat, lon = tr["GEOID"].to_numpy(str), tr["lat"].to_numpy(), tr["lon"].to_numpy()
        n = len(g)
        rng = np.random.default_rng(7)
        poi_emb = rng.standard_normal((n, 5)).astype(np.float32)
        hgi_emb = rng.standard_normal((n, 3)).astype(np.float16)   # cast to float32 on output
        poi_of = dict(zip(g, poi_emb)); hgi_of = dict(zip(g, hgi_emb))
        poi = write_cache(tmp / "poi" / "poi_cache.npz", g, poi_emb, lat, lon, "poi_distance", 1)
        hgi = write_cache(tmp / "hgi" / "hgi_cache.npz", g, hgi_emb, lat, lon, "hgi", 2)

        geoid, emb, la, lo, sources = B.combine([poi, hgi])
        ref = notebook_reference(poi, hgi)
        ok("K1 equals the notebook cell it replaces (geoid, embedding, lat, lon, all exact)",
           np.array_equal(geoid, ref[0]) and emb.dtype == ref[1].dtype
           and np.array_equal(emb, ref[1]) and np.array_equal(la, ref[2])
           and np.array_equal(lo, ref[3]))

        rows_ok = all(np.array_equal(emb[i, :5], poi_of[gg])
                      and np.array_equal(emb[i, 5:], hgi_of[gg].astype(np.float32))
                      for i, gg in enumerate(geoid))
        ok("K2 rows sorted by GEOID; the first cache's columns come first; float16 input "
           "cast to float32; each row is its own tract's features",
           list(geoid) == sorted(geoid) and emb.shape == (n, 8) and emb.dtype == np.float32
           and rows_ok and [s["width"] for s in sources] == [5, 3]
           and [s["kind"] for s in sources] == ["poi_distance", "hgi"])

        h16a = write_cache(tmp / "f16" / "a.npz", g, hgi_emb, lat, lon, "hgi", 4)
        h16b = write_cache(tmp / "f16" / "b.npz", g, hgi_emb[:, ::-1].copy(), lat, lon, "hgi", 5)
        emb16 = B.combine([h16a, h16b])[1]
        ok("K2b all-float16 inputs still give float32 output, as the notebook's cast does "
           "(with one float32 input numpy would promote anyway, so K2 alone can't tell)",
           emb16.dtype == np.float32 and emb16.shape == (n, 6))

        def refuses(paths, text):
            """True only for a CombineError naming the problem; any other exception (e.g.
            a numpy shape error from a check that didn't fire) counts as not refused."""
            try:
                B.combine(paths)
            except B.CombineError as e:
                return text in str(e)
            except Exception:
                return False
            return False

        fewer = write_cache(tmp / "x" / "fewer.npz", g[:-1], hgi_emb[:-1], lat[:-1], lon[:-1],
                            "hgi", 3)
        lat_off = write_cache(tmp / "x" / "lat.npz", g, hgi_emb, lat + 1e-6, lon, "hgi", 3)
        lon_off = write_cache(tmp / "x" / "lon.npz", g, hgi_emb, lat, lon + 1e-6, "hgi", 3)
        dup_g = g.copy(); dup_g[1] = dup_g[0]
        dup = write_cache(tmp / "x" / "dup.npz", dup_g, hgi_emb, lat, lon, "hgi", 3)
        nolon = tmp / "x" / "nolon.npz"
        np.savez(nolon, geoid=g, embedding=hgi_emb, lat=lat)
        ok("K3 refuses different tracts, moved lat, moved lon (which the notebook didn't "
           "check), repeated GEOIDs, a cache without lon, and a single cache",
           refuses([poi, fewer], "cover different tracts")
           and refuses([poi, lat_off], "disagree on tract coordinates")
           and refuses([poi, lon_off], "disagree on tract coordinates")
           and refuses([poi, dup], "GEOIDs repeat")
           and refuses([poi, nolon], "lacks ['lon']")
           and refuses([poi], "at least two"))

        out = tmp / "out" / "combined_cache.npz"
        rc1, log1 = cli("--cache", poi, "--cache", hgi, "--out", out)
        first = out.read_bytes() if out.exists() else b""
        rc2, log2 = cli("--cache", poi, "--cache", hgi, "--out", out)
        kept = out.read_bytes() == first
        rc3, log3 = cli("--cache", poi, "--cache", hgi, "--out", out, "--force")
        with np.load(out, allow_pickle=False) as npz:
            man = json.loads(str(npz["manifest"]))
            written_ok = np.array_equal(npz["embedding"], emb) and np.array_equal(npz["geoid"], geoid)
        ok("K4 writes the cache; refuses to overwrite it without --force (leaving it "
           "untouched); --force overwrites; no .partial file is left behind",
           rc1 == 0 and rc2 == 1 and "exists" in log2 and kept and rc3 == 0 and written_ok
           and not list(out.parent.glob("*.partial")), log1 + log2 + log3)
        ok("K5 manifest: kind poi_distance_hgi, sources as plain paths (the notebook's shape), "
           "plus each source's kind, width and SHA-256",
           man["kind"] == "poi_distance_hgi" and man["sources"] == [str(poi), str(hgi)]
           and [s["sha256"] for s in man["source_details"]]
           == [B.sha256_file(poi), B.sha256_file(hgi)])

        before = out.read_bytes()
        rc4, log4 = cli("--cache", poi, "--cache", hgi, "--compare", out)
        with np.load(out, allow_pickle=False) as npz:
            arrs = {k: npz[k] for k in npz.files}
        arrs["embedding"] = arrs["embedding"].copy(); arrs["embedding"][4, 6] += 1e-3
        tweaked = tmp / "out" / "tweaked.npz"
        np.savez(tweaked, **arrs)
        rc5, log5 = cli("--cache", poi, "--cache", hgi, "--compare", tweaked)
        swapped_out = tmp / "out" / "swapped.npz"
        rc6, log6 = cli("--cache", hgi, "--cache", poi, "--compare", out)
        ok("K6 --compare: identical arrays pass; one changed value fails naming the "
           "embedding; the reverse cache order fails; nothing is written",
           rc4 == 0 and "identical arrays" in log4 and rc5 == 1
           and "DIFFERS  embedding" in log5 and rc6 == 1 and out.read_bytes() == before
           and not swapped_out.exists(), log4 + log5 + log6)

        split = write_split(rp, tmp / "split.parquet")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = D.load_dataset(split, cache_path=out, cache_kind="poi_distance_hgi",
                                hash_inputs=False, **{k: v for k, v in rp.paths().items()
                                                      if k != "cache_path"})
        loaded_ok = all(np.array_equal(ds.X[i, :5], poi_of[gg])
                        and np.array_equal(ds.X[i, 5:], hgi_of[gg].astype(np.float32))
                        for i, gg in enumerate(ds.tracts["GEOID"]))
        ok("K7 end to end: data.load_dataset() accepts the combined cache and every tract's "
           "row is its own POI then HGI features",
           ds.X.shape == (n, 8) and loaded_ok
           and ds.info["cache_manifest"]["kind"] == "poi_distance_hgi")
    except Exception:
        RESULTS.append(False)
        print("FAIL crashed:\n" + traceback.format_exc())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} tests passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
