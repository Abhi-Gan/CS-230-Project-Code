"""
correlogram.py -- residual correlogram by neighbor rank, for choosing U4's buffer k.

U4 (Overleaf notes): choose k before evaluation from a residual correlogram: out-of-fold
residuals of chunked-penalty ridge on MIND (D8) from 5-fold CV over random training
tracts, averaged over training targets with the U2 weights (D12: uniform); take the
smallest k at which neighbors' residual correlation falls below 0.1.

Neighbor rank j means the same thing as in build_splits.py's buffer: the j-th nearest
tract out of ALL tracts (acs_tracts_all.parquet, so excluded tracts still count), by
straight-line distance between representative points on the unit sphere. A buffer of k
drops ranks 1..k around each held-out tract.

For each rank j and target v, rho[j, v] is the Pearson correlation, over pool tracts i
(buffer_correlogram.py's --pool; never the held-out PUMAs by default) whose j-th neighbor
is also in the pool and where both residuals are observed, between i's residual and that
neighbor's. (A pair i, n appears twice when each
is among the other's j nearest; that only reweights pairs, it doesn't bias rho.) The
curve is the weighted mean over targets (D12: uniform), renormalized over targets with a
finite rho.

choose_k(curve, cutoff) returns the smallest rank whose correlation is below the cutoff.
That rank itself goes into the buffer, so the nearest training tract a held-out tract
can have is at rank k + 1 or farther: by the rule's literal reading, this is one rank
more conservative than the minimal buffer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088


def unit_xyz(lat, lon) -> np.ndarray:
    """Points on the unit sphere, as in build_splits.build_kdtree."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord_to_km(chord):
    """Great-circle distance in km for a unit-sphere chord length."""
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.asarray(chord) / 2.0, 0.0, 1.0))


def neighbor_ranks(all_ids, all_lat, all_lon, query_ids, kmax: int):
    """For each query tract, its kmax nearest tracts out of all tracts with a point
    (itself excluded by id, so a tract sharing its point with another doesn't shift the
    ranks), as indices into all_ids, and their distances in km. Query tracts must be
    among all_ids. Returns (index (n, kmax) into all_ids, km (n, kmax))."""
    all_ids = pd.Index(np.asarray(all_ids).astype(str))
    if all_ids.has_duplicates:
        raise ValueError("GEOIDs repeat in the all-tracts points")
    lat, lon = np.asarray(all_lat, float), np.asarray(all_lon, float)
    located = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon))
    if kmax >= len(located):
        raise ValueError(f"kmax {kmax} must be below the number of located tracts {len(located)}")
    xyz = unit_xyz(lat[located], lon[located])
    where = np.full(len(all_ids), -1)
    where[located] = np.arange(len(located))
    qa = all_ids.get_indexer(np.asarray(query_ids).astype(str))
    if (qa < 0).any() or (where[qa] < 0).any():
        bad = np.asarray(query_ids)[(qa < 0) | (where[np.maximum(qa, 0)] < 0)][0]
        raise ValueError(f"query tract {bad} has no point in the all-tracts file")
    qi = where[qa]
    dist, idx = cKDTree(xyz).query(xyz[qi], k=kmax + 1)
    keep = idx != qi[:, None]
    # drop the tract itself; if it isn't among the kmax + 1 (identical points), drop the last
    keep[keep.all(axis=1), -1] = False
    nb = located[idx[keep].reshape(len(qi), kmax)]
    km = chord_to_km(dist[keep].reshape(len(qi), kmax))
    return nb, km


def residual_correlogram(res: np.ndarray, nbr: np.ndarray):
    """res: (n, V) residuals (NaN = missing); nbr: (n, kmax), the row of each tract's
    j-th neighbor in res, or -1 if that neighbor has no residuals (not in the training
    pool). Returns rho (kmax, V), NaN where fewer than 3 pairs or no variance, and the
    pair counts (kmax, V)."""
    n, V = res.shape
    kmax = nbr.shape[1]
    rho = np.full((kmax, V), np.nan)
    npairs = np.zeros((kmax, V), dtype=int)
    fin = np.isfinite(res)
    r0 = np.where(fin, res, 0.0)
    for j in range(kmax):
        has = nbr[:, j] >= 0
        a, af = r0[has], fin[has]
        b, bf = r0[nbr[has, j]], fin[nbr[has, j]]
        m = af & bf
        cnt = m.sum(axis=0)
        npairs[j] = cnt
        c = np.maximum(cnt, 1)
        am = np.where(m, a, 0.0).sum(axis=0) / c
        bm = np.where(m, b, 0.0).sum(axis=0) / c
        da, db = np.where(m, a - am, 0.0), np.where(m, b - bm, 0.0)
        saa, sbb, sab = (da * da).sum(axis=0), (db * db).sum(axis=0), (da * db).sum(axis=0)
        good = (cnt >= 3) & (saa > 0) & (sbb > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho[j] = np.where(good, sab / np.sqrt(saa * sbb), np.nan)
    return rho, npairs


def weighted_curve(rho: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean over targets at each rank (D12's uniform weights in practice),
    renormalized over finite values."""
    ok = np.isfinite(rho)
    w = np.where(ok, weights[None, :], 0.0)
    tot = w.sum(axis=1)
    num = (np.where(ok, rho, 0.0) * w).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), np.nan)


def choose_k(curve: np.ndarray, cutoff: float):
    """Smallest rank (1-based) whose correlation is below cutoff; None if none is within
    the curve. Ranks with NaN correlation don't count as below."""
    below = np.flatnonzero(np.nan_to_num(curve, nan=np.inf) < cutoff)
    return int(below[0]) + 1 if len(below) else None


def max_after(curve: np.ndarray, k):
    """Largest correlation at ranks beyond k (does the curve stay below the cutoff?)."""
    if k is None or k >= len(curve):
        return float("nan")
    tail = curve[k:]
    return float(np.nanmax(tail)) if np.isfinite(tail).any() else float("nan")
