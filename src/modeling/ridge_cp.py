"""
ridge_cp.py -- chunked-penalty ridge on MIND (D8), with exact cross-validation computed
from per-fold sufficient statistics.

The model, for one target and one configuration (input width w, penalty ratio gamma):
  - features: the first w MIND dimensions, standardized with the mean and SD of all of
    the fold's training tracts, whether or not the target is observed there (as the MLP
    standardizes its inputs once per fold; population SD; a constant feature, found
    exactly by its minimum equaling its maximum, keeps SD 1), then MIND's
    nested chunk j (dims [0,64), [64,128), [128,256), ..., [2048,3072); j = 0..6)
    multiplied by gamma^(-j/2) (D7);
  - ridge with an unpenalized intercept, minimizing ||y - b - Z w||^2 + alpha ||w||^2
    (sum of squares, as scikit-learn's Ridge). On the standardized features that is
    MIND's chunked penalty, alpha * sum_j gamma^j ||w_j||^2;
  - alpha on D8's grid, 10^-4 to 10^6 in half-decade steps (ALPHAS).
Configurations (D6, 11 in all): widths 64, 128, ..., 3072 at gamma = 1 (truncation), and
gamma in {3, 10, 100, 1000} at full width (penalty).

Missing targets are dropped, never imputed: each target is fit on the training tracts
where it is observed and scored on the validation tracts where it is observed. Targets
missing in exactly the same tracts (e.g. all cells of a table, which share a
denominator) share one fit, a "missingness pattern". Imputing would be faster but bias
the baseline toward the mean, which would flatter our model.

Exactness and speed: everything is computed from per-fold sums (row counts, feature
sums, Gram matrices X'X, X'y, and target sums and squares), so the data is read once.
One eigendecomposition per (fold, pattern, configuration) then gives the validation
error at every alpha in closed form. test_modeling.py checks every R^2 against a direct
per-target solve on the actual rows.

R^2 on a validation fold is 1 - SSE / SST, with SST around that fold's own mean of the
target, so a constant offset between states counts against the model.
"""
from __future__ import annotations

import time

import numpy as np

MIND_EDGES = (0, 64, 128, 256, 512, 1024, 2048, 3072)  # MIND's nested chunk boundaries
ALPHAS = 10.0 ** np.arange(-4.0, 6.0 + 1e-9, 0.5)      # D8: 21 values
GAMMAS_D8 = (1, 3, 10, 100, 1000)


def chunk_edges(d: int) -> tuple:
    """Chunk boundaries for a d-wide input; d must be one of MIND's nested widths."""
    if d not in MIND_EDGES[1:]:
        raise ValueError(f"input width {d} isn't one of MIND's nested widths {MIND_EDGES[1:]}")
    return tuple(e for e in MIND_EDGES if e <= d)


def chunk_scale(d: int, gamma: float) -> np.ndarray:
    """Per-dimension factor gamma^(-j/2) for MIND chunk j (D7)."""
    edges = chunk_edges(d)
    s = np.empty(d)
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        s[a:b] = float(gamma) ** (-j / 2.0)
    return s


def d6_configs(d: int):
    """D6's 11 configurations for a d-wide cache: (width, gamma) pairs."""
    widths = chunk_edges(d)[1:]
    return [(w, 1.0) for w in widths] + [(d, float(g)) for g in GAMMAS_D8 if g != 1]


def missingness_patterns(Y: np.ndarray):
    """Group targets by identical missing-row sets. Returns a list of (target indices,
    missing row indices), rows indexing Y."""
    miss = np.isnan(Y)
    groups = {}
    for v in range(Y.shape[1]):
        key = np.packbits(miss[:, v]).tobytes()
        groups.setdefault(key, []).append(v)
    return [(np.array(vs), np.flatnonzero(miss[:, vs[0]])) for vs in groups.values()]


def _sums(X, rows, Y0=None, chunk=4096):
    """Row count, feature sums, Gram matrix (and X'Y0, Y0 sums and squares) over rows,
    accumulated in float64 in row chunks. rows index X; Y0, if given, is aligned with
    rows by position (Y0[i] belongs to rows[i])."""
    d = X.shape[1]
    n, s, G = len(rows), np.zeros(d), np.zeros((d, d))
    XY = sy = syy = None
    if Y0 is not None:
        XY, sy, syy = np.zeros((d, Y0.shape[1])), np.zeros(Y0.shape[1]), np.zeros(Y0.shape[1])
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        x = X[r].astype(np.float64)
        s += x.sum(axis=0)
        G += x.T @ x
        if Y0 is not None:
            y = Y0[a:a + chunk]
            XY += x.T @ y
            sy += y.sum(axis=0)
            syy += (y * y).sum(axis=0)
    return n, s, G, XY, sy, syy


def fold_sd(n, s, G, xmin, xmax):
    """Population SD of each feature over a fold's training rows, from their sums. A
    feature is constant exactly when its maximum equals its minimum; it gets SD 1 (its
    scatter is zero, so it can't affect the fit). Detecting this from the computed
    variance instead is fragile: mean(x^2) - mean(x)^2 leaves rounding noise of either
    sign for float32 inputs, and a positive residue of ~1e-11 would scale the feature up
    by ~1e5 and turn that noise into a fitted direction."""
    var = np.diag(G) / n - (s / n) ** 2
    sd = np.sqrt(np.clip(var, 0.0, None))
    const = xmax == xmin
    sd[const] = 1.0
    sd[~const & (sd == 0)] = 1.0  # non-constant but variance lost to rounding: leave unscaled
    return sd


def cross_validate(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, folds: np.ndarray,
                   configs, alphas=ALPHAS, log=print):
    """Exact K-fold ridge CV. X: N x d (any float dtype); Y: N x V with NaN = missing;
    rows: the training-pool rows to use; folds: fold id (0..K-1) for each of those rows.
    Returns R2 with shape (K, n_configs, n_alphas, V) and n_val with shape (K, V)."""
    rows = np.asarray(rows)
    folds = np.asarray(folds)
    K = int(folds.max()) + 1
    d, V = X.shape[1], Y.shape[1]
    for w, _ in configs:
        chunk_edges(w)  # validates each width
        if w > d:
            raise ValueError(f"config width {w} exceeds the input width {d}")
    Yp = Y[rows]
    Y0 = np.where(np.isnan(Yp), 0.0, Yp)
    patterns = missingness_patterns(Yp)
    log(f"{len(rows):,} training-pool tracts, {K} folds, {V} targets in {len(patterns)} "
        f"missingness patterns, {len(configs)} configurations, {len(alphas)} alphas")

    t0 = time.time()
    fold_rows = [np.flatnonzero(folds == f) for f in range(K)]  # positions within rows
    stats = [_sums(X, rows[fr], Y0[fr]) for fr in fold_rows]
    tot = [sum(st[i] for st in stats) for i in range(6)]
    # each fold's feature minimum and maximum, for exact constant-feature detection
    fmin = np.array([X[rows[fr]].min(axis=0) for fr in fold_rows], dtype=np.float64)
    fmax = np.array([X[rows[fr]].max(axis=0) for fr in fold_rows], dtype=np.float64)
    log(f"per-fold sums: {time.time() - t0:.1f}s")

    fold_of = folds  # fold of each training-pool position
    R2 = np.full((K, len(configs), len(alphas), V), np.nan)
    n_val = np.zeros((K, V), dtype=int)
    alphas = np.asarray(alphas, dtype=float)
    t0 = time.time()
    for f in range(K):
        nf, sf, Gf, XYf, syf, syyf = stats[f]
        bn, bs, bG = tot[0] - nf, tot[1] - sf, tot[2] - Gf
        bXY, bsy = tot[3] - XYf, tot[4] - syf
        sd = fold_sd(bn, bs, bG, np.delete(fmin, f, axis=0).min(axis=0),
                     np.delete(fmax, f, axis=0).max(axis=0))
        Dinv = 1.0 / sd
        for T, miss in patterns:
            m_tr = miss[fold_of[miss] != f]
            m_va = miss[fold_of[miss] == f]
            n_mt, s_mt, G_mt, _, _, _ = _sums(X, rows[m_tr])
            n_mv, s_mv, G_mv, _, _, _ = _sums(X, rows[m_va])
            nR, sR, GR = bn - n_mt, bs - s_mt, bG - G_mt
            nv, sv, Gv = nf - n_mv, sf - s_mv, Gf - G_mv
            n_val[f, T] = nv
            if nR < 2 or nv < 2:
                continue
            xbar = sR / nR
            C = GR - nR * np.outer(xbar, xbar)                 # training scatter
            sy_tr = bsy[T]
            ybar = sy_tr / nR
            b = bXY[:, T] - np.outer(xbar, sy_tr)              # sum (x - xbar)(y - ybar)
            Vc = Gv - np.outer(sv, xbar) - np.outer(xbar, sv) + nv * np.outer(xbar, xbar)
            syv, syyv = syf[T], syyf[T]
            t = XYf[:, T] - np.outer(xbar, syv) - np.outer(sv - nv * xbar, ybar)
            rr = syyv - 2 * ybar * syv + nv * ybar ** 2        # sum (y - ybar)^2, val rows
            sst = syyv - syv ** 2 / nv                         # around the fold's own mean
            ok = sst > 1e-12 * np.maximum(syyv, 1e-300)
            for c, (w, gamma) in enumerate(configs):
                a = Dinv[:w] * chunk_scale(w, gamma)
                A = a[:, None] * C[:w, :w] * a[None, :]
                lam, Q = np.linalg.eigh(A)
                lam = np.clip(lam, 0.0, None)
                u = Q.T @ (a[:, None] * b[:w])
                H = Q.T @ (a[:, None] * Vc[:w, :w] * a[None, :]) @ Q
                tq = Q.T @ (a[:, None] * t[:w])
                for k, alpha in enumerate(alphas):
                    z = u / (lam + alpha)[:, None]
                    sse = np.einsum("iv,iv->v", z, H @ z) - 2 * np.einsum("iv,iv->v", z, tq) + rr
                    r2 = np.where(ok, 1.0 - sse / np.where(ok, sst, 1.0), np.nan)
                    R2[f, c, k, T] = r2
        log(f"fold {f + 1}/{K}: {time.time() - t0:.0f}s elapsed")
    return R2, n_val


# ---------------------------------------------------------------------------------------
# selection and summaries
# ---------------------------------------------------------------------------------------
def _nanargmax(a, axis):
    """argmax ignoring NaN; -1 where every value is NaN."""
    filled = np.where(np.isnan(a), -np.inf, a)
    idx = filled.argmax(axis=axis)
    return np.where(np.isfinite(filled.max(axis=axis)), idx, -1)


def select(R2: np.ndarray):
    """Per-target alpha selection for each configuration, two ways.
    'all folds': alpha maximizing the mean R^2 over all folds, scored on those same folds
      (optimistic: the folds that choose alpha also score it).
    'held-out fold': for each fold, alpha chosen on the other folds' mean R^2 and scored
      on that fold, then averaged over folds (closer to an honest estimate).
    Returns dict of arrays shaped (n_configs, V), plus per-fold scores (K, n_configs, V)."""
    import warnings
    K, nC, nA, V = R2.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN, handled
        mean_all = np.nanmean(R2, axis=0)                        # (nC, nA, V)
        best_all = _nanargmax(mean_all, axis=1)                  # (nC, V)
        score_all = np.take_along_axis(mean_all, np.clip(best_all, 0, None)[:, None, :],
                                       axis=1)[:, 0, :]
        score_all = np.where(best_all >= 0, score_all, np.nan)
        per_fold = np.full((K, nC, V), np.nan)
        for f in range(K):
            others = np.nanmean(np.delete(R2, f, axis=0), axis=0)  # (nC, nA, V)
            bf = _nanargmax(others, axis=1)
            sc = np.take_along_axis(R2[f], np.clip(bf, 0, None)[:, None, :], axis=1)[:, 0, :]
            per_fold[f] = np.where(bf >= 0, sc, np.nan)
        score_heldout = np.nanmean(per_fold, axis=0)
    return {"best_alpha_index": best_all, "r2_all_folds": score_all,
            "r2_heldout_fold": score_heldout, "r2_heldout_per_fold": per_fold}


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean over targets with a finite value, renormalizing the weights."""
    ok = np.isfinite(values)
    if not ok.any():
        return float("nan")
    return float(np.sum(values[ok] * weights[ok]) / np.sum(weights[ok]))
