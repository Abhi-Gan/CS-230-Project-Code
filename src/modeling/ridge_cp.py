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

Scores. For each fold and target, SSE (squared error) and SST (variance around that
fold's own mean of the target, so a constant offset between states counts as error).
Each target's R^2 pools its folds: 1 - sum(SSE) / sum(SST) over the folds where it was
scored (at least two observed validation tracts). Averaging per-fold R^2 instead is
unstable: in a fold where a target barely varies (subway commuting in states without
subways), SST is near zero, so even tiny errors give a hugely negative R^2. Pooling
lets such a fold count in proportion to its variance, and a fold where the target is
constant still adds its errors. The per-fold R^2 is kept for diagnostics.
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


def _minmax(X, rows, chunk=8192):
    """Feature minimum and maximum over rows, in row chunks (float64)."""
    lo = np.full(X.shape[1], np.inf)
    hi = np.full(X.shape[1], -np.inf)
    for a in range(0, len(rows), chunk):
        x = X[rows[a:a + chunk]].astype(np.float64)
        lo, hi = np.minimum(lo, x.min(axis=0)), np.maximum(hi, x.max(axis=0))
    return lo, hi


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
                   configs, alphas=ALPHAS, log=print, plain: bool = False, only_fold=None,
                   exclude=None, include_train: bool = True):
    """Exact K-fold ridge CV. X: N x d (any float dtype); Y: N x V with NaN = missing;
    rows: the training-pool rows to use; folds: fold id (0..K-1) for each of those rows.
    plain=True: inputs that aren't MIND (e.g. an MLP embedding, for U5's probes): any
    widths up to X's width, no chunk scaling (gamma must be 1). only_fold=f: fit on the
    other folds and score only fold f (the other folds' outputs stay NaN).
    exclude: optional list of K boolean arrays over rows' positions; exclude[f] marks
    training-pool tracts never fit on when validating fold f (D14's fold buffer: other
    folds' tracts among the k nearest of a fold-f tract). Their sums are subtracted, so
    the fit is still exact; feature SDs and the constant-feature check use exactly the
    rows fit on.
    include_train (default True): also score each fold's fit on its own training rows
    (in-sample, the generalization-gap analog of run_coordinate_baseline.py's leave-one-
    out training number): the exact same model (fit on fold f's training rows, excluding
    the fold buffer), evaluated on those same rows against their own mean -- how well
    ridge explains the data it was given, not held out at all. On by default: it adds no
    new eigendecomposition or matrix product (the model's training-side Gram matrix is
    already diagonalized by Q for the validation score, so Q.T @ A @ Q is exactly
    diag(lam) and the training cross term is exactly u; only the training sum of squares,
    O(V) per fold/pattern, is new), so every caller gets it for a cost too small to
    matter; pass False to skip computing and returning it.
    Returns a dict of arrays:
        sse    (K, n_configs, n_alphas, V)  squared error on each validation fold
        sst    (K, V)  variance around each validation fold's own mean (>= 0)
        r2     (K, n_configs, n_alphas, V)  per-fold R^2 (diagnostics; NaN where SST ~ 0)
        n_val  (K, V)  observed validation tracts
        sse_train, sst_train, n_train  (same shapes; only if include_train) the in-sample
            analogs, SST around the fit's own mean (so it coincides with the sum of
            squares used to build the fit; unlike sst, there's no separate "fold's own
            mean" to pick)
    SSE and SST are NaN where a target has fewer than 2 observed validation tracts."""
    rows = np.asarray(rows)
    folds = np.asarray(folds)
    K = int(folds.max()) + 1
    d, V = X.shape[1], Y.shape[1]
    for w, g in configs:
        if plain:
            if not 1 <= w <= d or g != 1:
                raise ValueError(f"plain configs need 1 <= width <= {d} and gamma 1; got {(w, g)}")
        else:
            chunk_edges(w)  # validates each width
        if w > d:
            raise ValueError(f"config width {w} exceeds the input width {d}")
    Yp = Y[rows]
    Y0 = np.where(np.isnan(Yp), 0.0, Yp)
    patterns = missingness_patterns(Yp)
    if exclude is not None:
        exclude = [np.asarray(e, bool) for e in exclude]
        if len(exclude) != K or any(e.shape != (len(rows),) for e in exclude):
            raise ValueError(f"exclude must be {K} boolean arrays over the {len(rows)} rows")
        if any((e & (folds == f)).any() for f, e in enumerate(exclude)):
            raise ValueError("exclude[f] may not contain fold f's own (validation) rows")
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
    SSE = np.full((K, len(configs), len(alphas), V), np.nan)
    SST = np.full((K, V), np.nan)
    n_val = np.zeros((K, V), dtype=int)
    if include_train:
        SSE_tr = np.full((K, len(configs), len(alphas), V), np.nan)
        SST_tr = np.full((K, V), np.nan)
        n_train = np.zeros((K, V), dtype=int)
    alphas = np.asarray(alphas, dtype=float)
    t0 = time.time()
    for f in (range(K) if only_fold is None else [int(only_fold)]):
        nf, sf, Gf, XYf, syf, syyf = stats[f]
        bn, bs, bG = tot[0] - nf, tot[1] - sf, tot[2] - Gf
        bXY, bsy, bsyy = tot[3] - XYf, tot[4] - syf, tot[5] - syyf
        ex = exclude[f] if exclude is not None else np.zeros(len(rows), bool)
        if ex.any():                                   # the fold buffer: subtract its sums
            exr = np.flatnonzero(ex)
            ne, se_, Ge, XYe, sye, syye = _sums(X, rows[exr], Y0[exr])
            bn, bs, bG, bXY, bsy, bsyy = bn - ne, bs - se_, bG - Ge, bXY - XYe, bsy - sye, bsyy - syye
            fit_pos = np.flatnonzero((fold_of != f) & ~ex)
            xmin, xmax = _minmax(X, rows[fit_pos])
        else:
            xmin = np.delete(fmin, f, axis=0).min(axis=0)
            xmax = np.delete(fmax, f, axis=0).max(axis=0)
        sd = fold_sd(bn, bs, bG, xmin, xmax)
        Dinv = 1.0 / sd
        for T, miss in patterns:
            m_tr = miss[(fold_of[miss] != f) & ~ex[miss]]
            m_va = miss[fold_of[miss] == f]
            n_mt, s_mt, G_mt, _, _, _ = _sums(X, rows[m_tr])
            n_mv, s_mv, G_mv, _, _, _ = _sums(X, rows[m_va])
            nR, sR, GR = bn - n_mt, bs - s_mt, bG - G_mt
            nv, sv, Gv = nf - n_mv, sf - s_mv, Gf - G_mv
            n_val[f, T] = nv
            if include_train:
                n_train[f, T] = nR
            if nR < 2:
                continue  # can't fit at all: no training-side scatter, so no val side either
            xbar = sR / nR
            C = GR - nR * np.outer(xbar, xbar)                 # training scatter
            sy_tr = bsy[T]
            ybar = sy_tr / nR
            b = bXY[:, T] - np.outer(xbar, sy_tr)              # sum (x - xbar)(y - ybar)
            if include_train:
                rr_tr = bsyy[T] - sy_tr ** 2 / nR              # sum (y - ybar)^2, fit rows
                ok_tr = rr_tr > 1e-12 * np.maximum(bsyy[T], 1e-300)
                SST_tr[f, T] = np.where(ok_tr, np.maximum(rr_tr, 0.0), 0.0)
            have_val = nv >= 2             # training-side scoring needs none of this
            if have_val:
                Vc = Gv - np.outer(sv, xbar) - np.outer(xbar, sv) + nv * np.outer(xbar, xbar)
                syv, syyv = syf[T], syyf[T]
                t = XYf[:, T] - np.outer(xbar, syv) - np.outer(sv - nv * xbar, ybar)
                rr = syyv - 2 * ybar * syv + nv * ybar ** 2    # sum (y - ybar)^2, val rows
                sst = syyv - syv ** 2 / nv                     # around the fold's own mean
                ok = sst > 1e-12 * np.maximum(syyv, 1e-300)
                SST[f, T] = np.where(ok, np.maximum(sst, 0.0), 0.0)  # constant fold: SST 0
            for c, (w, gamma) in enumerate(configs):
                a = Dinv[:w] if plain else Dinv[:w] * chunk_scale(w, gamma)
                A = a[:, None] * C[:w, :w] * a[None, :]
                lam, Q = np.linalg.eigh(A)
                lam = np.clip(lam, 0.0, None)
                u = Q.T @ (a[:, None] * b[:w])
                if have_val:
                    H = Q.T @ (a[:, None] * Vc[:w, :w] * a[None, :]) @ Q
                    tq = Q.T @ (a[:, None] * t[:w])
                for k, alpha in enumerate(alphas):
                    z = u / (lam + alpha)[:, None]
                    if include_train:
                        # H_tr = Q.T @ A @ Q = diag(lam) and tq_tr = u exactly (Q diagonalizes
                        # A by construction), so no extra matrix products are needed here, and
                        # unlike the validation side this needs no held-out rows at all.
                        sse_tr = np.einsum("iv,iv->v", z, lam[:, None] * z) \
                            - 2 * np.einsum("iv,iv->v", z, u) + rr_tr
                        SSE_tr[f, c, k, T] = np.maximum(sse_tr, 0.0)
                    if have_val:
                        sse = np.einsum("iv,iv->v", z, H @ z) - 2 * np.einsum("iv,iv->v", z, tq) + rr
                        r2 = np.where(ok, 1.0 - sse / np.where(ok, sst, 1.0), np.nan)
                        R2[f, c, k, T] = r2
                        SSE[f, c, k, T] = np.maximum(sse, 0.0)  # exact SSE >= 0; clip rounding
        log(f"fold {f + 1}/{K}: {time.time() - t0:.0f}s elapsed")
    out = {"sse": SSE, "sst": SST, "r2": R2, "n_val": n_val}
    if include_train:
        out.update(sse_train=SSE_tr, sst_train=SST_tr, n_train=n_train)
    return out


def oof_predictions(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, folds: np.ndarray,
                    config, alpha_index: np.ndarray, alphas=ALPHAS, log=print) -> np.ndarray:
    """Out-of-fold predictions for one configuration (width, gamma): each training-pool
    tract is predicted by the fit on the other folds, the same model as cross_validate
    (features standardized with all of the fold's training rows, chunk-scaled; intercept
    unpenalized; each target fit where it is observed). alpha_index: (K, V), the alpha
    for each fold and target (e.g. select()'s held-out-fold choice); -1 leaves it NaN.
    Returns P (len(rows), V), aligned with rows; NaN where the target is missing, its fit
    has fewer than 2 training rows, or alpha_index is -1. Residuals are Y[rows] - P."""
    rows = np.asarray(rows)
    folds = np.asarray(folds)
    K = int(folds.max()) + 1
    w, gamma = config
    chunk_edges(w)
    if w > X.shape[1]:
        raise ValueError(f"config width {w} exceeds the input width {X.shape[1]}")
    alpha_index = np.asarray(alpha_index)
    if alpha_index.shape != (K, Y.shape[1]):
        raise ValueError(f"alpha_index must be (K, V) = {(K, Y.shape[1])}, got {alpha_index.shape}")
    alphas = np.asarray(alphas, dtype=float)
    Yp = Y[rows]
    Y0 = np.where(np.isnan(Yp), 0.0, Yp)
    patterns = missingness_patterns(Yp)
    P = np.full(Yp.shape, np.nan)

    t0 = time.time()
    fold_rows = [np.flatnonzero(folds == f) for f in range(K)]
    stats = [_sums(X, rows[fr], Y0[fr]) for fr in fold_rows]
    tot = [sum(st[i] for st in stats) for i in range(6)]
    fmin = np.array([X[rows[fr]].min(axis=0) for fr in fold_rows], dtype=np.float64)
    fmax = np.array([X[rows[fr]].max(axis=0) for fr in fold_rows], dtype=np.float64)
    for f in range(K):
        nf, sf, Gf, XYf, syf, _ = stats[f]
        bn, bs, bG = tot[0] - nf, tot[1] - sf, tot[2] - Gf
        bXY, bsy = tot[3] - XYf, tot[4] - syf
        sd = fold_sd(bn, bs, bG, np.delete(fmin, f, axis=0).min(axis=0),
                     np.delete(fmax, f, axis=0).max(axis=0))
        a = (1.0 / sd[:w]) * chunk_scale(w, gamma)
        for T, miss in patterns:
            m_tr = miss[folds[miss] != f]
            n_mt, s_mt, G_mt, _, _, _ = _sums(X, rows[m_tr])
            nR, sR, GR = bn - n_mt, bs - s_mt, bG - G_mt
            if nR < 2:
                continue
            va = np.setdiff1d(fold_rows[f], miss, assume_unique=True)  # observed val positions
            if len(va) == 0:
                continue
            xbar = sR / nR
            C = GR - nR * np.outer(xbar, xbar)
            sy_tr = bsy[T]
            ybar = sy_tr / nR
            b = bXY[:, T] - np.outer(xbar, sy_tr)
            A = a[:, None] * C[:w, :w] * a[None, :]
            lam, Q = np.linalg.eigh(A)
            lam = np.clip(lam, 0.0, None)
            u = Q.T @ (a[:, None] * b[:w])
            Xc = X[rows[va], :w].astype(np.float64) - xbar[:w]
            ai = alpha_index[f, T]
            for k in np.unique(ai[ai >= 0]):
                cols = np.flatnonzero(ai == k)
                coef = a[:, None] * (Q @ (u[:, cols] / (lam + alphas[k])[:, None]))
                P[va[:, None], T[cols][None, :]] = ybar[cols] + Xc @ coef
        log(f"out-of-fold predictions, fold {f + 1}/{K}: {time.time() - t0:.0f}s elapsed")
    return P


def fit_predict(X: np.ndarray, Y: np.ndarray, fit_rows: np.ndarray, pred_rows: np.ndarray,
                config, alpha_index: np.ndarray, alphas=ALPHAS, plain: bool = False) -> np.ndarray:
    """One ridge fit per target on fit_rows only, and its predictions for pred_rows: the
    same model cross_validate and oof_predictions fit (features standardized with all
    the fit rows, chunk-scaled unless plain; intercept unpenalized; each target fit on
    the fit rows where it is observed). For a final refit on the whole training pool,
    scored once on rows it never saw (D9, #49): Y[pred_rows] is never read.
    config: (width, gamma); plain=True for inputs that aren't MIND (gamma must be 1).
    alpha_index: (V,), the alpha for each target (e.g. select()'s all-fold choice); -1
    leaves that target NaN. Returns P (len(pred_rows), V); NaN where alpha_index is -1 or
    the target has fewer than 2 observed fit rows."""
    fit_rows, pred_rows = np.asarray(fit_rows), np.asarray(pred_rows)
    w, gamma = config
    if plain:
        if not (1 <= w <= X.shape[1]) or gamma != 1:
            raise ValueError(f"plain configs need 1 <= width <= {X.shape[1]} and gamma 1; got {config}")
    else:
        chunk_edges(w)
        if w > X.shape[1]:
            raise ValueError(f"config width {w} exceeds the input width {X.shape[1]}")
    alpha_index = np.asarray(alpha_index)
    if alpha_index.shape != (Y.shape[1],):
        raise ValueError(f"alpha_index must be (V,) = ({Y.shape[1]},), got {alpha_index.shape}")
    if np.intersect1d(fit_rows, pred_rows).size:
        raise ValueError("fit and prediction rows overlap")
    alphas = np.asarray(alphas, dtype=float)
    Yf = Y[fit_rows]
    Y0 = np.where(np.isnan(Yf), 0.0, Yf)
    n, s, G, XY, sy, _ = _sums(X, fit_rows, Y0)
    lo, hi = _minmax(X, fit_rows)
    sd = fold_sd(n, s, G, lo, hi)
    a = 1.0 / sd[:w] if plain else (1.0 / sd[:w]) * chunk_scale(w, gamma)
    P = np.full((len(pred_rows), Y.shape[1]), np.nan)
    Xp = X[pred_rows, :w].astype(np.float64)
    for T, miss in missingness_patterns(Yf):
        n_m, s_m, G_m, _, _, _ = _sums(X, fit_rows[miss])
        nR, sR, GR = n - n_m, s - s_m, G - G_m
        if nR < 2:
            continue
        xbar = sR / nR
        C = GR - nR * np.outer(xbar, xbar)
        ybar = sy[T] / nR
        b = XY[:, T] - np.outer(xbar, sy[T])
        A = a[:, None] * C[:w, :w] * a[None, :]
        lam, Q = np.linalg.eigh(A)
        lam = np.clip(lam, 0.0, None)
        u = Q.T @ (a[:, None] * b[:w])
        Xc = Xp - xbar[:w]
        ai = alpha_index[T]
        for k in np.unique(ai[ai >= 0]):
            cols = np.flatnonzero(ai == k)
            coef = a[:, None] * (Q @ (u[:, cols] / (lam + alphas[k])[:, None]))
            P[:, T[cols]] = ybar[cols] + Xc @ coef
    return P


# ---------------------------------------------------------------------------------------
# selection and summaries
# ---------------------------------------------------------------------------------------
def _nanargmax(a, axis):
    """argmax ignoring NaN; -1 where every value is NaN."""
    filled = np.where(np.isnan(a), -np.inf, a)
    idx = filled.argmax(axis=axis)
    return np.where(np.isfinite(filled.max(axis=axis)), idx, -1)


def pooled_r2(sse_sum, sst_sum):
    """1 - sum(SSE) / sum(SST); NaN where the pooled variance is zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sst_sum > 0, 1.0 - sse_sum / np.where(sst_sum > 0, sst_sum, 1.0), np.nan)


def select(SSE: np.ndarray, SST: np.ndarray):
    """Per-target alpha selection for each configuration, on pooled R^2, two ways.
    'all folds': the alpha maximizing pooled R^2 over all folds, scored by that same
      pooled R^2 (optimistic: the folds that choose alpha also score it).
    'held-out fold': for each fold, the alpha maximizing pooled R^2 over the *other*
      folds; then the pooled R^2 of each fold's errors at its own selected alpha (closer
      to an honest estimate; report this one).
    SSE: (K, nC, nA, V); SST: (K, V). Returns arrays shaped (nC, V) for the scores, plus
    the held-out selection's per-fold SSE and SST (K, nC, V) for jackknife_se()."""
    K, nC, nA, V = SSE.shape
    scored = np.isfinite(SSE) & np.isfinite(SST)[:, None, None, :]
    sse0 = np.where(scored, SSE, 0.0)
    sst0 = np.where(scored, np.broadcast_to(SST[:, None, None, :], SSE.shape), 0.0)
    tot_sse, tot_sst = sse0.sum(axis=0), sst0.sum(axis=0)          # (nC, nA, V)
    pooled_all = pooled_r2(tot_sse, tot_sst)
    best_all = _nanargmax(pooled_all, axis=1)                      # (nC, V)
    score_all = np.take_along_axis(pooled_all, np.clip(best_all, 0, None)[:, None, :], axis=1)[:, 0, :]
    score_all = np.where(best_all >= 0, score_all, np.nan)

    alpha_f = np.empty((K, nC, V), dtype=int)
    sse_sel = np.full((K, nC, V), np.nan)
    for f in range(K):
        others = pooled_r2(tot_sse - sse0[f], tot_sst - sst0[f])    # (nC, nA, V)
        alpha_f[f] = _nanargmax(others, axis=1)
        picked = np.take_along_axis(SSE[f], np.clip(alpha_f[f], 0, None)[:, None, :], axis=1)[:, 0, :]
        sse_sel[f] = np.where(alpha_f[f] >= 0, picked, np.nan)
    sst_sel = np.where(np.isfinite(sse_sel), np.broadcast_to(SST[:, None, :], sse_sel.shape), np.nan)
    heldout = pooled_r2(np.nansum(sse_sel, axis=0), np.nansum(sst_sel, axis=0))
    heldout = np.where(np.isfinite(sse_sel).any(axis=0), heldout, np.nan)
    return {"best_alpha_index": best_all, "r2_all_folds": score_all,
            "r2_heldout_fold": heldout, "heldout_alpha_index": alpha_f,
            "heldout_sse": sse_sel, "heldout_sst": sst_sel}


def jackknife_se(sse_sel: np.ndarray, sst_sel: np.ndarray, weights: np.ndarray) -> float:
    """Jackknife standard error over folds of the weighted mean pooled R^2, for one
    configuration (sse_sel, sst_sel: (K, V) from select()). Each fold is left out in turn
    and the pooled mean recomputed. Approximate: the other folds keep the alphas chosen
    with all folds present, rather than reselecting; with only 5 folds it is a rough guide
    either way."""
    K = sse_sel.shape[0]
    if K < 2:
        return float("nan")
    theta = []
    for g in range(K):
        keep = np.arange(K) != g
        r2 = pooled_r2(np.nansum(sse_sel[keep], axis=0), np.nansum(sst_sel[keep], axis=0))
        r2 = np.where(np.isfinite(sse_sel[keep]).any(axis=0), r2, np.nan)
        theta.append(weighted_mean(r2, weights))
    theta = np.array(theta)
    if not np.isfinite(theta).all():
        return float("nan")
    return float(np.sqrt((K - 1) / K * np.sum((theta - theta.mean()) ** 2)))


def mean_of_folds(R2: np.ndarray, alpha_f: np.ndarray) -> np.ndarray:
    """Diagnostic only: the old way, the mean over folds of per-fold R^2 at each fold's
    held-out-selected alpha. Shape (nC, V)."""
    import warnings
    K = R2.shape[0]
    per = np.stack([np.where(alpha_f[f] >= 0, np.take_along_axis(
        R2[f], np.clip(alpha_f[f], 0, None)[:, None, :], axis=1)[:, 0, :], np.nan) for f in range(K)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(per, axis=0)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean over targets with a finite value, renormalizing the weights."""
    ok = np.isfinite(values)
    if not ok.any():
        return float("nan")
    return float(np.sum(values[ok] * weights[ok]) / np.sum(weights[ok]))
