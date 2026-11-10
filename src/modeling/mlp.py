"""
mlp.py -- the Matryoshka MLP (D1, D2, D7): MIND embedding in, a nested socioeconomic
embedding out. TensorFlow/Keras, the framework in requirements.txt.

    model: MIND input (first `width` dims, standardized with the fold's training tracts,
           chunk j scaled by gamma^(-j/2); D7, no normalization layer after it)
           -> Dense(h, GELU) + dropout, for each h in `hidden`
           -> Dense(D) = z, the embedding (D = 128, D2; linear)
           -> for each m in the ladder {1, 2, 4, ..., 128} (D1): a linear head W_m z[:m]
              predicting every target
    loss:  sum over m of the masked, weighted mean squared error (D1: uniform w_m = 1):
           sum_{i,v} M_iv u_v (yhat_iv - y_iv)^2 / sum_{i,v} M_iv u_v, with M the
           observed-target mask (missing targets don't count, never imputed) and u the U2
           target weights; targets standardized with the fold's training tracts
    optimizer: AdamW, one uniform decoupled weight decay on all kernels (biases excluded;
           D7)

v0 choices the notes leave open (all command-line options in run_mlp.py): hidden layers
1024-1024, dropout 0.1, learning rate 1e-3, weight decay 1e-4, batch 512. D11 tunes the
learning rate first; the final report should also try a few depths and widths.

Early stopping: on an inner set of *training PUMAs* (about --inner-frac of the training
tracts, whole PUMAs, seeded), not random tracts. Random-tract scores favor
configurations that generalize worse across geographic gaps (seen in the ridge
baseline), so stopping is judged on the same kind of gap as the evaluation (held-out
PUMAs, issue #34). The weights from the best inner-loss epoch are restored.

Nothing here reads validation or test tracts: train_fold() gets only the rows it may
train on, and the caller (run_mlp.py) passes only training-pool rows of the other folds.
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TensorFlow's startup chatter

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import keras  # noqa: E402

LADDER = (1, 2, 4, 8, 16, 32, 64, 128)


def input_transform(X: np.ndarray, rows: np.ndarray, width: int, gamma: float, scale_fn):
    """Mean, SD and chunk scale for the first `width` inputs, from `rows` only (the fold's
    training tracts). A constant input keeps SD 1. Returns float32 vectors (mu, mult)
    with x_in = (x - mu) * mult."""
    x = X[rows, :width].astype(np.float64)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    const = x.max(axis=0) == x.min(axis=0)
    sd[const | (sd == 0)] = 1.0
    mult = scale_fn(width, gamma) / sd
    return mu.astype(np.float32), mult.astype(np.float32)


def target_transform(Y: np.ndarray, rows: np.ndarray):
    """Per-target mean and SD over the observed values in `rows` (the fold's training
    tracts); a target constant there keeps SD 1."""
    y = Y[rows]
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(y, axis=0)
        sd = np.nanstd(y, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mu.astype(np.float32), sd.astype(np.float32)


class MatryoshkaMLP(keras.Model):
    def __init__(self, n_targets: int, hidden=(1024, 1024), dim: int = 128, ladder=LADDER,
                 dropout: float = 0.1, **kw):
        super().__init__(**kw)
        if max(ladder) > dim:
            raise ValueError(f"ladder {ladder} goes beyond the embedding width {dim}")
        self.ladder = tuple(int(m) for m in ladder)
        self.body = [keras.layers.Dense(h, activation="gelu", name=f"hidden{i}")
                     for i, h in enumerate(hidden)]
        self.drop = keras.layers.Dropout(dropout)
        self.embed = keras.layers.Dense(dim, name="embedding")  # z: linear
        self.heads = [keras.layers.Dense(n_targets, name=f"head{m}") for m in self.ladder]

    def call(self, x, training=False):
        h = x
        for layer in self.body:
            h = self.drop(layer(h), training=training)
        z = self.embed(h)
        return z, [head(z[:, :m]) for head, m in zip(self.heads, self.ladder)]


def matryoshka_loss(preds, y, mask, u):
    """Sum over the ladder of masked, weighted MSE. y, mask: (batch, V) float32 (y is 0
    where mask is 0); u: (V,) target weights."""
    wm = mask * u[None, :]
    denom = tf.maximum(tf.reduce_sum(wm), 1e-12)
    return tf.add_n([tf.reduce_sum(wm * tf.square(p - y)) / denom for p in preds])


def inner_split(pumas: np.ndarray, frac: float, seed: int):
    """Boolean mask over the given rows: whole PUMAs, in a seeded order, until at least
    `frac` of the rows are covered (at least one PUMA, never all of them)."""
    uniq = np.unique(pumas)
    if len(uniq) < 2:
        raise ValueError("need at least two training PUMAs for the inner early-stopping set")
    order = np.random.default_rng(seed).permutation(uniq)
    counts = {s: int((pumas == s).sum()) for s in uniq}
    chosen, n = [], 0
    for s in order[:-1]:
        chosen.append(s)
        n += counts[s]
        if n >= frac * len(pumas):
            break
    return np.isin(pumas, chosen)


def _batches(n, size, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for a in range(0, n, size):
        yield idx[a:a + size]


def train_fold(X, Y, u, train_rows, pumas, *, width=3072, gamma=1.0, scale_fn,
               hidden=(1024, 1024), dim=128, ladder=LADDER, dropout=0.1, lr=1e-3,
               weight_decay=1e-4, batch_size=512, max_epochs=100, patience=10,
               inner_frac=0.08, seed=0, log=print, max_steps=None):
    """Train one model on `train_rows` (training-pool rows of the other folds only).
    pumas: PUMA id for each of train_rows, for the inner early-stopping split.
    Returns (model, transforms, history). max_steps: stop after that many optimizer steps
    (for timing runs)."""
    keras.utils.set_random_seed(seed)
    inner = inner_split(pumas, inner_frac, seed)
    fit_rows, stop_rows = train_rows[~inner], train_rows[inner]
    mu_x, mult = input_transform(X, fit_rows, width, gamma, scale_fn)
    mu_y, sd_y = target_transform(Y, fit_rows)
    V = Y.shape[1]

    def prep(rows):
        x = (X[rows, :width].astype(np.float32) - mu_x) * mult
        y = (Y[rows].astype(np.float32) - mu_y) / sd_y
        m = np.isfinite(y).astype(np.float32)
        return x, np.where(m > 0, y, 0.0).astype(np.float32), m

    model = MatryoshkaMLP(V, hidden, dim, ladder, dropout)
    model(np.zeros((1, width), np.float32))  # build
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
    opt.exclude_from_weight_decay(var_names=["bias"])
    u_t = tf.constant(np.asarray(u, np.float32))

    @tf.function(reduce_retracing=True)
    def step(x, y, m):
        with tf.GradientTape() as tape:
            _, preds = model(x, training=True)
            loss = matryoshka_loss(preds, y, m, u_t)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function(reduce_retracing=True)
    def eval_loss(x, y, m):
        _, preds = model(x, training=False)
        wm = m * u_t[None, :]
        return [tf.reduce_sum(wm * tf.square(p - y)) for p in preds], tf.reduce_sum(wm)

    def inner_loss():
        sse, den = np.zeros(len(model.ladder)), 0.0
        for b in _batches(len(stop_rows), 4096):
            x, y, m = prep(stop_rows[b])
            s, w = eval_loss(x, y, m)
            sse += np.array([v.numpy() for v in s]); den += float(w.numpy())
        return float(sse.sum() / max(den, 1e-12))

    rng = np.random.default_rng(seed + 1)
    best, best_w, since, history, steps = np.inf, None, 0, [], 0
    for epoch in range(1, max_epochs + 1):
        t0, tot, nb = time.time(), 0.0, 0
        for b in _batches(len(fit_rows), batch_size, rng):
            x, y, m = prep(fit_rows[b])
            tot += float(step(x, y, m).numpy()); nb += 1; steps += 1
            if max_steps and steps >= max_steps:
                break
        il = inner_loss()
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "inner_loss": il,
                        "seconds": round(time.time() - t0, 2)})
        log(f"    epoch {epoch:>3}: train {tot / max(nb, 1):.4f}, inner {il:.4f} "
            f"({time.time() - t0:.1f}s)")
        if il < best - 1e-6:
            best, best_w, since = il, model.get_weights(), 0
        else:
            since += 1
        if since >= patience or (max_steps and steps >= max_steps):
            break
    if best_w is not None:
        model.set_weights(best_w)
    transforms = {"mu_x": mu_x, "mult": mult, "mu_y": mu_y, "sd_y": sd_y,
                  "width": width, "gamma": gamma, "best_inner_loss": best,
                  "best_epoch": int(np.argmin([h["inner_loss"] for h in history]) + 1),
                  "n_fit": int(len(fit_rows)), "n_inner": int(len(stop_rows)),
                  "inner_pumas": sorted(set(np.asarray(pumas)[inner].tolist()))}
    return model, transforms, history


def embed(model, X, rows, transforms, batch=4096):
    """The embedding z (float32, len(rows) x D) for the given rows."""
    out = []
    for a in range(0, len(rows), batch):
        r = rows[a:a + batch]
        x = (X[r, :transforms["width"]].astype(np.float32) - transforms["mu_x"]) * transforms["mult"]
        z, _ = model(x, training=False)
        out.append(z.numpy())
    return np.concatenate(out) if out else np.zeros((0, model.embed.units), np.float32)
