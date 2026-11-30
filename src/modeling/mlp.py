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
           observed-target mask (missing targets don't count, never imputed) and u the
           loss weights of the training-target variant (D12: all ones in the main design;
           run_mlp.py --train-targets, target_variants.py); targets standardized with the
           fold's training tracts
    optimizer: AdamW, one uniform decoupled weight decay on all kernels (biases excluded;
           D7)

Defaults (all command-line options in run_mlp.py), chosen by D11's sweeps with rules fixed
in advance: hidden layers 512-512 (capacity sweep), learning rate 1e-3, dropout 0.3, weight
decay 1e-2, MIND width 128 at gamma 1 (tuning sweep); batch 512.

Early stopping: on the fold's early-stopping set from the split file (build_splits.py,
D14): whole PUMAs of the other folds, about 8% of their tracts, with their own buffer, so
stopping is judged on the same kind of gap as validation and the held-out test. The
tracts in that buffer (stop_gap) are not fit on; the tracts in the fold buffer (gap) never
reach this module. The weights from the best early-stopping-loss epoch are restored.

Full-information model (D3's upper reference; run_mlp.py --full-info): the same input
transform, hidden layers, loss, optimizer and early stopping, but no embedding bottleneck
and no ladder -- one linear head on the last hidden layer predicts every target. Its
validation R^2 is the most an MLP of this shape gets out of MIND, so comparing it with
ridge on full MIND and with the Matryoshka probes (ceiling_check.py) says whether a better
MLP can help: if it barely beats ridge, the limit is the embedding, not the network.

Nothing here reads validation or test tracts: train_fold() gets only the rows it may fit
on and the early-stopping rows, both from the split file's roles for the fold.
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
    def __init__(self, n_targets: int, hidden=(512, 512), dim: int = 128, ladder=LADDER,
                 dropout: float = 0.3, **kw):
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


class FullInfoMLP(keras.Model):
    """MIND -> hidden layers -> all targets, no bottleneck (D3). call() returns
    (last hidden layer, [predictions]) so train_fold treats it as a one-head ladder."""

    def __init__(self, n_targets: int, hidden=(512, 512), dropout: float = 0.3, **kw):
        super().__init__(**kw)
        if not hidden:
            raise ValueError("the full-information MLP needs at least one hidden layer")
        self.ladder = ()
        self.body = [keras.layers.Dense(h, activation="gelu", name=f"hidden{i}")
                     for i, h in enumerate(hidden)]
        self.drop = keras.layers.Dropout(dropout)
        self.head = keras.layers.Dense(n_targets, name="head")

    def call(self, x, training=False):
        h = x
        for layer in self.body:
            h = self.drop(layer(h), training=training)
        return h, [self.head(h)]


def matryoshka_loss(preds, y, mask, u):
    """Sum over the ladder of masked, weighted MSE. y, mask: (batch, V) float32 (y is 0
    where mask is 0); u: (V,) target weights."""
    wm = mask * u[None, :]
    denom = tf.maximum(tf.reduce_sum(wm), 1e-12)
    return tf.add_n([tf.reduce_sum(wm * tf.square(p - y)) / denom for p in preds])


def _batches(n, size, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for a in range(0, n, size):
        yield idx[a:a + size]


def train_fold(X, Y, u, fit_rows, stop_rows, *, width=128, gamma=1.0, scale_fn,
               hidden=(512, 512), dim=128, ladder=LADDER, dropout=0.3, lr=1e-3,
               weight_decay=1e-2, batch_size=512, max_epochs=100, patience=10,
               seed=0, log=print, max_steps=None, full_info=False, fixed_epochs=None):
    """Train one model on fit_rows, stopping early on stop_rows (the split file's fit and
    stop roles for the fold). seed: initialization and batch order only (the data
    partition is the split file's). Returns (model, transforms, history). max_steps: stop
    after that many optimizer steps (for timing runs). full_info: train FullInfoMLP
    instead (dim and ladder unused). fixed_epochs=E: train exactly E epochs with no
    early stopping and keep the last epoch's weights (the final refit on the whole
    training pool, D9/#49, whose E comes from the CV folds' best epochs); stop_rows must
    then be empty and max_epochs/patience are unused."""
    fit_rows, stop_rows = np.asarray(fit_rows), np.asarray(stop_rows)
    if fixed_epochs is not None:
        if int(fixed_epochs) != fixed_epochs or fixed_epochs < 1:
            raise ValueError(f"fixed_epochs must be a positive integer, got {fixed_epochs}")
        if len(fit_rows) == 0:
            raise ValueError("train_fold needs fitting rows")
        if len(stop_rows):
            raise ValueError("fixed_epochs trains without early stopping: pass no stop rows")
    else:
        if len(stop_rows) == 0 or len(fit_rows) == 0:
            raise ValueError("train_fold needs fitting rows and early-stopping rows")
        if np.intersect1d(fit_rows, stop_rows).size:
            raise ValueError("fitting and early-stopping rows overlap")
    keras.utils.set_random_seed(seed)
    mu_x, mult = input_transform(X, fit_rows, width, gamma, scale_fn)
    mu_y, sd_y = target_transform(Y, fit_rows)
    V = Y.shape[1]

    def prep(rows):
        x = (X[rows, :width].astype(np.float32) - mu_x) * mult
        y = (Y[rows].astype(np.float32) - mu_y) / sd_y
        m = np.isfinite(y).astype(np.float32)
        return x, np.where(m > 0, y, 0.0).astype(np.float32), m

    model = (FullInfoMLP(V, hidden, dropout) if full_info
             else MatryoshkaMLP(V, hidden, dim, ladder, dropout))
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
        sse, den = np.zeros(max(len(model.ladder), 1)), 0.0
        for b in _batches(len(stop_rows), 4096):
            x, y, m = prep(stop_rows[b])
            s, w = eval_loss(x, y, m)
            sse += np.array([v.numpy() for v in s]); den += float(w.numpy())
        return float(sse.sum() / max(den, 1e-12))

    rng = np.random.default_rng(seed + 1)
    best, best_w, since, history, steps = np.inf, None, 0, [], 0
    n_epochs = int(fixed_epochs) if fixed_epochs is not None else max_epochs
    for epoch in range(1, n_epochs + 1):
        t0, tot, nb = time.time(), 0.0, 0
        for b in _batches(len(fit_rows), batch_size, rng):
            x, y, m = prep(fit_rows[b])
            tot += float(step(x, y, m).numpy()); nb += 1; steps += 1
            if max_steps and steps >= max_steps:
                break
        il = inner_loss() if fixed_epochs is None else float("nan")
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "inner_loss": il,
                        "seconds": round(time.time() - t0, 2)})
        log(f"    epoch {epoch:>3}: train {tot / max(nb, 1):.4f}, inner {il:.4f} "
            f"({time.time() - t0:.1f}s)")
        if fixed_epochs is not None:
            if max_steps and steps >= max_steps:
                break
            continue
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
                  "full_info": bool(full_info),
                  "best_epoch": (len(history) if fixed_epochs is not None else
                                 int(np.argmin([h["inner_loss"] for h in history]) + 1)),
                  "n_fit": int(len(fit_rows)), "n_stop": int(len(stop_rows))}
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


def predict(model, X, rows, transforms, batch=4096):
    """A full-information model's predictions for the given rows, in the targets' own
    units (float64, len(rows) x V): the head's standardized output mapped back with the
    fold's training-tract mean and SD."""
    out = []
    for a in range(0, len(rows), batch):
        r = rows[a:a + batch]
        x = (X[r, :transforms["width"]].astype(np.float32) - transforms["mu_x"]) * transforms["mult"]
        _, preds = model(x, training=False)
        out.append(preds[-1].numpy().astype(np.float64))
    p = np.concatenate(out) if out else np.zeros((0, len(transforms["mu_y"])))
    return p * transforms["sd_y"].astype(np.float64) + transforms["mu_y"].astype(np.float64)


def score_predictions(P, Y):
    """SSE and SST (around the rows' own mean) per target over the observed values of Y,
    the way ridge_cp.cross_validate scores a validation fold. NaN where a target has fewer
    than 2 observed rows; SST 0 where it is constant there. Returns (sse, sst, n)."""
    obs = np.isfinite(Y)
    n = obs.sum(axis=0)
    Y0 = np.where(obs, Y, 0.0)
    sse = np.where(obs, (P - Y0) ** 2, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = Y0.sum(axis=0) / np.maximum(n, 1)
    sst = np.where(obs, (Y0 - mean) ** 2, 0.0).sum(axis=0)
    syy = np.where(obs, Y0 ** 2, 0.0).sum(axis=0)
    sst = np.where(sst > 1e-12 * np.maximum(syy, 1e-300), sst, 0.0)
    few = n < 2
    return np.where(few, np.nan, sse), np.where(few, np.nan, sst), n
