"""
Trains a model on the processed ACS data and writes checkpoints/artifacts locally.
Assumes the data is already present -- run download_data.sh first (or
run_poc.sh, which runs download, train, and upload in sequence).

Outputs go to data/poc/runs/<run id>/, mirroring the real data/runs/ layout:
  checkpoints/   best and final model weights, checkpointed during training
  artifacts/     training history, run info, and (on failure) a traceback

POC only. The real model will use MIND embeddings (features) and the U1
headline variables (target) -- neither is ready yet (mind_embeddings/ has no
script; select_variables.py needs locked test states first, see issue #3).
Until then this script uses a placeholder: predict `pop_density` from a
handful of other ACS columns. The point isn't model quality, it's proving
the training mechanics end to end.

Usage:
    python src/poc/train.py
"""
from __future__ import annotations

import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/poc -> src -> repo root

LOCAL_DATA = REPO_ROOT / "data" / "processed" / "ACS" / "acs_tracts_filtered.parquet"
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
RUN_DIR = REPO_ROOT / "data" / "poc" / "runs" / RUN_ID
CHECKPOINT_DIR = RUN_DIR / "checkpoints"
ARTIFACT_DIR = RUN_DIR / "artifacts"

# Placeholder feature/target pair -- see module docstring. Swap these for the
# real MIND embeddings (features) and a U1 headline variable (target) once
# those pipelines are ready; nothing else below should need to change shape.
FEATURES = ["population", "aland_m2", "lat", "lon"]
TARGET = "pop_density"


def load_data() -> pd.DataFrame:
    if not LOCAL_DATA.exists():
        sys.exit(f"{LOCAL_DATA} not found. Run download_data.sh first "
                 "(or run_poc.sh, which does download, train, and upload in sequence).")
    df = pd.read_parquet(LOCAL_DATA, columns=["GEOID", *FEATURES, TARGET])
    return df.dropna(subset=[*FEATURES, TARGET])


def build_model(n_features: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__}; GPUs: {gpus}")

    df = load_data()
    print(f"Loaded {len(df)} tracts after dropping missing values")

    X = df[FEATURES].to_numpy(dtype="float32")
    y = np.log1p(df[TARGET].to_numpy(dtype="float32"))  # pop_density is right-skewed
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X = (X - mean) / std

    n_val = max(1, int(0.1 * len(X)))
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Checkpointed during training, not just at the end -- so a crash or a
    # bad late epoch doesn't lose the best weights seen so far.
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(CHECKPOINT_DIR / "best.weights.h5"),
        save_weights_only=True, save_best_only=True, monitor="val_loss", verbose=1)

    model = build_model(n_features=X.shape[1])
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=20, batch_size=256, verbose=2,
                        callbacks=[checkpoint_cb])

    model.save(CHECKPOINT_DIR / "model.keras")  # final epoch, full model (architecture + weights)
    pd.DataFrame(history.history).to_csv(ARTIFACT_DIR / "history.csv", index=False)
    (ARTIFACT_DIR / "run_info.txt").write_text(
        f"run_id: {RUN_ID}\n"
        f"features (placeholder): {FEATURES}\n"
        f"target (placeholder): {TARGET}\n"
        f"rows: {len(df)}\n"
        f"final_val_mae: {history.history['val_mae'][-1]:.4f}\n"
        f"best_val_loss: {min(history.history['val_loss']):.4f}\n"
    )
    print(f"Wrote checkpoints to {CHECKPOINT_DIR}, artifacts to {ARTIFACT_DIR}")


if __name__ == "__main__":
    try:
        train()
    except Exception:
        # Leave something behind to debug even on failure -- same spirit as
        # the shutdown-on-failure chain in docs/AWS-Setup.md.
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        (ARTIFACT_DIR / "error.txt").write_text(traceback.format_exc())
        print(f"FAILED; traceback written to {ARTIFACT_DIR / 'error.txt'}", file=sys.stderr)
        raise
