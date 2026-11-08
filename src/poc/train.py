"""
Trains a linear regression model on sklearn's standard diabetes dataset
(staged in S3 by generate_upload_dataset.py, pulled down by download_poc_data.sh) and
writes checkpoints/artifacts locally. Small and fast on purpose -- this POC
is about proving the S3 + training + checkpoint + upload mechanics work on
EC2, not about model quality, so it stays cheap to iterate on.

Assumes the data is already present -- run download_poc_data.sh first (or
run_poc.sh, which runs download, train, and upload in sequence).

Outputs go to data/poc/runs/<run id>/, mirroring the real data/runs/ layout:
  checkpoints/   model weights, checkpointed during training
  artifacts/     training history, run info, and (on failure) a traceback

POC only. The real model will use MIND embeddings (features) and the U1
headline variables (target) -- neither is ready yet (mind_embeddings/ has no
script; select_variables.py needs locked test states first, see issue #3).

Usage:
    python src/poc/train.py
"""
from __future__ import annotations

import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/poc -> src -> repo root

LOCAL_DATA = REPO_ROOT / "data" / "poc" / "diabetes.csv"
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
RUN_DIR = REPO_ROOT / "data" / "poc" / "runs" / RUN_ID
CHECKPOINT_DIR = RUN_DIR / "checkpoints"
ARTIFACT_DIR = RUN_DIR / "artifacts"

TARGET = "target"


def load_data() -> pd.DataFrame:
    if not LOCAL_DATA.exists():
        sys.exit(f"{LOCAL_DATA} not found. Run download_poc_data.sh first "
                 "(or run_poc.sh, which does download, train, and upload in sequence).")
    return pd.read_csv(LOCAL_DATA)


def build_model(n_features: int) -> tf.keras.Model:
    # Linear regression: one Dense unit, no activation, no hidden layers.
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__}; GPUs: {gpus}")

    df = load_data()
    features = [c for c in df.columns if c != TARGET]
    X = df[features].to_numpy(dtype="float32")
    y = df[TARGET].to_numpy(dtype="float32")
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X = (X - mean) / std
    print(f"Loaded {len(df)} rows, {len(features)} features from {LOCAL_DATA}")

    n_val = max(1, int(0.1 * len(X)))
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(CHECKPOINT_DIR / "best.weights.h5"),
        save_weights_only=True, save_best_only=True, monitor="val_loss", verbose=1)

    model = build_model(n_features=X.shape[1])
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=1, batch_size=32, verbose=2,
                        callbacks=[checkpoint_cb])

    model.save(CHECKPOINT_DIR / "model.keras")  # full model (architecture + weights)
    pd.DataFrame(history.history).to_csv(ARTIFACT_DIR / "history.csv", index=False)
    (ARTIFACT_DIR / "run_info.txt").write_text(
        f"run_id: {RUN_ID}\n"
        f"data: sklearn diabetes dataset ({len(df)} rows, {len(features)} features)\n"
        f"final_val_mae: {history.history['val_mae'][-1]:.4f}\n"
        f"final_val_loss: {history.history['val_loss'][-1]:.4f}\n"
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
