"""Seeding, callbacks, class weights, evaluation and plotting helpers."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

from . import config


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed=config.SEED):
    """Seed Python, NumPy and TensorFlow, and request deterministic TF ops.

    Note: bit-identical results are only expected on the same hardware and
    library versions. Different GPUs / CPU vs GPU can still give slightly
    different numbers.
    """
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as e:  # older TF or unsupported op
        print(f"[seed] Could not enable op determinism: {e}")
    print(f"[seed] Random seed set to {seed}")


def print_versions():
    import sys

    import keras
    print("=== Library versions ===")
    print(f"Python      {sys.version.split()[0]}")
    print(f"TensorFlow  {tf.__version__}")
    print(f"Keras       {keras.__version__}")
    print(f"NumPy       {np.__version__}")
    print(f"Pandas      {pd.__version__}")
    print(f"GPUs        {tf.config.list_physical_devices('GPU')}")


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def balanced_class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    cw = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"[train] Class weights (NORMAL=0, PNEUMONIA=1): {cw}")
    return cw


def make_callbacks(checkpoint_path, early_stopping=True):
    """Callbacks used in the notebooks.

    - ReduceLROnPlateau on val_accuracy (patience 2, factor 0.3, min 1e-6)
    - ModelCheckpoint keeping the best val_accuracy model
    - EarlyStopping on val_loss (patience 5, no weight rollback), optional
    """
    cbs = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", patience=2, verbose=1,
                                             factor=0.3, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(filepath=str(checkpoint_path), monitor="val_accuracy",
                                           save_best_only=True, mode="max", verbose=1),
    ]
    if early_stopping:
        cbs.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                    restore_best_weights=False, verbose=1))
    return cbs


def save_history(history, out_dir, title):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history.history)
    df.index = np.arange(1, len(df) + 1)
    df.index.name = "epoch"
    df.to_csv(out_dir / "history.csv")

    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    ax[0].plot(df.index, df["accuracy"], "go-", label="Training Accuracy")
    ax[0].plot(df.index, df["val_accuracy"], "ro-", label="Validation Accuracy")
    ax[0].set_title(f"{title}: Training & Validation Accuracy")
    ax[0].set_xlabel("Epochs"); ax[0].set_ylabel("Accuracy"); ax[0].legend()
    ax[1].plot(df.index, df["loss"], "go-", label="Training Loss")
    ax[1].plot(df.index, df["val_loss"], "ro-", label="Validation Loss")
    ax[1].set_title(f"{title}: Training & Validation Loss")
    ax[1].set_xlabel("Epochs"); ax[1].set_ylabel("Loss"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "history.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Evaluation (PNEUMONIA = 1 is the positive class everywhere)
# ---------------------------------------------------------------------------
def binary_metrics(y_true, y_prob, threshold=0.5):
    """y_prob must be P(PNEUMONIA). Returns metrics with PNEUMONIA as positive."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob > threshold).astype(int)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return y_pred, {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=config.POSITIVE_LABEL, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=config.POSITIVE_LABEL, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, pos_label=config.POSITIVE_LABEL, zero_division=0),
        "AUC": auc,
        "N": int(len(y_true)),
    }


def evaluate_and_save(y_true, y_prob, out_dir, title):
    """Write metrics.json, classification_report.txt and confusion_matrix.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred, metrics = binary_metrics(y_true, y_prob)

    target_names = [f"{n} (Class {i})" for i, n in enumerate(config.CLASS_NAMES)]
    report = classification_report(y_true, y_pred, labels=[0, 1],
                                   target_names=target_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(f"{title}\nPositive class: {config.POSITIVE_CLASS} = {config.POSITIVE_LABEL}\n\n")
        f.write(report)
        f.write(f"\nConfusion matrix (rows = actual, cols = predicted, order {config.CLASS_NAMES}):\n{cm}\n")

    cm_df = pd.DataFrame(cm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES)
    fig = plt.figure(figsize=(8, 8))
    sns.heatmap(cm_df, cmap="Blues", linecolor="black", linewidth=1, annot=True, fmt="d")
    plt.title(f"Confusion Matrix - {title}")
    plt.xlabel("Predicted Label"); plt.ylabel("Actual Label")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=100)
    plt.close(fig)

    print(f"\n=== {title} ===")
    print(report)
    print("Confusion matrix:\n", cm)
    print(f"AUC: {metrics['AUC']:.4f}")
    print(f"[eval] Saved to {out_dir}")
    return metrics
