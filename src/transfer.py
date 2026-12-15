"""Two-stage fine-tuning for the ImageNet models (ResNet-50, DenseNet-121).

Stage 1: the whole base is frozen and only the new head is trained (lr 1e-3).
Stage 2: the top fraction of the base's layers is unfrozen, BatchNorm layers
         stay frozen and in inference mode, and everything trainable is
         fine-tuned with a small learning rate (lr 1e-5).

The checkpoint is the best validation-accuracy epoch of STAGE 2 only, so the
saved model is always a fine-tuned one. (Selecting over both stages let a
head-only stage-1 epoch win by chance on the small validation set.)

Inputs are [0, 1] images; each model converts them to its ImageNet input scale
internally (models.imagenet_preprocessing).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import tensorflow as tf

from . import config
from .models import build_two_stage_model, compile_binary, unfreeze_top_fraction

PLOT_COLUMNS = ["accuracy", "val_accuracy", "loss", "val_loss"]


def _callbacks(checkpoint_path=None, early_stopping=False):
    """Same callbacks as utils.make_callbacks. Stage 1 passes no checkpoint path:
    only stage-2 (fine-tuned) models can become the saved model."""
    cbs = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", patience=2, verbose=1,
                                             factor=0.3, min_lr=1e-6),
    ]
    if checkpoint_path is not None:
        cbs.append(tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor="val_accuracy",
            save_best_only=True, mode="max", verbose=1))
    if early_stopping:
        cbs.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                    restore_best_weights=False, verbose=1))
    return cbs


def _trainable_params(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def train_two_stage(backbone, train_gen, val_gen, class_weights, checkpoint_path, *,
                    stage1_epochs=config.STAGE1_EPOCHS, stage2_epochs=config.EPOCHS,
                    head_lr=config.HEAD_LR, finetune_lr=config.FINETUNE_LR,
                    unfreeze_fraction=config.UNFREEZE_FRACTION,
                    dropout=config.TRANSFER_DROPOUT, early_stopping=False,
                    weights="imagenet"):
    """Train with two stages; returns (history_stage1, history_stage2, info dict).
    The checkpoint is written during stage 2 only."""
    model, base = build_two_stage_model(backbone, dropout=dropout, weights=weights)

    # ---- Stage 1: frozen base, train the head ----
    compile_binary(model, head_lr)
    print(f"\n=== Stage 1: base frozen, head only, lr {head_lr}, {stage1_epochs} epochs "
          f"({_trainable_params(model):,} trainable parameters) ===")
    h1 = model.fit(train_gen, epochs=stage1_epochs, validation_data=val_gen,
                   callbacks=_callbacks(), class_weight=class_weights)

    # ---- Stage 2: unfreeze the top fraction (BatchNorm stays frozen), small lr ----
    n_top, n_layers = unfreeze_top_fraction(base, unfreeze_fraction)
    compile_binary(model, finetune_lr)  # required after changing trainable flags
    print(f"\n=== Stage 2: top {n_top} of {n_layers} base layers unfrozen "
          f"({unfreeze_fraction:.0%}, BatchNorm frozen), lr {finetune_lr}, "
          f"{stage2_epochs} epochs ({_trainable_params(model):,} trainable parameters) ===")
    h2 = model.fit(train_gen, epochs=stage2_epochs, validation_data=val_gen,
                   callbacks=_callbacks(checkpoint_path, early_stopping=early_stopping),
                   class_weight=class_weights)

    info = {"layers_unfrozen": n_top, "base_layers": n_layers,
            "trainable_params_stage2": _trainable_params(model)}
    return h1, h2, info


def save_two_stage_history(h1, h2, out_dir, title):
    """history.csv (with a 'stage' column) and history.png with both stages and
    a dashed line where stage 2 starts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d1 = pd.DataFrame({k: h1.history[k] for k in PLOT_COLUMNS}).assign(stage=1)
    d2 = pd.DataFrame({k: h2.history[k] for k in PLOT_COLUMNS}).assign(stage=2)
    df = pd.concat([d1, d2], ignore_index=True)
    df.index = np.arange(1, len(df) + 1)
    df.index.name = "epoch"
    df.to_csv(out_dir / "history.csv")

    boundary = len(d1) + 0.5
    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    for a, metric, name in ((ax[0], "accuracy", "Accuracy"), (ax[1], "loss", "Loss")):
        a.plot(df.index, df[metric], "go-", label=f"Training {name}")
        a.plot(df.index, df[f"val_{metric}"], "ro-", label=f"Validation {name}")
        a.axvline(boundary, color="gray", linestyle="--", label="Stage 2 starts (fine-tuning)")
        a.set_title(f"{title}: Training & Validation {name}")
        a.set_xlabel("Epochs"); a.set_ylabel(name); a.legend()
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(out_dir / "history.png", dpi=100)
    plt.close(fig)
