"""Step 4: DenseNet-121 (ImageNet weights) with CLAHE preprocessing - proposed model.

    python scripts/04_train_densenet121.py

Same data pipeline as ResNet-50 (224x224 -> CLAHE -> 3 channels, streamed from
data/processed/). Two-stage fine-tuning, identical to ResNet-50 (see README):
  stage 1: base frozen (BatchNorm in inference mode), head only, lr 1e-4, 5 epochs
  stage 2: top 20% of the base's layers unfrozen (BatchNorm stays frozen), lr 1e-5,
           12 epochs, early stopping on val_loss (as in the notebook)
Dropout 0.6. All of these can be changed with the options below.

Saves:
    models/densenet121_best.keras          best val_accuracy checkpoint of stage 2
    results/densenet121/history.csv|png    training curves of both stages (dashed line = stage 2 start)
    results/densenet121/test/              Kaggle test-set metrics, report, confusion matrix

Labels: NORMAL = 0, PNEUMONIA = 1 (Keras alphabetical folder order), sigmoid = P(PNEUMONIA).
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.utils import set_seed, print_versions
from src.cli import add_two_stage_args

MODEL_NAME = "densenet121"
TITLE = "DenseNet-121 with CLAHE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # DenseNet's head overfit from the first epoch at lr 1e-3 (validation loss
    # rose while training loss fell), so its head learns 10x slower by default.
    add_two_stage_args(parser, head_lr=config.DENSENET_HEAD_LR)
    args = parser.parse_args()

    set_seed()
    print_versions()

    import tensorflow as tf

    from src.data import prepare_transfer_data, transfer_generators
    from src.transfer import save_two_stage_history, train_two_stage
    from src.utils import balanced_class_weights, evaluate_and_save

    config.ensure_output_dirs()
    results_dir = config.RESULTS_DIR / MODEL_NAME
    checkpoint_path = config.MODELS_DIR / f"{MODEL_NAME}_best.keras"

    # ---- Data ----
    proc_dirs = prepare_transfer_data()
    train_gen, val_gen, test_gen = transfer_generators(proc_dirs)

    # ---- Two-stage training (early stopping in stage 2, as in the notebook) ----
    h1, h2, info = train_two_stage(
        "densenet121", train_gen, val_gen, balanced_class_weights(train_gen.classes),
        checkpoint_path, stage1_epochs=args.stage1_epochs, stage2_epochs=args.epochs,
        head_lr=args.head_lr, finetune_lr=args.finetune_lr,
        unfreeze_fraction=args.unfreeze_fraction, dropout=args.dropout, early_stopping=True)
    save_two_stage_history(h1, h2, results_dir,
                           f"DenseNet-121 two-stage (top {args.unfreeze_fraction:.0%} unfrozen)")

    # ---- Evaluate the best checkpoint on the Kaggle test set ----
    model = tf.keras.models.load_model(checkpoint_path)
    test_gen.reset()
    y_prob = model.predict(test_gen).ravel()  # P(PNEUMONIA)
    evaluate_and_save(test_gen.classes, y_prob, results_dir / "test", f"{TITLE} - Kaggle test set")
    print(f"\nBest model saved at {checkpoint_path}")


if __name__ == "__main__":
    main()
