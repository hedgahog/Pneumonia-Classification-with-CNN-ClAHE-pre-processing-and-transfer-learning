"""Step 4: DenseNet-121 (ImageNet weights) with CLAHE preprocessing - proposed model.

    python scripts/04_train_densenet121.py

Same data pipeline as ResNet-50 (224x224 -> CLAHE -> 3 channels, streamed from
data/processed/). Last 30 DenseNet-121 layers trainable. Learning rate (1e-5)
and dropout (0.6) match the stabilized ResNet-50 run.

Saves:
    models/densenet121_best.keras          best val_accuracy checkpoint
    results/densenet121/history.csv|png    training curves
    results/densenet121/test/              Kaggle test-set metrics, report, confusion matrix

Labels: NORMAL = 0, PNEUMONIA = 1 (Keras alphabetical folder order), sigmoid = P(PNEUMONIA).
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.utils import set_seed, print_versions

MODEL_NAME = "densenet121"
TITLE = "DenseNet-121 with CLAHE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    set_seed()
    print_versions()

    import tensorflow as tf

    from src.data import prepare_transfer_data, transfer_generators
    from src.models import build_transfer_model
    from src.utils import balanced_class_weights, evaluate_and_save, make_callbacks, save_history

    config.ensure_output_dirs()
    results_dir = config.RESULTS_DIR / MODEL_NAME
    checkpoint_path = config.MODELS_DIR / f"{MODEL_NAME}_best.keras"

    # ---- Data ----
    proc_dirs = prepare_transfer_data()
    train_gen, val_gen, test_gen = transfer_generators(proc_dirs)

    # ---- Model + training (with early stopping, as in the notebook) ----
    model = build_transfer_model("densenet121", dropout=0.6, learning_rate=1e-5)
    model.summary()
    history = model.fit(
        train_gen, epochs=args.epochs, validation_data=val_gen,
        callbacks=make_callbacks(checkpoint_path, early_stopping=True),
        class_weight=balanced_class_weights(train_gen.classes))
    save_history(history, results_dir, "DenseNet-121 (LR=1e-5, Dropout=0.6)")

    # ---- Evaluate the best checkpoint on the Kaggle test set ----
    model = tf.keras.models.load_model(checkpoint_path)
    test_gen.reset()
    y_prob = model.predict(test_gen).ravel()  # P(PNEUMONIA)
    evaluate_and_save(test_gen.classes, y_prob, results_dir / "test", f"{TITLE} - Kaggle test set")
    print(f"\nBest model saved at {checkpoint_path}")


if __name__ == "__main__":
    main()
