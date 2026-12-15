"""Step 3: ResNet-50 (ImageNet weights) with CLAHE preprocessing.

    python scripts/03_train_resnet50.py
    python scripts/03_train_resnet50.py --with-prestable   # also re-run the first, unstable attempt

Images: 224x224 -> CLAHE -> replicated to 3 channels, written once to
data/processed/ and streamed with flow_from_directory (avoids running out of RAM).
Fine-tuning: last 30 ResNet-50 layers trainable, all earlier layers frozen.

The notebook trained twice:
  1. "prestable": lr 3e-5, dropout 0.5  -> validation loss fluctuated
  2. "stabilized": lr 1e-5, dropout 0.6 -> this is the reported model (resnet50_best.keras)
By default only run 2 is trained. --with-prestable trains run 1 first, as in the
notebook, and evaluates it on the Kaggle test set so the two runs can be compared.
Run 1 is NOT part of external validation (05_external_validation.py).

Saves:
    models/resnet50_best.keras          best val_accuracy checkpoint of the stabilized run
    results/resnet50/history.csv|png    training curves
    results/resnet50/test/              Kaggle test-set metrics, report, confusion matrix
  with --with-prestable, also:
    models/resnet50_prestable.keras     best val_accuracy checkpoint of the first attempt
    results/resnet50/prestable/history.csv|png   its training curves
    results/resnet50/prestable/test/             its Kaggle test-set metrics and confusion matrix

Labels: NORMAL = 0, PNEUMONIA = 1 (Keras alphabetical folder order), sigmoid = P(PNEUMONIA).
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.utils import set_seed, print_versions

MODEL_NAME = "resnet50"
TITLE = "ResNet-50 with CLAHE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--with-prestable", action="store_true",
                        help="Also train the first (lr 3e-5, dropout 0.5) attempt from the notebook")
    args = parser.parse_args()

    set_seed()
    print_versions()

    import tensorflow as tf

    from src.data import prepare_transfer_data, transfer_generators
    from src.models import build_transfer_model
    from src.utils import balanced_class_weights, evaluate_and_save, make_callbacks, save_history

    config.ensure_output_dirs()
    results_dir = config.RESULTS_DIR / MODEL_NAME

    # ---- Data ----
    proc_dirs = prepare_transfer_data()
    train_gen, val_gen, test_gen = transfer_generators(proc_dirs)
    class_weights = balanced_class_weights(train_gen.classes)

    # ---- Optional: first attempt (kept for completeness; not the reported model) ----
    if args.with_prestable:
        pre_ckpt = config.MODELS_DIR / f"{MODEL_NAME}_prestable.keras"
        pre_model = build_transfer_model("resnet50", dropout=0.5, learning_rate=3e-5)
        pre_hist = pre_model.fit(
            train_gen, epochs=args.epochs, validation_data=val_gen,
            callbacks=make_callbacks(pre_ckpt, early_stopping=False),
            class_weight=class_weights)
        pre_title = "Pre-stable ResNet-50 (LR=3e-5, Dropout=0.5)"
        save_history(pre_hist, results_dir / "prestable", pre_title)

        pre_model = tf.keras.models.load_model(pre_ckpt)
        test_gen.reset()
        evaluate_and_save(test_gen.classes, pre_model.predict(test_gen).ravel(),
                          results_dir / "prestable" / "test", f"{pre_title} - Kaggle test set")
        del pre_model
        tf.keras.backend.clear_session()
        # Re-seed so the stabilized run starts from the same random state as
        # a run without --with-prestable (same weights init, same shuffling).
        set_seed()
        train_gen, val_gen, test_gen = transfer_generators(proc_dirs)

    # ---- Stabilized run: lr 1e-5, dropout 0.6 (no early stopping, as in the notebook) ----
    checkpoint_path = config.MODELS_DIR / f"{MODEL_NAME}_best.keras"
    model = build_transfer_model("resnet50", dropout=0.6, learning_rate=1e-5)
    model.summary()
    history = model.fit(
        train_gen, epochs=args.epochs, validation_data=val_gen,
        callbacks=make_callbacks(checkpoint_path, early_stopping=False),
        class_weight=class_weights)
    save_history(history, results_dir, "Stabilized ResNet-50 (LR=1e-5, Dropout=0.6)")

    # ---- Evaluate the best checkpoint on the Kaggle test set ----
    model = tf.keras.models.load_model(checkpoint_path)
    test_gen.reset()
    y_prob = model.predict(test_gen).ravel()  # P(PNEUMONIA)
    evaluate_and_save(test_gen.classes, y_prob, results_dir / "test", f"{TITLE} - Kaggle test set")
    print(f"\nBest model saved at {checkpoint_path}")


if __name__ == "__main__":
    main()
