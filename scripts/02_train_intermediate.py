"""Step 2: Intermediate CNN = the vanilla architecture + CLAHE preprocessing.

    python scripts/02_train_intermediate.py

Isolates the effect of preprocessing alone: same model, same split, same
augmentation as the vanilla CNN, but each image is CLAHE-enhanced
(clipLimit=2.0, tileGridSize=(8, 8)) after resizing to 150x150.

Adapted from https://www.kaggle.com/code/madz2000/pneumonia-detection-using-cnn-92-6-accuracy

Saves:
    models/intermediate_best.keras            best val_accuracy checkpoint
    results/intermediate/history.csv|png      training curves
    results/intermediate/test/                Kaggle test-set metrics, report, confusion matrix

Labels: NORMAL = 0, PNEUMONIA = 1, so the sigmoid output is P(PNEUMONIA).
(The original notebook used PNEUMONIA = 0; see README "Changes from the notebooks".)
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.utils import set_seed, print_versions

MODEL_NAME = "intermediate"
USE_CLAHE = True
TITLE = "Intermediate CNN (CLAHE)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    set_seed()
    print_versions()

    import numpy as np
    import tensorflow as tf
    from keras.src.legacy.preprocessing.image import ImageDataGenerator  # Keras 3 location
    from sklearn.model_selection import train_test_split

    from src.data import dataset_root, find_split_dir, load_split_arrays
    from src.models import build_custom_cnn
    from src.utils import balanced_class_weights, evaluate_and_save, make_callbacks, save_history

    config.ensure_output_dirs()
    results_dir = config.RESULTS_DIR / MODEL_NAME
    checkpoint_path = config.MODELS_DIR / f"{MODEL_NAME}_best.keras"

    # ---- Load data (150x150 grayscale -> CLAHE, scaled to [0, 1]) ----
    root = dataset_root("main")
    print("Loading training data...")
    x_train, y_train = load_split_arrays(find_split_dir(root, "train"), use_clahe=USE_CLAHE)
    print("Loading validation data...")
    x_val, y_val = load_split_arrays(find_split_dir(root, "val"), use_clahe=USE_CLAHE)
    print("Loading testing data...")
    x_test, y_test = load_split_arrays(find_split_dir(root, "test"), use_clahe=USE_CLAHE)
    print(f"Loaded {len(x_train)} train, {len(x_val)} val, {len(x_test)} test images")

    # ---- Bigger validation set: pool train + the 16 original val images, then stratified 90/10 ----
    x_combined = np.concatenate((x_train, x_val), axis=0)
    y_combined = np.concatenate((y_train, y_val), axis=0)
    x_train_new, x_val_new, y_train_new, y_val_new = train_test_split(
        x_combined, y_combined, test_size=config.VAL_FRACTION,
        stratify=y_combined, random_state=config.SEED)
    print(f"New split: {len(x_train_new)} train / {len(x_val_new)} validation")

    # ---- Augmentation (training data only) ----
    datagen = ImageDataGenerator(
        rotation_range=30, zoom_range=0.2, width_shift_range=0.1,
        height_shift_range=0.1, horizontal_flip=True, vertical_flip=False)

    # ---- Model ----
    model = build_custom_cnn(learning_rate=1e-4)
    model.summary()

    history = model.fit(
        datagen.flow(x_train_new, y_train_new, batch_size=config.BATCH_SIZE, seed=config.SEED),
        epochs=args.epochs,
        validation_data=(x_val_new, y_val_new),
        callbacks=make_callbacks(checkpoint_path, early_stopping=True),
        class_weight=balanced_class_weights(y_train_new),
    )
    save_history(history, results_dir, TITLE)

    # ---- Evaluate the best checkpoint on the Kaggle test set ----
    model = tf.keras.models.load_model(checkpoint_path)
    y_prob = model.predict(x_test, batch_size=config.BATCH_SIZE).ravel()  # P(PNEUMONIA)
    evaluate_and_save(y_test, y_prob, results_dir / "test", f"{TITLE} - Kaggle test set")
    print(f"\nBest model saved at {checkpoint_path}")


if __name__ == "__main__":
    main()
