"""Step 3: ResNet-50 (ImageNet weights) with CLAHE preprocessing.

    python scripts/03_train_resnet50.py
    python scripts/03_train_resnet50.py --with-prestable   # also train the original single-stage setup

Images: 224x224 -> CLAHE -> replicated to 3 channels, written once to
data/processed/ and streamed with flow_from_directory (avoids running out of RAM).

Reported model: two-stage fine-tuning, identical to DenseNet-121 (see README):
  stage 1: base frozen (BatchNorm in inference mode), head only, lr 1e-3, 5 epochs
  stage 2: top 20% of the base's layers unfrozen (BatchNorm stays frozen), lr 1e-5,
           12 epochs, no early stopping (as in the notebook)
Dropout 0.6. All of these can be changed with the options below.

--with-prestable additionally trains the ORIGINAL notebook's first attempt as a
baseline for the old setup: single stage, last 30 layers trainable, lr 3e-5,
dropout 0.5. It is evaluated on the Kaggle test set only (not on the external set).

Saves:
    models/resnet50_best.keras          best val_accuracy checkpoint over both stages
    results/resnet50/history.csv|png    training curves of both stages (dashed line = stage 2 start)
    results/resnet50/test/              Kaggle test-set metrics, report, confusion matrix
  with --with-prestable, also:
    models/resnet50_prestable.keras     best val_accuracy checkpoint of the old setup
    results/resnet50/prestable/history.csv|png   its training curves
    results/resnet50/prestable/test/             its Kaggle test-set metrics and confusion matrix

Labels: NORMAL = 0, PNEUMONIA = 1 (Keras alphabetical folder order), sigmoid = P(PNEUMONIA).
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.utils import set_seed, print_versions
from src.cli import add_two_stage_args

MODEL_NAME = "resnet50"
TITLE = "ResNet-50 with CLAHE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_two_stage_args(parser)
    parser.add_argument("--with-prestable", action="store_true",
                        help="Also train the original single-stage setup (last 30 layers, "
                             "lr 3e-5, dropout 0.5) as a baseline")
    args = parser.parse_args()

    set_seed()
    print_versions()

    import tensorflow as tf

    from src.data import prepare_transfer_data, transfer_generators
    from src.models import build_transfer_model
    from src.transfer import save_two_stage_history, train_two_stage
    from src.utils import balanced_class_weights, evaluate_and_save, make_callbacks, save_history

    config.ensure_output_dirs()
    results_dir = config.RESULTS_DIR / MODEL_NAME

    # ---- Data ----
    proc_dirs = prepare_transfer_data()
    train_gen, val_gen, test_gen = transfer_generators(proc_dirs)
    class_weights = balanced_class_weights(train_gen.classes)

    # ---- Optional: original single-stage setup (old-setup baseline; not the reported model) ----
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
        # Re-seed so the reported run starts from the same random state as
        # a run without --with-prestable (same weights init, same shuffling).
        set_seed()
        train_gen, val_gen, test_gen = transfer_generators(proc_dirs)

    # ---- Reported model: two-stage training (no early stopping, as in the notebook) ----
    checkpoint_path = config.MODELS_DIR / f"{MODEL_NAME}_best.keras"
    h1, h2, info = train_two_stage(
        "resnet50", train_gen, val_gen, class_weights, checkpoint_path,
        stage1_epochs=args.stage1_epochs, stage2_epochs=args.epochs,
        head_lr=args.head_lr, finetune_lr=args.finetune_lr,
        unfreeze_fraction=args.unfreeze_fraction, dropout=args.dropout, early_stopping=False)
    save_two_stage_history(h1, h2, results_dir,
                           f"ResNet-50 two-stage (top {args.unfreeze_fraction:.0%} unfrozen)")

    # ---- Evaluate the best checkpoint on the Kaggle test set ----
    model = tf.keras.models.load_model(checkpoint_path)
    test_gen.reset()
    y_prob = model.predict(test_gen).ravel()  # P(PNEUMONIA)
    evaluate_and_save(test_gen.classes, y_prob, results_dir / "test", f"{TITLE} - Kaggle test set")
    print(f"\nBest model saved at {checkpoint_path}")


if __name__ == "__main__":
    main()
