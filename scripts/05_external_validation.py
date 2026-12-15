"""Step 5: Evaluate all four saved models on the external dataset (RSNA).

    python scripts/05_external_validation.py

The models are evaluated on data/external_clean/: the RSNA Pneumonia Detection
Challenge images (Normal -> NORMAL, Lung Opacity -> PNEUMONIA) that have no
near-duplicate in the training data. Build it first with

    python scripts/00_download_data.py                       # downloads + converts RSNA
    python scripts/check_external_overlap.py --build-clean

RSNA is mostly ADULT chest X-rays from NIH (USA); the models were trained on
PEDIATRIC X-rays from Guangzhou. This is a cross-population test, so expect
lower scores than on the Kaggle test set. "Lung Opacity" means findings
suspicious for pneumonia, not a confirmed diagnosis.

Each model sees the external images preprocessed EXACTLY as its training data:
    vanilla       150x150 grayscale, raw                       (in-memory arrays)
    intermediate  150x150 grayscale -> CLAHE                   (in-memory arrays)
    resnet50      224x224 -> CLAHE -> 3 channels, from disk    (flow_from_directory)
    densenet121   224x224 -> CLAHE -> 3 channels, from disk    (flow_from_directory)

All metrics use PNEUMONIA = 1 as the positive class.

Models trained with the ORIGINAL notebooks (vanilla/intermediate used
PNEUMONIA = 0, so their output is P(NORMAL)) can still be evaluated
correctly with --flip-output vanilla intermediate, which converts their
output with 1 - p. Models trained with this repository need no flag.

Saves:
    results/external/<name>/<model>/   metrics.json, classification_report.txt, confusion_matrix.png
    results/external/<name>/summary.csv
    results/external/<name>/comparison.png       accuracy, precision, recall, AUC per model
    (<name> is "rsna" by default; with --flip-output, results go to
     results/external/<name>_flipped_<models>/ instead)
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from src import config
from src.utils import set_seed

MODEL_SPECS = {
    # name:        (checkpoint file,           loader,   use_clahe)
    "densenet121": ("densenet121_best.keras", "dir", True),
    "resnet50": ("resnet50_best.keras", "dir", True),
    "intermediate": ("intermediate_best.keras", "array", True),
    "vanilla": ("vanilla_best.keras", "array", False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--external-dir", default=str(config.EXTERNAL_CLEAN_DIR),
                        help=f"Folder with NORMAL/ and PNEUMONIA/ (default: {config.EXTERNAL_CLEAN_DIR})")
    parser.add_argument("--name", default="rsna",
                        help="Results go to results/external/<name>/ (default: rsna)")
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    parser.add_argument("--flip-output", nargs="*", default=[], choices=list(MODEL_SPECS),
                        help="Models whose output is P(NORMAL) (old notebook-trained vanilla/intermediate)")
    args = parser.parse_args()

    set_seed()

    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    import tensorflow as tf

    from src.data import build_clahe_split, eval_generator, list_images, load_split_arrays
    from src.utils import evaluate_and_save

    config.ensure_output_dirs()
    ext_split_dir = Path(args.external_dir)
    if not all((ext_split_dir / c).is_dir() for c in config.CLASS_NAMES):
        raise SystemExit(f"{ext_split_dir} not found. Build it with "
                         "`python scripts/check_external_overlap.py --build-clean`.")
    counts = {c: len(list_images(ext_split_dir / c)) for c in config.CLASS_NAMES}
    if min(counts.values()) == 0:
        raise SystemExit(f"{ext_split_dir} has an empty class {counts}; precision, recall "
                         "and AUC would be undefined.")
    out_root = config.RESULTS_DIR / "external" / args.name
    if args.flip_output:  # keep legacy-model results apart from the main results
        out_root = out_root.with_name(f"{args.name}_flipped_{'_'.join(sorted(args.flip_output))}")
    print(f"External images: {ext_split_dir} {counts}")

    # Load each preprocessing variant once and reuse it across models.
    array_cache = {}
    clahe_dir = None

    rows = []
    for name in args.models:
        ckpt_file, loader, use_clahe = MODEL_SPECS[name]
        ckpt = config.MODELS_DIR / ckpt_file
        if not ckpt.exists():
            print(f"\n[skip] {name}: {ckpt} not found")
            continue
        print(f"\n=== Evaluating {name} ({ckpt.name}) ===")
        model = tf.keras.models.load_model(ckpt)

        if loader == "array":
            if use_clahe not in array_cache:
                array_cache[use_clahe] = load_split_arrays(ext_split_dir, config.CUSTOM_IMG_SIZE,
                                                           use_clahe=use_clahe)
            x, y_true = array_cache[use_clahe]
            y_prob = model.predict(x, batch_size=config.BATCH_SIZE).ravel()
        else:
            if clahe_dir is None:
                clahe_dir = build_clahe_split(
                    ext_split_dir,
                    config.PROCESSED_DIR / f"external_clahe_{config.TRANSFER_IMG_SIZE}" / ext_split_dir.name)
            gen = eval_generator(clahe_dir)
            y_true = gen.classes
            y_prob = model.predict(gen).ravel()

        if name in args.flip_output:
            print(f"[{name}] Output treated as P(NORMAL) -> using 1 - p as P(PNEUMONIA)")
            y_prob = 1.0 - y_prob

        metrics = evaluate_and_save(y_true, y_prob, out_root / name,
                                    f"{name} - external {args.name} set")
        rows.append({"Model": name, **metrics})
        tf.keras.backend.clear_session()

    if not rows:
        print("No models evaluated. Train them first (scripts 01-04).")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "summary.csv", index=False)
    print("\n=== External validation summary (positive class = PNEUMONIA) ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Plot the four headline metrics (F1 stays in summary.csv).
    plot_metrics = ["Accuracy", "Precision", "Recall", "AUC"]
    melted = df[["Model"] + plot_metrics].melt(id_vars="Model", var_name="Metric", value_name="Value")
    fig = plt.figure(figsize=(14, 7))
    sns.barplot(x="Metric", y="Value", hue="Model", data=melted, palette="viridis")
    plt.title(f"Model comparison on external {args.name} set (positive class = PNEUMONIA)", fontsize=16)
    plt.ylim(0, 1.05)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    fig.tight_layout()
    fig.savefig(out_root / "comparison.png", dpi=100)
    plt.close(fig)
    print(f"\nSaved {out_root / 'summary.csv'} and {out_root / 'comparison.png'}")


if __name__ == "__main__":
    main()
