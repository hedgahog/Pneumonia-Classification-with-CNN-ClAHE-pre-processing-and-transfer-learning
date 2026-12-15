"""Step 0: download the training dataset and the external (RSNA) dataset, and
convert the RSNA DICOMs to PNG.

Run once:
    python scripts/00_download_data.py

Before the first run, accept the RSNA competition rules on Kaggle and put your
Kaggle API token in ~/.kaggle/kaggle.json (see README, "Kaggle credentials").

Downloads with kagglehub into ./data (or $CXR_DATA_DIR) and records the paths
in data/dataset_paths.json, which every other script reads. The RSNA images are
then written to data/external_rsna/{NORMAL,PNEUMONIA}/<patientId>.png.
"""
import argparse

import _bootstrap  # noqa: F401
from src import config
from src.data import convert_rsna, download_datasets, find_split_dir, list_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Re-download and re-convert even if present")
    args = parser.parse_args()

    paths = download_datasets(force=args.force)
    rsna_dir = convert_rsna(paths["external"], force=args.force)

    print("\n=== Image counts ===")
    for split in ("train", "val", "test"):
        try:
            d = find_split_dir(paths["main"], split)
        except FileNotFoundError:
            print(f"main      {split:5s}: not found")
            continue
        counts = {c: len(list_images(d / c)) for c in config.CLASS_NAMES}
        print(f"main      {split:5s}: {counts}  ({d})")
    counts = {c: len(list_images(rsna_dir / c)) for c in config.CLASS_NAMES}
    print(f"external  rsna : {counts}  ({rsna_dir})")


if __name__ == "__main__":
    main()
