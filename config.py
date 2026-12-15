"""Step 0: download the training dataset and the external validation dataset.

Run once:
    python scripts/00_download_data.py

Downloads with kagglehub into ./data (or $CXR_DATA_DIR) and records the paths
in data/dataset_paths.json, which every other script reads. Public Kaggle
datasets do not need a Kaggle API token.
"""
import argparse

import _bootstrap  # noqa: F401
from src.data import download_datasets, find_split_dir, list_images
from src import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()

    paths = download_datasets(force=args.force)

    print("\n=== Image counts ===")
    for key, splits in (("main", ["train", "val", "test"]), ("external", ["train", "val", "test"])):
        for split in splits:
            try:
                d = find_split_dir(paths[key], split)
            except FileNotFoundError:
                print(f"{key:9s} {split:5s}: not found")
                continue
            counts = {c: len(list_images(d / c)) for c in config.CLASS_NAMES}
            print(f"{key:9s} {split:5s}: {counts}  ({d})")


if __name__ == "__main__":
    main()
