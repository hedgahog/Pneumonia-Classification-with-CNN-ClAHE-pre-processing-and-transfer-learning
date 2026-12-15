"""Optional sanity check: does the external dataset reuse images from the training dataset?

    python scripts/check_external_overlap.py              # compares external 'val' split
    python scripts/check_external_overlap.py --split train

Why: many "balanced" pneumonia datasets on Kaggle are re-packaged from the same
Kermany et al. images used for training. If the external set contains training
images, the external results overstate generalization.

Method: a 256-bit difference hash (dHash) of each grayscale image. Exact byte
duplicates are caught by MD5; resized or re-encoded copies by a small Hamming
distance between dHashes. A match is a *candidate*: open a few of the pairs in
results/external_overlap_<split>.csv to confirm by eye.
"""
import argparse
import hashlib

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from src import config
from src.data import dataset_root, find_split_dir, list_images

HASH_SIZE = 16  # 16x16 = 256-bit hash


def dhash(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).ravel())


def index_split(split_dir):
    paths, hashes, md5s = [], [], []
    for c in config.CLASS_NAMES:
        for p in list_images(split_dir / c):
            h = dhash(p)
            if h is None:
                continue
            paths.append(p); hashes.append(h)
            md5s.append(hashlib.md5(p.read_bytes()).hexdigest())
    return paths, np.stack(hashes), md5s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", help="External split to check")
    parser.add_argument("--max-distance", type=int, default=10,
                        help="Max Hamming distance (out of 256 bits) to count as a candidate duplicate")
    args = parser.parse_args()

    main_root = dataset_root("main")
    print("Hashing training dataset (train + val + test)...")
    m_paths, m_hash, m_md5 = [], [], []
    for split in ("train", "val", "test"):
        p, h, md5 = index_split(find_split_dir(main_root, split))
        m_paths += p; m_hash.append(h); m_md5 += md5
    m_hash = np.concatenate(m_hash)
    md5_lookup = {h: p for h, p in zip(m_md5, m_paths)}

    print(f"Hashing external '{args.split}' split...")
    e_paths, e_hash, e_md5 = index_split(find_split_dir(dataset_root("external"), args.split))

    rows = []
    for path, h, md5 in zip(e_paths, e_hash, e_md5):
        dist = np.unpackbits(np.bitwise_xor(m_hash, h), axis=1).sum(axis=1)
        j = int(dist.argmin())
        exact = md5 in md5_lookup
        if exact or dist[j] <= args.max_distance:
            rows.append({"external_image": str(path), "closest_training_image": str(m_paths[j]),
                         "hamming_distance": int(dist[j]), "identical_bytes": exact})

    out = config.RESULTS_DIR / f"external_overlap_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["external_image", "closest_training_image",
                                "hamming_distance", "identical_bytes"]).to_csv(out, index=False)
    n_exact = sum(r["identical_bytes"] for r in rows)
    print(f"\nExternal images checked:     {len(e_paths)}")
    print(f"Byte-identical to training:  {n_exact}")
    print(f"Candidate near-duplicates:   {len(rows)} (Hamming <= {args.max_distance}/256)")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
