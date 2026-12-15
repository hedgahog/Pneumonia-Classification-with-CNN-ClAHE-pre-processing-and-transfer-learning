"""Check the external (RSNA) images for overlap with the training data, and build
the clean external set that 05_external_validation.py uses.

    python scripts/check_external_overlap.py                  # report only
    python scripts/check_external_overlap.py --build-clean    # report + write data/external_clean/

Why: an external set must not contain training images, or external results
overstate generalization. The first external dataset used in this project
failed this check badly (see README). RSNA comes from a different hospital
(NIH), so few or no matches are expected; this script verifies that.

Method: a 256-bit difference hash (dHash) of each grayscale image. Exact byte
duplicates are caught by MD5; resized or re-encoded copies by a small Hamming
distance between dHashes. A match is a *candidate*: open a few of the pairs in
results/external_overlap.csv to confirm by eye. dHash does NOT catch flipped,
cropped or heavily edited copies.

With --build-clean, every external image NOT within --max-distance of any
training image (main train + val + test) goes into a pool. Near-duplicates
inside that pool are then removed too, keeping the first image (NORMAL before
PNEUMONIA, then by file name). If two near-duplicates carry DIFFERENT labels,
both are dropped, because one of the labels must be wrong. The result is
written (hard-linked where possible, to save disk space) as

    data/external_clean/NORMAL/<file name>
    data/external_clean/PNEUMONIA/<file name>

with every decision in results/external_clean_manifest.csv. Paths in both CSV
files are relative to the data folder, so they contain no personal paths.
"""
import argparse
import hashlib
import os
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from src import config
from src.data import dataset_root, find_split_dir, list_images

HASH_SIZE = 16  # 16x16 = 256-bit hash
CHUNK = 256     # external images compared per block (keeps memory use small)


def dhash(path):
    """256-bit dHash as 4 uint64 words, or None if the image can't be read."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).ravel()).view(np.uint64)


def hamming(a, b):
    """Hamming distances between hash a (4,) and every row of b (N, 4)."""
    return np.bitwise_count(np.bitwise_xor(b, a)).sum(axis=-1)


def index_split(split_dir):
    paths, labels, hashes, md5s = [], [], [], []
    for label, c in enumerate(config.CLASS_NAMES):
        for p in list_images(split_dir / c):
            h = dhash(p)
            if h is None:
                print(f"  Skipping unreadable image {p}")
                continue
            paths.append(p); labels.append(label); hashes.append(h)
            md5s.append(hashlib.md5(p.read_bytes()).hexdigest())
    hashes = np.stack(hashes) if hashes else np.empty((0, 4), np.uint64)
    return paths, labels, hashes, md5s


def nearest_training(e_hash, m_hash):
    """Closest training image and its distance for every external hash."""
    idx = np.empty(len(e_hash), dtype=np.int64)
    dist = np.empty(len(e_hash), dtype=np.int64)
    for s in range(0, len(e_hash), CHUNK):
        block = e_hash[s:s + CHUNK, None, :]                       # (chunk, 1, 4)
        d = np.bitwise_count(np.bitwise_xor(block, m_hash[None])).sum(axis=-1)
        idx[s:s + CHUNK] = d.argmin(axis=1)
        dist[s:s + CHUNK] = d.min(axis=1)
    return idx, dist


def rel(path):
    """Path relative to the data folder when possible (no personal paths in CSVs)."""
    try:
        return str(Path(path).resolve().relative_to(config.DATA_DIR.resolve()))
    except ValueError:
        return str(path)


def check_external(ext_dir, m_paths, m_hash, md5_lookup, max_distance):
    print(f"\nHashing external images ({ext_dir})...")
    e_paths, e_labels, e_hash, e_md5 = index_split(ext_dir)
    idx, dist = nearest_training(e_hash, m_hash) if len(e_paths) else ([], [])

    rows, records = [], []
    for i, (path, label, md5) in enumerate(zip(e_paths, e_labels, e_md5)):
        exact = md5 in md5_lookup
        overlap = exact or dist[i] <= max_distance
        if overlap:
            rows.append({"external_image": rel(path), "label": config.CLASS_NAMES[label],
                         "closest_training_image": rel(m_paths[idx[i]]),
                         "hamming_distance": int(dist[i]), "identical_bytes": exact})
        records.append({"path": path, "label": label, "hash": e_hash[i],
                        "overlaps_training": overlap,
                        "closest_training_image": rel(m_paths[idx[i]]),
                        "training_distance": int(dist[i])})

    out = config.RESULTS_DIR / "external_overlap.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["external_image", "label", "closest_training_image",
                                "hamming_distance", "identical_bytes"]).to_csv(out, index=False)
    n_exact = sum(r["identical_bytes"] for r in rows)
    print(f"External images checked:     {len(e_paths)}")
    print(f"Byte-identical to training:  {n_exact}")
    print(f"Candidate near-duplicates:   {len(rows)} (Hamming <= {max_distance}/256, includes the identical ones)")
    for label, c in enumerate(config.CLASS_NAMES):
        n = sum(r["label"] == label for r in records)
        n_dup = sum(r["label"] == label and r["overlaps_training"] for r in records)
        print(f"  {c:10s} {n_dup} of {n} match a training image")
    print(f"Details: {out}")
    return records


def deduplicate_pool(records, max_distance):
    """Greedy near-duplicate removal inside the external pool.

    Sets r["status"] to kept / training_duplicate / internal_duplicate /
    label_conflict and r["duplicate_of"] where relevant.
    """
    pool = [r for r in records if not r["overlaps_training"]]  # already NORMAL first, then by name
    for r in records:
        if r["overlaps_training"]:
            r["status"], r["duplicate_of"] = "training_duplicate", r["closest_training_image"]

    kept_hash = np.empty((len(pool), 4), dtype=np.uint64)
    kept = []
    for r in pool:
        if kept:
            d = hamming(r["hash"], kept_hash[:len(kept)])
            j = int(d.argmin())
            if d[j] <= max_distance:
                other = kept[j]
                r["duplicate_of"] = rel(other["path"])
                if other["label"] != r["label"]:
                    r["status"] = "label_conflict"
                    other["status"] = "label_conflict"   # drop both: one label is wrong
                    other["duplicate_of"] = other["duplicate_of"] or rel(r["path"])
                else:
                    r["status"] = "internal_duplicate"
                continue
        kept_hash[len(kept)] = r["hash"]
        kept.append(r)
        r["status"], r["duplicate_of"] = "kept", ""
    return [r for r in kept if r["status"] == "kept"]


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_clean_set(records, kept, clean_dir):
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    # A rebuilt clean set invalidates the cached CLAHE copy that 05 makes from it.
    stale = config.PROCESSED_DIR / f"external_clahe_{config.TRANSFER_IMG_SIZE}" / clean_dir.name
    if stale.exists():
        shutil.rmtree(stale)

    for c in config.CLASS_NAMES:
        (clean_dir / c).mkdir(parents=True, exist_ok=True)
    for r in kept:
        dst = clean_dir / config.CLASS_NAMES[r["label"]] / r["path"].name
        link_or_copy(r["path"], dst)
        r["clean_path"] = rel(dst)

    manifest = config.RESULTS_DIR / "external_clean_manifest.csv"
    pd.DataFrame([{"external_image": rel(r["path"]),
                   "label": config.CLASS_NAMES[r["label"]], "status": r["status"],
                   "duplicate_of": r.get("duplicate_of", ""),
                   "closest_training_distance": r["training_distance"],
                   "clean_path": r.get("clean_path", "")} for r in records]).to_csv(manifest, index=False)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--external-dir", default=str(config.EXTERNAL_RSNA_DIR),
                        help="Folder with NORMAL/ and PNEUMONIA/ to check "
                             f"(default: {config.EXTERNAL_RSNA_DIR})")
    parser.add_argument("--max-distance", type=int, default=10,
                        help="Max Hamming distance (out of 256 bits) to count as a candidate duplicate")
    parser.add_argument("--build-clean", action="store_true",
                        help="Write the non-overlapping, de-duplicated images to --clean-dir")
    parser.add_argument("--clean-dir", default=str(config.EXTERNAL_CLEAN_DIR),
                        help=f"Output folder for --build-clean (default: {config.EXTERNAL_CLEAN_DIR})")
    args = parser.parse_args()

    ext_dir = Path(args.external_dir)
    if not all((ext_dir / c).is_dir() for c in config.CLASS_NAMES):
        raise SystemExit(f"{ext_dir} has no {config.CLASS_NAMES} folders. "
                         "Run `python scripts/00_download_data.py` first.")

    main_root = dataset_root("main")
    print("Hashing training dataset (train + val + test)...")
    m_paths, m_hash, m_md5 = [], [], []
    for split in ("train", "val", "test"):
        p, _, h, md5 = index_split(find_split_dir(main_root, split))
        m_paths += p; m_hash.append(h); m_md5 += md5
    m_hash = np.concatenate(m_hash)
    md5_lookup = set(m_md5)
    print(f"Training images hashed:      {len(m_paths)}")

    records = check_external(ext_dir, m_paths, m_hash, md5_lookup, args.max_distance)
    if not args.build_clean:
        return

    kept = deduplicate_pool(records, args.max_distance)
    manifest = write_clean_set(records, kept, Path(args.clean_dir))

    counts = pd.Series([r["status"] for r in records]).value_counts()
    print(f"\n=== Clean external set ({args.clean_dir}) ===")
    print(f"External images checked:            {len(records)}")
    for status in ("training_duplicate", "internal_duplicate", "label_conflict", "kept"):
        print(f"  {status:33s} {int(counts.get(status, 0))}")
    for label, c in enumerate(config.CLASS_NAMES):
        print(f"  {c:33s} {sum(r['label'] == label for r in kept)}")
    if any(sum(r["label"] == label for r in kept) == 0 for label in range(len(config.CLASS_NAMES))):
        print("WARNING: a class has no images left. Precision, recall and AUC are undefined; "
              "do not report external results from this set.")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
