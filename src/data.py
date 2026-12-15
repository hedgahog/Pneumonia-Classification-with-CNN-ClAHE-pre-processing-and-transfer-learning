"""Dataset download, discovery, and loading.

Two loading paths are kept, because the notebooks used two different ones:

* Array loader (vanilla + intermediate CNNs): every image is read as grayscale
  with OpenCV, resized to 150x150, optionally CLAHE-enhanced, scaled to [0, 1]
  and held in memory.
* Directory loader (ResNet-50 + DenseNet-121): every image is resized to
  224x224, CLAHE-enhanced, replicated to 3 channels and written to disk once,
  then streamed with Keras' flow_from_directory.

Both paths use the label convention in config.CLASS_NAMES
(NORMAL = 0, PNEUMONIA = 1).
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

from . import config


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_datasets(force=False):
    """Download the training dataset and the RSNA competition data with kagglehub,
    and record where they are.

    The training dataset is public and needs no Kaggle token. The RSNA data is a
    Kaggle competition: you must be logged in (kaggle.json) and have accepted the
    competition rules on its Kaggle page, otherwise Kaggle refuses the download.
    """
    import kagglehub

    config.ensure_output_dirs()
    paths = {}
    for key, handle in config.DATASETS.items():
        out_dir = config.DATA_DIR / handle.split("/")[-1]
        print(f"[download] {handle} -> {out_dir}")
        # output_dir is honoured locally; inside Colab kagglehub ignores it and
        # returns its own cache path, which is why we store the returned path.
        path = kagglehub.dataset_download(handle, output_dir=str(out_dir),
                                          force_download=force)
        paths[key] = str(Path(path).resolve())
        print(f"[download] {key}: {paths[key]}")

    comp = config.EXTERNAL_COMPETITION
    out_dir = config.DATA_DIR / comp
    problem = rsna_download_problem(out_dir) if out_dir.exists() else "not downloaded"
    if problem is None and not force:
        # Already complete (e.g. an earlier run downloaded it, then stopped later).
        # kagglehub would refuse here ("output_dir is not empty"), so skip it.
        print(f"[download] Reusing {out_dir}")
        path = out_dir
    else:
        if out_dir.exists() and any(out_dir.iterdir()) and not force:
            raise SystemExit(
                f"[download] {out_dir} exists but is incomplete ({problem}).\n"
                f"  An earlier download was probably interrupted. Delete that folder\n"
                f"  (rm -r \"{out_dir}\") or run this script with --force, then try again.")
        print(f"[download] competition {comp} -> {out_dir}")
        try:
            path = kagglehub.competition_download(comp, output_dir=str(out_dir),
                                                  force_download=force)
        except Exception as e:
            if not _is_auth_error(e):
                raise
            raise SystemExit(
                f"[download] Kaggle refused the RSNA download: {e}\n"
                f"  1. Log in to Kaggle, open https://www.kaggle.com/competitions/{comp}/rules\n"
                f"     and accept the rules (\"Join Competition\" / \"I Understand and Accept\").\n"
                f"  2. Put your API token in ~/.kaggle/access_token or ~/.kaggle/kaggle.json\n"
                f"     (see README, Kaggle credentials).\n"
                f"  3. Run this script again.") from e
    paths["external"] = str(Path(path).resolve())
    print(f"[download] external: {paths['external']}")

    with open(config.DATASET_PATHS_FILE, "w") as f:
        json.dump(paths, f, indent=2)
    print(f"[download] Saved dataset locations to {config.DATASET_PATHS_FILE}")
    return paths


RSNA_REQUIRED = ("stage_2_train_labels.csv", "stage_2_detailed_class_info.csv", "stage_2_train_images")


def rsna_download_problem(rsna_root):
    """None if the RSNA download looks complete, otherwise what is missing."""
    import pandas as pd

    for name in RSNA_REQUIRED:
        if not list(Path(rsna_root).rglob(name)):
            return f"{name} missing"
    image_dir = _find_one(rsna_root, "stage_2_train_images")
    have = {p.stem for p in image_dir.glob("*.dcm")}
    want = set(pd.read_csv(_find_one(rsna_root, "stage_2_detailed_class_info.csv"))["patientId"])
    missing = len(want - have)
    return f"{missing} of {len(want)} DICOM files missing" if missing else None


def _is_auth_error(e):
    """True for errors that mean "not logged in" or "rules not accepted" (HTTP 401/403)."""
    from kagglehub import exceptions as kex

    if isinstance(e, (kex.UnauthenticatedError, kex.CredentialError)):
        return True
    status = getattr(getattr(e, "response", None), "status_code", None)
    return status in (401, 403)


def dataset_root(key):
    """Return the download folder for 'main' or 'external'."""
    if not config.DATASET_PATHS_FILE.exists():
        raise FileNotFoundError(
            f"{config.DATASET_PATHS_FILE} not found. Run `python scripts/00_download_data.py` first."
        )
    with open(config.DATASET_PATHS_FILE) as f:
        return Path(json.load(f)[key])


def find_split_dir(root, split):
    """Find `<something>/<split>/` that contains NORMAL/ and PNEUMONIA/ folders.

    The main Kaggle download nests the data as chest_xray/{train,val,test} and
    also ships a duplicate chest_xray/chest_xray copy plus a __MACOSX folder.
    We pick the shallowest valid match and skip __MACOSX, which reproduces the
    notebooks' `<download>/chest_xray/<split>` path.
    """
    root = Path(root)
    candidates = []
    for p in root.rglob(split):
        if "__MACOSX" in p.parts or not p.is_dir():
            continue
        if all((p / c).is_dir() for c in config.CLASS_NAMES):
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"No '{split}' folder with {config.CLASS_NAMES} found under {root}")
    return min(candidates, key=lambda p: len(p.parts))


def list_images(class_dir):
    """Sorted list of image files. Sorting makes loading order OS-independent
    (os.listdir order differs between Linux, macOS and Windows)."""
    return sorted(p for p in Path(class_dir).iterdir()
                  if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS)


# ---------------------------------------------------------------------------
# RSNA: DICOM -> PNG, one image per patient
# ---------------------------------------------------------------------------
def _find_one(root, name):
    hits = sorted(p for p in Path(root).rglob(name) if "__MACOSX" not in p.parts)
    if not hits:
        raise FileNotFoundError(f"'{name}' not found under {root}")
    return min(hits, key=lambda p: len(p.parts))


def rsna_patient_labels(rsna_root):
    """One row per patientId with its RSNA class, mapped to NORMAL / PNEUMONIA.

    stage_2_detailed_class_info.csv has one row per bounding box, so a patient
    with two opacities appears twice. We keep one row per patient, drop patients
    whose rows disagree (none are expected), and drop "No Lung Opacity / Not Normal".
    """
    import pandas as pd

    info = pd.read_csv(_find_one(rsna_root, "stage_2_detailed_class_info.csv"))
    n_classes = info.groupby("patientId")["class"].nunique()
    conflicting = n_classes[n_classes > 1].index
    if len(conflicting):
        print(f"[rsna] Dropping {len(conflicting)} patients with conflicting classes")
    per_patient = (info[~info["patientId"].isin(conflicting)]
                   .drop_duplicates("patientId").reset_index(drop=True))
    print("[rsna] Patients per RSNA class:")
    print(per_patient["class"].value_counts().to_string())
    per_patient["label"] = per_patient["class"].map(config.RSNA_CLASS_MAP)
    return per_patient.dropna(subset=["label"]).reset_index(drop=True)


def dicom_to_uint8(ds):
    """DICOM pixels as an 8-bit grayscale image (white = dense tissue)."""
    img = ds.pixel_array
    if img.ndim == 3:  # a colour or multi-frame file; not expected in RSNA
        img = img[..., 0] if img.shape[-1] in (3, 4) else img[0]
    if img.dtype != np.uint8:  # e.g. 12/16-bit: stretch the full range to 0-255
        img = img.astype(np.float32)
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / max(hi - lo, 1e-6) * 255.0).astype(np.uint8)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        img = 255 - img  # MONOCHROME1 stores dense tissue as dark
    return img


def convert_rsna(rsna_root, out_dir=None, force=False):
    """Write every NORMAL / PNEUMONIA RSNA training image as
    <out_dir>/<NORMAL|PNEUMONIA>/<patientId>.png at full resolution, plus
    <out_dir>/metadata.csv (patientId, rsna_class, label, age, sex, view).

    Each model's own preprocessing (resize, CLAHE, ...) is applied later, by the
    same functions used for training. A marker file makes re-runs skip the work.
    """
    import pandas as pd
    import pydicom

    out_dir = Path(out_dir or config.EXTERNAL_RSNA_DIR)
    marker = out_dir / ".complete"
    if marker.exists() and not force:
        print(f"[rsna] Reusing {out_dir}")
        return out_dir

    labels = rsna_patient_labels(rsna_root)
    image_dir = _find_one(rsna_root, "stage_2_train_images")
    for c in config.CLASS_NAMES:
        (out_dir / c).mkdir(parents=True, exist_ok=True)

    print(f"[rsna] Converting {len(labels)} DICOMs from {image_dir} -> {out_dir}")
    rows, failed = [], 0
    for i, (pid, rsna_class, label) in enumerate(
            zip(labels["patientId"], labels["class"], labels["label"]), 1):
        src = image_dir / f"{pid}.dcm"
        try:
            ds = pydicom.dcmread(src)
            img = dicom_to_uint8(ds)
        except Exception as e:
            failed += 1
            print(f"  Skipping {src.name}: {e}")
            if failed == 1 and "decode" in str(e).lower():
                print("  (If every file fails to decode, run: pip install pylibjpeg pylibjpeg-libjpeg)")
            continue
        cv2.imwrite(str(out_dir / label / f"{pid}.png"), img)
        age = re.match(r"\s*(\d+)", str(getattr(ds, "PatientAge", "")))  # "51" or "051Y"
        rows.append({"patientId": pid, "rsna_class": rsna_class, "label": label,
                     "age": int(age.group(1)) if age else None,
                     "sex": getattr(ds, "PatientSex", ""),
                     "view": getattr(ds, "ViewPosition", "")})
        if i % 2000 == 0:
            print(f"  {i}/{len(labels)}")

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "metadata.csv", index=False)
    marker.write_text(f"{len(rows)} images\n")
    print(f"[rsna] Wrote {len(rows)} images ({failed} failed)")
    print(meta["label"].value_counts().to_string())
    return out_dir


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def make_clahe():
    return cv2.createCLAHE(clipLimit=config.CLAHE_CLIP_LIMIT,
                           tileGridSize=config.CLAHE_TILE_GRID)


def read_gray_resized(path, img_size, clahe=None):
    """Grayscale read -> resize -> (optional) CLAHE, in the notebooks' order.

    CLAHE is applied AFTER resizing, exactly as in training.
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cv2.imread could not read {path}")
    img = cv2.resize(img, (img_size, img_size))
    if clahe is not None:
        img = clahe.apply(img)
    return img


# ---------------------------------------------------------------------------
# Array loader (vanilla + intermediate)
# ---------------------------------------------------------------------------
def load_split_arrays(split_dir, img_size=config.CUSTOM_IMG_SIZE, use_clahe=False):
    """Load one split into memory.

    Returns x with shape (N, img_size, img_size, 1) scaled to [0, 1] and
    y with NORMAL = 0, PNEUMONIA = 1.
    """
    clahe = make_clahe() if use_clahe else None
    xs, ys = [], []
    for label, class_name in enumerate(config.CLASS_NAMES):
        for path in list_images(Path(split_dir) / class_name):
            try:
                xs.append(read_gray_resized(path, img_size, clahe))
                ys.append(label)
            except Exception as e:  # keep the notebooks' "skip unreadable file" behaviour
                print(f"  Skipping {path.name}: {e}")
    # float32 instead of the notebooks' float64: same values, half the RAM.
    x = (np.asarray(xs, dtype=np.float32) / 255.0).reshape(-1, img_size, img_size, 1)
    y = np.asarray(ys, dtype=np.int64)
    return x, y


# ---------------------------------------------------------------------------
# Directory loader (ResNet-50 + DenseNet-121)
# ---------------------------------------------------------------------------
def build_clahe_split(src_split_dir, dst_split_dir, img_size=config.TRANSFER_IMG_SIZE):
    """Resize -> CLAHE -> 3-channel copy for every image, written to disk once.

    Same steps as cell 11 of the ResNet/DenseNet notebooks. A marker file makes
    re-runs skip the work. The same function is used for the external set so
    that its preprocessing is identical to training.
    """
    dst_split_dir = Path(dst_split_dir)
    marker = dst_split_dir / ".complete"
    if marker.exists():
        print(f"[clahe] Reusing {dst_split_dir}")
        return dst_split_dir

    print(f"[clahe] {src_split_dir} -> {dst_split_dir}")
    clahe = make_clahe()
    n = 0
    for class_name in config.CLASS_NAMES:
        dst = dst_split_dir / class_name
        dst.mkdir(parents=True, exist_ok=True)
        for path in list_images(Path(src_split_dir) / class_name):
            try:
                img = read_gray_resized(path, img_size, clahe)
            except ValueError as e:
                print(f"  Skipping {path.name}: {e}")
                continue
            cv2.imwrite(str(dst / path.name), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            n += 1
    marker.write_text(f"{n} images\n")
    print(f"[clahe] Wrote {n} images")
    return dst_split_dir


def check_class_indices(generator):
    """Fail loudly if Keras ever maps the folders differently from CLASS_NAMES."""
    expected = {name: i for i, name in enumerate(config.CLASS_NAMES)}
    if generator.class_indices != expected:
        raise RuntimeError(f"Unexpected class_indices {generator.class_indices}; expected {expected}")


def prepare_transfer_data():
    """Build (once) the 224x224 CLAHE copies of the main dataset's train/val/test."""
    root = dataset_root("main")
    out = {}
    for split in ("train", "val", "test"):
        out[split] = build_clahe_split(find_split_dir(root, split),
                                       config.PROCESSED_DIR / f"main_clahe_{config.TRANSFER_IMG_SIZE}" / split)
    return out


def eval_generator(directory, img_size=config.TRANSFER_IMG_SIZE, color_mode="rgb"):
    """Unaugmented, unshuffled generator (rescale 1/255) for validation/testing."""
    from keras.src.legacy.preprocessing.image import ImageDataGenerator  # Keras 3 location

    gen = ImageDataGenerator(rescale=1. / 255).flow_from_directory(
        str(directory), target_size=(img_size, img_size), color_mode=color_mode,
        batch_size=config.BATCH_SIZE, class_mode="binary", shuffle=False,
        classes=config.CLASS_NAMES)
    check_class_indices(gen)
    return gen


def transfer_generators(proc_dirs):
    """Train/val/test generators used by ResNet-50 and DenseNet-121 (notebook cell 16).

    The 90/10 split uses Keras' validation_split on the train folder (the
    original 16-image val folder is not used by these two models).
    """
    from keras.src.legacy.preprocessing.image import ImageDataGenerator  # Keras 3 location

    size = (config.TRANSFER_IMG_SIZE, config.TRANSFER_IMG_SIZE)
    train_datagen = ImageDataGenerator(
        rescale=1. / 255, rotation_range=30, zoom_range=0.2, width_shift_range=0.1,
        height_shift_range=0.1, horizontal_flip=True, vertical_flip=False,
        validation_split=config.VAL_FRACTION)
    val_datagen = ImageDataGenerator(rescale=1. / 255, validation_split=config.VAL_FRACTION)

    common = dict(target_size=size, batch_size=config.BATCH_SIZE, class_mode="binary",
                  classes=config.CLASS_NAMES)
    train_gen = train_datagen.flow_from_directory(str(proc_dirs["train"]), subset="training",
                                                  seed=config.SEED, **common)
    val_gen = val_datagen.flow_from_directory(str(proc_dirs["train"]), subset="validation",
                                              shuffle=False, seed=config.SEED, **common)
    test_gen = eval_generator(proc_dirs["test"])
    for g in (train_gen, val_gen):
        check_class_indices(g)
    print(f"Class indices: {train_gen.class_indices}")
    print(f"Train: {train_gen.samples}  Val: {val_gen.samples}  Test: {test_gen.samples}")
    return train_gen, val_gen, test_gen
