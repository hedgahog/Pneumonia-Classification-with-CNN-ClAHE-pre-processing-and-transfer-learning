"""Project-wide settings: paths, dataset IDs, label convention, seeds.

Every path can be overridden with an environment variable, so the same code
runs on a laptop, in WSL, or in Google Colab without edits:

    CXR_DATA_DIR      where datasets are downloaded / preprocessed (default: ./data)
    CXR_MODELS_DIR    where trained .keras files are saved          (default: ./models)
    CXR_RESULTS_DIR   where metrics, reports and plots are written  (default: ./results)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("CXR_DATA_DIR", PROJECT_ROOT / "data"))
MODELS_DIR = Path(os.environ.get("CXR_MODELS_DIR", PROJECT_ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("CXR_RESULTS_DIR", PROJECT_ROOT / "results"))

# Where scripts/00_download_data.py records the actual download locations.
# (kagglehub ignores output_dir inside Colab, so we store whatever path it returns.)
DATASET_PATHS_FILE = DATA_DIR / "dataset_paths.json"

# Preprocessed (CLAHE) image folders for the transfer-learning models.
PROCESSED_DIR = DATA_DIR / "processed"

# RSNA DICOMs converted to PNG, one image per patientId, in NORMAL/ and PNEUMONIA/
# (written by scripts/00_download_data.py), with metadata.csv (age, sex, view).
EXTERNAL_RSNA_DIR = DATA_DIR / "external_rsna"

# RSNA images with no near-duplicate in the training data, built by
# `scripts/check_external_overlap.py --build-clean`. Used by 05_external_validation.py.
EXTERNAL_CLEAN_DIR = DATA_DIR / "external_clean"

# ---------------------------------------------------------------------------
# Datasets (Kaggle handles)
# ---------------------------------------------------------------------------
DATASETS = {
    # Training / internal test data (Kermany et al. pediatric CXR, Kaggle mirror)
    "main": "paultimothymooney/chest-xray-pneumonia",
}

# External validation data: RSNA Pneumonia Detection Challenge (NIH ChestX-ray14
# images, mostly adults). A Kaggle *competition*: you must accept its rules on
# Kaggle and be logged in (kaggle.json) before kagglehub can download it.
EXTERNAL_COMPETITION = "rsna-pneumonia-detection-challenge"

# RSNA "class" column (stage_2_detailed_class_info.csv) -> our class folder.
# "No Lung Opacity / Not Normal" (abnormal but not pneumonia-like) is dropped,
# because it is neither NORMAL nor PNEUMONIA in our two-class setup.
RSNA_CLASS_MAP = {"Normal": "NORMAL", "Lung Opacity": "PNEUMONIA"}

# Previously used external set. Withdrawn: 5,993 of its 8,530 images duplicate
# training images, including every PNEUMONIA image (see README).
WITHDRAWN_EXTERNAL_DATASET = "yusufmurtaza01/chest-xray-pneumonia-balanced-dataset"

# ---------------------------------------------------------------------------
# Label convention (used by EVERY model and EVERY evaluation)
# ---------------------------------------------------------------------------
# Index in this list == integer label. This is the same alphabetical order that
# Keras' flow_from_directory uses, so array-based and directory-based loaders
# agree:  NORMAL = 0, PNEUMONIA = 1 (positive class).
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
POSITIVE_CLASS = "PNEUMONIA"
POSITIVE_LABEL = CLASS_NAMES.index(POSITIVE_CLASS)  # == 1

# ---------------------------------------------------------------------------
# Shared hyperparameters / preprocessing settings (copied from the notebooks)
# ---------------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 32
EPOCHS = 12

CUSTOM_IMG_SIZE = 150     # vanilla + intermediate CNNs (grayscale, 1 channel)
TRANSFER_IMG_SIZE = 224   # ResNet-50 + DenseNet-121 (CLAHE, replicated to 3 channels)

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

VAL_FRACTION = 0.1        # 90/10 train/validation split

# Two-stage fine-tuning for ResNet-50 and DenseNet-121 (see README).
STAGE1_EPOCHS = 5         # stage 1: base frozen, train the new head only
HEAD_LR = 1e-3            # stage 1 learning rate (ResNet-50)
DENSENET_HEAD_LR = 1e-4   # DenseNet-121's head overfit from epoch 1 at 1e-3 (val loss rose)
FINETUNE_LR = 1e-5        # stage 2 learning rate
UNFREEZE_FRACTION = 0.2   # stage 2: top 20% of the base's layers trainable (BatchNorm stays frozen)
TRANSFER_DROPOUT = 0.6    # dropout before the output layer (the reported notebook setting)

IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png")


def ensure_output_dirs():
    for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)
