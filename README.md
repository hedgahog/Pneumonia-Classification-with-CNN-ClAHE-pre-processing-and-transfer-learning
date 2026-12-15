# Pneumonia classification from chest X-rays with CNNs

Four CNN configurations trained on the Kaggle *Chest X-Ray Images (Pneumonia)* dataset and evaluated on the Kaggle test set and on an external dataset:

| # | Model | Preprocessing | Input | Script |
|---|-------|---------------|-------|--------|
| 1 | Vanilla CNN (5 conv blocks) | none (raw grayscale) | 150×150×1 | `scripts/01_train_vanilla.py` |
| 2 | Intermediate CNN (same architecture) | CLAHE | 150×150×1 | `scripts/02_train_intermediate.py` |
| 3 | ResNet-50, ImageNet weights, last 30 layers fine-tuned | CLAHE | 224×224×3 | `scripts/03_train_resnet50.py` |
| 4 | DenseNet-121, ImageNet weights, last 30 layers fine-tuned (proposed) | CLAHE | 224×224×3 | `scripts/04_train_densenet121.py` |

The vanilla model is adapted from [this Kaggle notebook](https://www.kaggle.com/code/madz2000/pneumonia-detection-using-cnn-92-6-accuracy).

## Datasets

| Role | Kaggle dataset | Used splits |
|------|----------------|-------------|
| Training + internal test | [`paultimothymooney/chest-xray-pneumonia`](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | train + val (re-split 90/10), test (624 images) |
| External validation | [`yusufmurtaza01/chest-xray-pneumonia-balanced-dataset`](https://www.kaggle.com/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset) | train + val + test, minus every image that is a near-duplicate of a training image (see *External dataset overlap*) |

Both are public, so they download with `kagglehub` without a Kaggle API token.

## Label convention

**Every model and every metric uses `NORMAL = 0`, `PNEUMONIA = 1`.** The sigmoid output of every model is P(PNEUMONIA), and precision, recall and F1 are reported with PNEUMONIA as the positive class. This is the alphabetical folder order Keras uses, and it is defined once in `src/config.py` (`CLASS_NAMES`).

## Project layout

```
.
├── scripts/
│   ├── 00_download_data.py          # download both datasets (run once)
│   ├── 01_train_vanilla.py
│   ├── 02_train_intermediate.py
│   ├── 03_train_resnet50.py
│   ├── 04_train_densenet121.py
│   ├── 05_external_validation.py    # evaluates all 4 saved models on the clean external set
│   └── check_external_overlap.py    # finds training images in the external set; --build-clean writes the clean set
├── src/
│   ├── config.py                    # paths, dataset IDs, labels, seeds, hyperparameters
│   ├── data.py                      # download, loading, CLAHE preprocessing, generators
│   ├── models.py                    # model architectures
│   └── utils.py                     # seeding, callbacks, metrics, plots
├── notebooks/original/              # the original Colab notebooks, kept for reference
├── data/                            # created by step 0 (git-ignored)
├── models/                          # saved .keras models (git-ignored)
├── results/                         # metrics, reports, plots
└── requirements.txt
```

## Setup (Linux server with an NVIDIA GPU)

These steps assume you reach the server over SSH (for example through Tailscale) and that it runs Linux with an NVIDIA driver installed.

### 1. Copy the project to the server

From your own computer, either push the project to GitHub and `git clone` it on the server, or copy it directly:

```bash
scp -r chest-xray-pneumonia-cnn <user>@<server-tailscale-name>:~/
ssh <user>@<server-tailscale-name>
cd ~/chest-xray-pneumonia-cnn
```

### 2. Create a virtual environment and install packages

Python 3.10 to 3.13 work with TensorFlow 2.21 (the notebooks ran on 3.13). Check with `python3 --version`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install "tensorflow[and-cuda]==2.21.0"   # adds the CUDA/cuDNN libraries TensorFlow needs for the GPU
```

The `and-cuda` extra installs NVIDIA's CUDA libraries through pip, so you only need the NVIDIA **driver** on the server, not a system-wide CUDA install. If `pip` reports a conflict with `opencv-python`, replace it with `opencv-python-headless` (same version), which has no GUI dependencies.

### 3. Check that TensorFlow sees the GPU

```bash
nvidia-smi                                                       # driver works, shows GPU(s) and who is using them
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The second command must print at least one `PhysicalDevice(... device_type='GPU')`. An empty list `[]` means training will run on the CPU. Every training script also prints the GPUs it found at the start.

If the server has several GPUs that other people share, pick a free one (see `nvidia-smi`) with `export CUDA_VISIBLE_DEVICES=0` before running a script.

### 4. Kaggle credentials

Both datasets are public, and `kagglehub` downloads public datasets without logging in ([kagglehub README](https://github.com/Kaggle/kagglehub#authenticate)). Try step 0 first without credentials.

If the download is refused (for example, Kaggle asks you to accept terms), create a token at https://www.kaggle.com/settings/api ("Create New Token") and put it on the server:

```bash
mkdir -p ~/.kaggle
# copy kaggle.json from your computer:  scp kaggle.json <user>@<server>:~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

Do not commit `kaggle.json` to Git. If the server cannot reach kaggle.com at all, download the two datasets on your computer and copy them to the server's `data/` folder (see `src/data.py`, `download_datasets`).

## How to run (in this order)

```bash
source .venv/bin/activate
python scripts/00_download_data.py        # ~3 GB in total, writes data/dataset_paths.json
python scripts/01_train_vanilla.py
python scripts/02_train_intermediate.py
python scripts/03_train_resnet50.py
python scripts/04_train_densenet121.py
python scripts/check_external_overlap.py --build-clean   # builds data/external_clean/
python scripts/05_external_validation.py
```

Steps 1–4 are independent of each other and can run in any order. Step 5 needs all four models in `models/` and the clean external set from `check_external_overlap.py --build-clean`.

Each training script:
1. sets the random seed (42),
2. loads and preprocesses the data,
3. trains for up to 12 epochs, saving the checkpoint with the best validation accuracy to `models/<name>_best.keras`,
4. reloads that checkpoint and evaluates it on the Kaggle test set (624 images).

### Optional: ResNet-50 first (unstable) attempt

The ResNet-50 notebook first trained with lr 3e-5 and dropout 0.5. Validation loss fluctuated, so it was retrained with lr 1e-5 and dropout 0.6, and that second run is the reported model. To also train and report the first attempt, for example to show why it was replaced:

```bash
python scripts/03_train_resnet50.py --with-prestable
```

This trains the first attempt, saves its training curves, and evaluates its best checkpoint on the Kaggle test set (`results/resnet50/prestable/`). It then re-seeds and trains the reported run exactly as without the flag, so the reported model's results don't depend on whether the option was used. The first attempt is **not** evaluated on the external dataset.

### Running long jobs so they survive an SSH disconnect

If your SSH session drops, anything started directly in it is killed. Use **tmux** (recommended) or **nohup**.

**tmux** lets you detach and come back later:

```bash
tmux new -s cxr                       # start a named session
source .venv/bin/activate
python scripts/03_train_resnet50.py 2>&1 | tee logs/resnet50.log
# detach: press Ctrl+b, then d. You can now close SSH.

tmux attach -t cxr                    # reconnect later
tmux ls                               # list sessions
```

**nohup** runs everything in the background and writes to a log file:

```bash
mkdir -p logs
nohup bash -c '
  source .venv/bin/activate &&
  python scripts/01_train_vanilla.py &&
  python scripts/02_train_intermediate.py &&
  python scripts/03_train_resnet50.py &&
  python scripts/04_train_densenet121.py &&
  python scripts/check_external_overlap.py --build-clean &&
  python scripts/05_external_validation.py
' > logs/run_all.log 2>&1 &

tail -f logs/run_all.log              # watch progress (Ctrl+c stops watching, not the job)
```

`&&` stops the chain if a step fails, so check the end of the log. `logs/` is git-ignored.

### Getting the results back to your computer

```bash
scp -r <user>@<server-tailscale-name>:~/chest-xray-pneumonia-cnn/results ./
```

`results/` is small (metrics, reports, plots) and can be committed. `models/` should not be (see below).

### Configurable paths

| Variable | Default | Purpose |
|----------|---------|---------|
| `CXR_DATA_DIR` | `./data` | downloaded and preprocessed datasets |
| `CXR_MODELS_DIR` | `./models` | saved `.keras` models |
| `CXR_RESULTS_DIR` | `./results` | metrics, reports, plots |

## Outputs

```
results/<model>/history.csv, history.png                  training curves
results/<model>/test/metrics.json                         accuracy, precision, recall, F1, AUC (PNEUMONIA positive)
results/<model>/test/classification_report.txt            per-class report + confusion matrix
results/<model>/test/confusion_matrix.png
results/resnet50/prestable/history.png, test/...          first ResNet-50 attempt (only with --with-prestable)
results/external/clean/<model>/...                        same files for the clean external set
results/external/clean/summary.csv                        all metrics, all four models
results/external/clean/comparison.png                     bar chart: accuracy, precision, recall, AUC per model
results/external_overlap_<split>.csv                      external images that match a training image
results/external_clean_manifest.csv                       kept/dropped decision for every external image
```

## Preprocessing per model

| Model | Steps (in order) |
|-------|------------------|
| Vanilla | read grayscale → resize 150×150 (OpenCV) → ÷255 |
| Intermediate | read grayscale → resize 150×150 → CLAHE (clip 2.0, 8×8 tiles) → ÷255 |
| ResNet-50 / DenseNet-121 | read grayscale → resize 224×224 → CLAHE → copy to 3 channels → save to disk → load with `flow_from_directory`, ÷255 |

The external validation script uses **the same functions** for the external images, so each model is evaluated on data prepared exactly as its training data.

Training augmentation for all four models: rotation 30°, zoom 0.2, width/height shift 0.1, horizontal flip. Class imbalance is handled with `class_weight='balanced'`.

## Changes from the original notebooks

The training logic, architectures and hyperparameters are unchanged. These changes were made for reproducibility and label consistency:

1. **Labels for the vanilla and intermediate CNNs were flipped** from `PNEUMONIA = 0, NORMAL = 1` to `NORMAL = 0, PNEUMONIA = 1`, so that all four models output P(PNEUMONIA). These two models were retrained with this code. Results from the original notebooks for these two models came from models that output P(NORMAL).
2. **Google Drive mounting was removed.** Paths are relative and can be changed with environment variables.
3. **Image files are loaded in sorted order.** `os.listdir` order depends on the operating system, which could change the train/validation split on another machine.
4. **Seeds are set before any work**, TensorFlow op determinism is enabled, and the augmentation stream for the vanilla/intermediate models is seeded.
5. **External validation now uses the training preprocessing.** The original notebook applied CLAHE to full-resolution images and let Keras resize them (nearest-neighbour). Training applied CLAHE *after* resizing with OpenCV. The new script uses the training functions. Because of this, external results for **all four** models can differ from the notebook, not only for the two retrained models.
6. **External metrics use PNEUMONIA as the positive class for every model.** In the original notebook, precision, recall and F1 for the vanilla and intermediate models were computed with NORMAL as the positive class, so they could not be compared with ResNet-50 and DenseNet-121.
7. Fixed a cell-order bug in the external notebook: `fast_evaluation_dir` was used before it was defined.
8. ResNet-50: the notebook trained a first, unstable attempt (lr 3e-5, dropout 0.5) before the reported stabilized run (lr 1e-5, dropout 0.6). The script trains only the reported run by default. `--with-prestable` also runs the first attempt and evaluates it on the Kaggle test set (see *Optional: ResNet-50 first (unstable) attempt*).
9. Minor: images are held as float32 instead of float64 (same values, half the memory), and the no-op `datagen.fit(...)` call was removed (it only matters for feature-wise normalization, which was off).

### Evaluating models trained with the original notebooks

If you want to evaluate the **old** vanilla/intermediate models (which output P(NORMAL)) without retraining, copy them into `models/` and run:

```bash
python scripts/05_external_validation.py --flip-output vanilla intermediate
```

This uses `1 - p` as P(PNEUMONIA) for those two models. Results are written to a separate folder so they do not overwrite the main results.

## Reproducibility notes and limitations

- **Bit-identical results are not guaranteed** across different hardware (CPU vs GPU, different GPU models) or library versions, even with fixed seeds. Expect small differences in the final numbers.
- **The validation sets differ between model families.** The vanilla and intermediate CNNs pool the train and original val folders and use a stratified `train_test_split` (4,708 / 524). ResNet-50 and DenseNet-121 use Keras' `validation_split` on the train folder only (4,695 / 521). The **test set (624 images) is the same for all four models**, so test and external results are comparable. Validation curves are not directly comparable.
- **ImageNet normalization.** ResNet-50 and DenseNet-121 receive pixels scaled to [0, 1] rather than each network's own `preprocess_input`. The models were trained and evaluated this way consistently, but this differs from how the ImageNet weights were originally trained.
- **External dataset overlap.** The external dataset reuses training images: in its val split, 1,173 of 1,700 images are byte-identical to training images and 1,204 are within Hamming distance 10/256 of one (dHash). `python scripts/check_external_overlap.py --build-clean` checks the external train, val and test splits against all training images, drops every near-duplicate of a training image, removes near-duplicates within what is left (dropping both images when their labels disagree), and writes the rest to `data/external_clean/NORMAL|PNEUMONIA/`. It prints the count per class, and `results/external_clean_manifest.csv` records each decision. `05_external_validation.py` uses this clean set by default (`--split val` evaluates on the raw split instead). Perceptual hashing finds resized and re-encoded copies, but not crops or heavy edits, so the clean set can still contain a few training images. Checking a sample of the manifest by eye is worthwhile.
- **Model files are not in the repository.** The ResNet-50 checkpoint is about 217 MB, above GitHub's 100 MB file limit. Share trained models through Google Drive or Git LFS, or retrain them with the scripts.

## Results

Fill in after running the scripts (values come from `results/*/test/metrics.json` and `results/external/clean/summary.csv`). Report the number of images in the clean external set with the external results.

| Model | Test acc. | Test recall (PNEUMONIA) | Test AUC | External acc. | External recall | External AUC |
|-------|-----------|-------------------------|----------|---------------|-----------------|--------------|
| Vanilla CNN | | | | | | |
| Intermediate CNN (CLAHE) | | | | | | |
| ResNet-50 + CLAHE | | | | | | |
| DenseNet-121 + CLAHE | | | | | | |
