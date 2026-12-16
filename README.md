# Pneumonia classification from chest X-rays with CNNs

Four CNN configurations trained on the Kaggle *Chest X-Ray Images (Pneumonia)* dataset and evaluated on the Kaggle test set and on an independent external dataset (RSNA Pneumonia Detection Challenge):

| # | Model | Preprocessing | Input | Script |
|---|-------|---------------|-------|--------|
| 1 | Vanilla CNN (5 conv blocks) | none (raw grayscale) | 150×150×1 | `scripts/01_train_vanilla.py` |
| 2 | Intermediate CNN (same architecture) | CLAHE | 150×150×1 | `scripts/02_train_intermediate.py` |
| 3 | ResNet-50, ImageNet weights, two-stage fine-tuning (top 20% of layers) | CLAHE | 224×224×3 | `scripts/03_train_resnet50.py` |
| 4 | DenseNet-121, ImageNet weights, two-stage fine-tuning (top 20% of layers) (proposed) | CLAHE | 224×224×3 | `scripts/04_train_densenet121.py` |

The vanilla model is adapted from [this Kaggle notebook](https://www.kaggle.com/code/madz2000/pneumonia-detection-using-cnn-92-6-accuracy).

## Datasets

| Role | Kaggle dataset | Used splits |
|------|----------------|-------------|
| Training + internal test | [`paultimothymooney/chest-xray-pneumonia`](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | train + val (re-split 90/10), test (624 images) |
| External validation | [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) (Kaggle competition) | `stage_2_train_images`: "Normal" → NORMAL, "Lung Opacity" → PNEUMONIA, "No Lung Opacity / Not Normal" dropped; one image per `patientId`; minus any near-duplicate of a training image |

The training dataset is public. The RSNA data is a Kaggle **competition**, so before step 0 you must log in to Kaggle, open the [competition rules page](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules) and accept the rules, and put a Kaggle API token on the machine (see *Kaggle credentials*).

### About the external dataset (read before interpreting external results)

- **Cross-population test.** The training data are pediatric chest X-rays (ages 1–5) from Guangzhou Women and Children's Medical Center. RSNA images come from the NIH ChestX-ray14 collection (USA) and are mostly **adults**: the RSNA dataset paper lists 28,255 adult and 1,639 pediatric exams ([Shih et al., 2019](https://pubs.rsna.org/doi/full/10.1148/ryai.2019180041)). External scores therefore measure how well the models transfer to a different population and hospital, and are expected to be lower than the Kaggle test scores.
- **"Lung Opacity" is not a confirmed pneumonia diagnosis.** It marks findings that radiologists judged suspicious for pneumonia. "No Lung Opacity / Not Normal" (other abnormalities) is excluded, because it is neither class in this two-class setup.
- **Patient level.** `stage_2_detailed_class_info.csv` has one row per bounding box, so patients with several opacities appear several times; each `patientId` is used once. In RSNA a `patientId` identifies one image, and the same person can have more than one image ([Shih et al., 2019](https://pubs.rsna.org/doi/full/10.1148/ryai.2019180041) report 12,274 unique patients), so results are not fully independent per person.
- **DICOM → PNG.** Step 0 converts each DICOM to an 8-bit PNG at full resolution (`data/external_rsna/`), with age, sex and view position (AP/PA) in `data/external_rsna/metadata.csv`. Each model's own preprocessing (resize, CLAHE, 3 channels) is applied afterwards by the same functions used for training.
- **Overlap check.** RSNA and the training data come from different hospitals, so no overlap is expected. `check_external_overlap.py` verifies this and removes any near-duplicates anyway.

### Withdrawn external dataset

The first external set, [`yusufmurtaza01/chest-xray-pneumonia-balanced-dataset`](https://www.kaggle.com/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset), failed the overlap check. Of its 8,530 images, 5,993 were byte-identical or near-identical (dHash Hamming distance ≤ 10/256) to training images, and 158 more were near-duplicates of each other. **Every PNEUMONIA image** was a copy of a training image; only 2,379 NORMAL images remained, which cannot give precision, recall or AUC. Its earlier external results were therefore not independent and are not reported. dHash does not detect flipped or cropped copies, so the true overlap may be even larger.

## Label convention

**Every model and every metric uses `NORMAL = 0`, `PNEUMONIA = 1`.** The sigmoid output of every model is P(PNEUMONIA), and precision, recall and F1 are reported with PNEUMONIA as the positive class. This is the alphabetical folder order Keras uses, and it is defined once in `src/config.py` (`CLASS_NAMES`).

## Project layout

```
.
├── scripts/
│   ├── 00_download_data.py          # download both datasets, convert RSNA DICOM -> PNG (run once)
│   ├── 01_train_vanilla.py
│   ├── 02_train_intermediate.py
│   ├── 03_train_resnet50.py
│   ├── 04_train_densenet121.py
│   ├── 05_external_validation.py    # evaluates all 4 saved models on the clean RSNA set
│   ├── 06_benchmark_inference.py    # inference speed and size of the 4 saved models
│   └── check_external_overlap.py    # checks RSNA for training images; --build-clean writes the clean set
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

These steps assume you reach the server over SSH (for example through Tailscale) and that it runs Linux with an NVIDIA driver installed. Utilizing GPU is just an option to increase training speed. For this report, we used CPU.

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

The training dataset is public, but the RSNA data is a Kaggle competition, so step 0 needs a Kaggle login ([kagglehub README](https://github.com/Kaggle/kagglehub#authenticate)):

1. On kaggle.com, open the [RSNA competition rules](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules) and accept them. Without this, the download is refused even with a valid token.
2. Create a token at https://www.kaggle.com/settings/api and put it on the server. `kagglehub` accepts either kind:

   - **API token** (a single string): save it as `~/.kaggle/access_token`, or set `export KAGGLE_API_TOKEN=<token>`.
   - **Legacy `kaggle.json`** (username + key): copy the file to `~/.kaggle/kaggle.json`.

```bash
mkdir -p ~/.kaggle
echo "<your token>" > ~/.kaggle/access_token     # API token, or:
# scp kaggle.json <user>@<server>:~/.kaggle/      # legacy file, run on your computer
chmod 600 ~/.kaggle/access_token ~/.kaggle/kaggle.json 2>/dev/null
```

If step 0 stops after downloading (for example because a package was missing), just run it again: a complete RSNA download in `data/rsna-pneumonia-detection-challenge/` is reused. If that folder is incomplete, step 0 says so; delete the folder or run `python scripts/00_download_data.py --force`.

Do not commit `access_token` or `kaggle.json` to Git. If the server cannot reach kaggle.com at all, download the two datasets on your computer, copy them to the server's `data/` folder, and write their locations to `data/dataset_paths.json` as `{"main": ..., "external": ...}` (see `src/data.py`, `download_datasets`).

## How to run (in this order)

```bash
source .venv/bin/activate
python scripts/00_download_data.py        # several GB; downloads both datasets, converts RSNA to PNG
python scripts/01_train_vanilla.py
python scripts/02_train_intermediate.py
python scripts/03_train_resnet50.py
python scripts/04_train_densenet121.py
python scripts/check_external_overlap.py --build-clean   # builds data/external_clean/
python scripts/05_external_validation.py
python scripts/06_benchmark_inference.py                 # inference speed on the GPU
python scripts/06_benchmark_inference.py --device cpu    # optional: the same on the CPU
```

Steps 1–4 are independent of each other and can run in any order. Step 5 needs all four models in `models/` and the clean external set from `check_external_overlap.py --build-clean`.

Each training script:
1. sets the random seed (42),
2. loads and preprocesses the data,
3. trains for up to 12 epochs (ResNet-50 and DenseNet-121: 5 + 12 epochs in two stages, see below), saving the checkpoint with the best validation accuracy to `models/<name>_best.keras`,
4. reloads that checkpoint and evaluates it on the Kaggle test set (624 images).

### Transfer learning: two-stage fine-tuning (ResNet-50 and DenseNet-121)

Both ImageNet models are trained the same way (`src/transfer.py`):

| | Stage 1: train the head | Stage 2: fine-tune |
|---|---|---|
| Base network | fully frozen | top 20% of its layers trainable (ResNet-50: 35 of 175, DenseNet-121: 85 of 427); **BatchNorm layers stay frozen** |
| BatchNorm | inference mode (`base(x, training=False)`) | still inference mode |
| Learning rate | ResNet-50 1e-3, DenseNet-121 1e-4 (Adam) | 1e-5 (Adam) |
| Epochs | 5 | 12 |
| Head | GlobalAveragePooling → Dense(256, ReLU) → Dropout(0.6) → Dense(1, sigmoid) | same |

The saved model is the best validation-accuracy epoch **of stage 2**, so it is always a fine-tuned model. Inside each model, fixed preprocessing layers convert the [0, 1] input to the scale its ImageNet weights expect (see *Preprocessing per model*). `history.png` shows both stages, with a dashed line where stage 2 starts. All settings can be changed per run, for example `--stage1-epochs 10 --unfreeze-fraction 0.3` (see `--help`).

Why:
- **A new, randomly initialized head produces large gradients at first.** If pretrained layers are trainable at that point, those gradients can damage the ImageNet features. Training the head first on a frozen base, then fine-tuning with a 100× smaller learning rate, avoids this.
- **BatchNorm stays in inference mode.** If BatchNorm layers update their moving statistics during fine-tuning, the statistics shift away from the values the pretrained weights expect, which can undo what the model learned. Batches of 32 grayscale X-rays also give noisy estimates. Calling the base with `training=False` and keeping BatchNorm frozen uses the ImageNet statistics throughout. This two-stage procedure, including the BatchNorm handling, follows the [Keras transfer-learning guide](https://keras.io/guides/transfer_learning/).
- **A comparable share of each network is unfrozen.** The notebooks unfroze the last 30 layers of both models, which is about 17% of ResNet-50's 175 layers but only about 7% of DenseNet-121's 427. A fraction of layers treats the two architectures the same way. Note that the share of *parameters* still differs, because ResNet-50's last blocks are much wider: the top 20% of layers hold about 63% of ResNet-50's base parameters and about 24% of DenseNet-121's. The scripts print the number of trainable parameters for each stage.
- **Matching ImageNet preprocessing.** Pretrained weights, and especially their frozen BatchNorm statistics, assume inputs on the scale they were trained with. The notebooks fed pixels in [0, 1], which is about 100× too small for ResNet-50 and not mean/std-normalized for DenseNet-121. With BatchNorm frozen, nothing in the network can compensate, so the models now convert the input themselves.
- **Lower head learning rate for DenseNet-121.** In the first two-stage run, DenseNet-121's validation loss rose from the first epoch while its training loss fell (the head was overfitting). Its head now trains at 1e-4. ResNet-50 kept 1e-3, where validation loss still fell during stage 1.

*Fix history:* the first two-stage version kept the best epoch over **both** stages. For DenseNet-121 that was stage 1, epoch 1 (validation accuracy 0.931 on 521 images), so the saved model had never been fine-tuned and scored 0.80 on the test set. Only stage-2 epochs are eligible now. The fixes are based on the training and validation curves; no setting was chosen by comparing test scores.

**This differs from the original notebooks**, which trained in a single stage with the last 30 layers trainable (BatchNorm included) from the first epoch. Results are therefore not directly comparable with the notebook results.

### Optional: ResNet-50 original-setup baseline

The ResNet-50 notebook first trained in a single stage with the last 30 layers trainable, lr 3e-5 and dropout 0.5, and validation loss fluctuated. To also train and report this original setup as a baseline, for example to compare it with the two-stage method:

```bash
python scripts/03_train_resnet50.py --with-prestable
```

This trains the original setup (single stage, last 30 layers, lr 3e-5, dropout 0.5, `--epochs` epochs), saves its training curves, and evaluates its best checkpoint on the Kaggle test set (`results/resnet50/prestable/`). It then re-seeds and trains the reported two-stage model exactly as without the flag, so the reported model's results don't depend on whether the option was used. The baseline is **not** evaluated on the external dataset.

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
results/resnet50/prestable/history.png, test/...          ResNet-50 original single-stage setup (only with --with-prestable)
results/external/rsna/<model>/...                         same files for the clean RSNA set
results/external/rsna/summary.csv                         all metrics, all four models
results/external/rsna/comparison.png                      bar chart: accuracy, precision, recall, AUC per model
results/inference/benchmark_gpu.csv                       inference speed and size per model (benchmark_cpu.csv with --device cpu)
results/external_overlap.csv                              RSNA images that match a training image
results/external_clean_manifest.csv                       kept/dropped decision for every external image
```

## Preprocessing per model

| Model | Steps (in order) |
|-------|------------------|
| Vanilla | read grayscale → resize 150×150 (OpenCV) → ÷255 |
| Intermediate | read grayscale → resize 150×150 → CLAHE (clip 2.0, 8×8 tiles) → ÷255 |
| ResNet-50 / DenseNet-121 | read grayscale → resize 224×224 → CLAHE → copy to 3 channels → save to disk → load with `flow_from_directory`, ÷255 → **inside the model:** the backbone's ImageNet preprocessing (DenseNet-121: subtract ImageNet mean, divide by std; ResNet-50: ×255, subtract ImageNet BGR means), identical to Keras' `preprocess_input` |

The external validation script uses **the same functions** for the external images, so each model is evaluated on data prepared exactly as its training data.

Training augmentation for all four models: rotation 30°, zoom 0.2, width/height shift 0.1, horizontal flip. Class imbalance is handled with `class_weight='balanced'`.

## Inference efficiency

`scripts/06_benchmark_inference.py` measures how fast and how large each saved model is when it classifies an X-ray (inference, not training). It loads the four checkpoints from `models/`, gives each model its own preprocessing (same functions as training), and writes `results/inference/benchmark_<gpu|cpu>.csv`:

| Column | Meaning |
|--------|---------|
| `params` | number of parameters |
| `file_mb` | size of the `.keras` checkpoint (includes the optimizer state saved during training) |
| `weights_mb` | size of the weights alone (float32) |
| `read_resize_ms`, `clahe_ms`, `preprocess_ms` | per-image preprocessing: read + resize, CLAHE alone, and all preprocessing |
| `latency_ms_median`, `latency_ms_p95` | model forward pass for one image (batch size 1) |
| `e2e_ms_median`, `e2e_ms_p95` | preprocessing + forward pass for one image |
| `throughput_img_s` | images per second, forward pass at batch size 32 |
| `device_name`, `cpu_name`, `tensorflow` | hardware and version the numbers were measured on |

How it measures: 10 untimed warm-up runs, then the median and 95th percentile over 200 single-image runs and 50 batches of 32. The model runs in graph mode (`tf.function`), and each timed call includes copying the input to the GPU and the prediction back. Images come from the Kaggle test split (warm file cache). Preprocessing runs on the CPU in both modes. Change the counts with `--repeats`, `--batch-repeats` and `--warmup`; see `--help`.

Report the GPU (and CPU) model with the numbers, because timings only hold for that hardware. Run nothing else on the GPU during the benchmark. `--untrained` builds the architectures with random weights so the script can be tried without checkpoints; it writes `benchmark_<device>_untrained.csv`, and its file sizes are not those of the real checkpoints.

## Changes from the original notebooks

The training logic, architectures and hyperparameters are unchanged. These changes were made for reproducibility and label consistency:

1. **Labels for the vanilla and intermediate CNNs were flipped** from `PNEUMONIA = 0, NORMAL = 1` to `NORMAL = 0, PNEUMONIA = 1`, so that all four models output P(PNEUMONIA). These two models were retrained with this code. Results from the original notebooks for these two models came from models that output P(NORMAL).
2. **Google Drive mounting was removed.** Paths are relative and can be changed with environment variables.
3. **Image files are loaded in sorted order.** `os.listdir` order depends on the operating system, which could change the train/validation split on another machine.
4. **Seeds are set before any work**, TensorFlow op determinism is enabled, and the augmentation stream for the vanilla/intermediate models is seeded.
5. **External validation now uses the training preprocessing.** The original notebook applied CLAHE to full-resolution images and let Keras resize them (nearest-neighbour). Training applied CLAHE *after* resizing with OpenCV. The new script uses the training functions. Because of this, external results for **all four** models can differ from the notebook, not only for the two retrained models.
6. **External metrics use PNEUMONIA as the positive class for every model.** In the original notebook, precision, recall and F1 for the vanilla and intermediate models were computed with NORMAL as the positive class, so they could not be compared with ResNet-50 and DenseNet-121.
7. Fixed a cell-order bug in the external notebook: `fast_evaluation_dir` was used before it was defined.
8. **ResNet-50 and DenseNet-121 use two-stage fine-tuning** (frozen base + head at lr 1e-3, then the top 20% of layers at lr 1e-5 with BatchNorm frozen) instead of the notebooks' single stage with the last 30 layers trainable. See *Transfer learning: two-stage fine-tuning*. `--with-prestable` still trains the notebook's original first ResNet-50 setup (lr 3e-5, dropout 0.5) as a baseline and evaluates it on the Kaggle test set (see *Optional: ResNet-50 original-setup baseline*).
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
- **ImageNet normalization.** The two-stage ResNet-50 and DenseNet-121 models apply their backbone's ImageNet preprocessing inside the model, so training, the Kaggle test set and external validation all get it automatically from the saved `.keras` file. The `--with-prestable` baseline and models from the original notebooks do not; they receive pixels scaled to [0, 1], as in the notebooks.
- **External dataset overlap check.** `python scripts/check_external_overlap.py --build-clean` compares every RSNA image with all training images (MD5 plus a 256-bit dHash), drops near-duplicates (Hamming ≤ 10), removes near-duplicates within what is left (dropping both images when their labels disagree), and writes the rest to `data/external_clean/NORMAL|PNEUMONIA/`. It prints the count per class, and `results/external_clean_manifest.csv` records each decision with paths relative to `data/`. Perceptual hashing finds resized and re-encoded copies, but not crops or heavy edits. See *Withdrawn external dataset* for why this check matters.
- **Model files are not in the repository.** The ResNet-50 checkpoint is about 217 MB, above GitHub's 100 MB file limit. Share trained models through Google Drive or Git LFS, or retrain them with the scripts.

## Results

All numbers come from the committed files in `results/`. PNEUMONIA is the positive class, and a prediction is PNEUMONIA when P(PNEUMONIA) > 0.5. Specificity is the recall of the NORMAL class (from each `classification_report.txt`).

### Kaggle test set (n = 624: 390 PNEUMONIA, 234 NORMAL)

| Model | Accuracy | Precision | Recall | Specificity | AUC |
|-------|---------:|----------:|-------:|------------:|----:|
| Vanilla CNN | 86.2% | 82.6% | 98.7% | 65.4% | 0.956 |
| Intermediate CNN (CLAHE) | 86.7% | 83.4% | 98.2% | 67.5% | 0.953 |
| ResNet-50 + CLAHE | **91.8%** | **93.6%** | 93.3% | **89.3%** | **0.972** |
| DenseNet-121 + CLAHE | 89.6% | 90.5% | 93.1% | 83.8% | 0.961 |

Training curves: [vanilla](results/vanilla/history.png), [intermediate](results/intermediate/history.png), [ResNet-50](results/resnet50/history.png), [DenseNet-121](results/densenet121/history.png). Confusion matrices: [vanilla](results/vanilla/test/confusion_matrix.png), [intermediate](results/intermediate/test/confusion_matrix.png), [ResNet-50](results/resnet50/test/confusion_matrix.png), [DenseNet-121](results/densenet121/test/confusion_matrix.png).

### External validation: RSNA (n = 14,862: 6,012 PNEUMONIA, 8,850 NORMAL)

A cross-population test: pediatric training data, mostly adult RSNA images (see *About the external dataset*). Always predicting NORMAL would score 59.5% accuracy.

| Model | Accuracy | Precision | Recall | Specificity | AUC |
|-------|---------:|----------:|-------:|------------:|----:|
| Vanilla CNN | 62.5% | 52.0% | 94.2% | 41.0% | 0.819 |
| Intermediate CNN (CLAHE) | 50.4% | 44.8% | 98.1% | 18.0% | 0.815 |
| ResNet-50 + CLAHE | **64.2%** | **53.2%** | 97.1% | **41.9%** | **0.903** |
| DenseNet-121 + CLAHE | 57.1% | 48.5% | 98.0% | 29.3% | 0.897 |

Plots: [metric comparison](results/external/rsna/comparison.png); confusion matrices for [vanilla](results/external/rsna/vanilla/confusion_matrix.png), [intermediate](results/external/rsna/intermediate/confusion_matrix.png), [ResNet-50](results/external/rsna/resnet50/confusion_matrix.png), [DenseNet-121](results/external/rsna/densenet121/confusion_matrix.png). All metrics: [`summary.csv`](results/external/rsna/summary.csv).

All four models label most adult NORMAL images as PNEUMONIA (specificity 18 to 42%), and the intermediate CNN and DenseNet-121 score below the 59.5% all-NORMAL baseline. AUC stays at 0.82 to 0.90, so the models still rank pneumonia above normal images reasonably well. This suggests (not tested here) that the main problem is the 0.5 threshold, which was not tuned for this population, rather than the ranking itself.

### CPU inference (AMD Ryzen Threadripper 3960X, TensorFlow 2.21.0)

| Model | Input | Parameters | Latency, batch 1 (ms, median) | Throughput, batch 32 (img/s) |
|-------|-------|-----------:|------------------------------:|-----------------------------:|
| Vanilla CNN | 150×150×1 | 1.25 M | 3.84 | 708.7 |
| Intermediate CNN (CLAHE) | 150×150×1 | 1.25 M | 4.20 | 734.3 |
| ResNet-50 + CLAHE | 224×224×3 | 24.1 M | 37.76 | 81.7 |
| DenseNet-121 + CLAHE | 224×224×3 | 7.30 M | 48.52 | 58.8 |

Latency is the model forward pass only; preprocessing adds about 2.3 to 4.5 ms per image. Full numbers: [`benchmark_cpu.csv`](results/inference/benchmark_cpu.csv).
