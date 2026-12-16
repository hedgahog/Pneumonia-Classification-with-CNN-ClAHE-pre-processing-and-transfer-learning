"""Step 6: Measure inference speed and size of the four saved models.

    python scripts/06_benchmark_inference.py                 # on the GPU (if TensorFlow sees one)
    python scripts/06_benchmark_inference.py --device cpu    # force CPU

"Inference" = using a trained model to classify an X-ray (no training). For each
model in models/ this reports:

    params              number of parameters (weights) in the model
    file_mb             size of the saved .keras file (includes the optimizer state
                        that ModelCheckpoint saves, so it is larger than the weights)
    weights_mb          size of the weights alone (float32, 4 bytes per parameter)
    read_resize_ms      read the image from disk (grayscale) + resize, per image
    clahe_ms            CLAHE, per image (0 for the vanilla model, which has none)
    preprocess_ms       all preprocessing for one image (read, resize, CLAHE, scaling)
    latency_ms_*        model forward pass for ONE image (batch size 1), median and p95
    e2e_ms_*            preprocessing + forward pass for one image, median and p95
    throughput_img_s    images per second for the forward pass at batch size 32

Each model gets exactly its own preprocessing (same functions as training and
05_external_validation.py):
    vanilla       150x150 grayscale, raw
    intermediate  150x150 grayscale -> CLAHE
    resnet50      224x224 -> CLAHE -> 3 channels   (ImageNet scaling is inside the model)
    densenet121   224x224 -> CLAHE -> 3 channels   (ImageNet scaling is inside the model)
For ResNet-50/DenseNet-121, training wrote the CLAHE images to disk first and read
them back. That is a caching step for training, not part of classifying one image,
so here the 3-channel copy is made in memory.

Method: the model is run in TensorFlow graph mode (tf.function), not model.predict,
whose per-call overhead would dominate batch-size-1 timings. Every timed call
includes copying the input to the device and copying the prediction back (which
also waits for the GPU to finish). Each measurement starts with --warmup untimed
runs (graph building, GPU initialisation), then reports the median and 95th
percentile over --repeats runs. Images are read from disk on every run, but after
the first pass they are in the operating system's file cache, so read times are
for a warm cache.

Images: by default the Kaggle test split (after 00_download_data.py), else
--images-dir, else synthetic images (marked "synthetic" in the CSV; fine for the
model timings, less realistic for read/decode times).

Saves results/inference/benchmark_<gpu|cpu>.csv and prints a table.

--untrained builds the four architectures with random weights instead of loading
checkpoints (to test the script without trained models). Forward-pass times are the
same as for trained weights, but file_mb is then the size of a freshly saved model
without optimizer state. Results go to benchmark_<device>_untrained.csv so they are
never mistaken for the real ones.
"""
import argparse
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from src import config

MODEL_SPECS = {
    # name:          (checkpoint file,            img size,                 CLAHE, channels)
    "vanilla": ("vanilla_best.keras", config.CUSTOM_IMG_SIZE, False, 1),
    "intermediate": ("intermediate_best.keras", config.CUSTOM_IMG_SIZE, True, 1),
    "resnet50": ("resnet50_best.keras", config.TRANSFER_IMG_SIZE, True, 3),
    "densenet121": ("densenet121_best.keras", config.TRANSFER_IMG_SIZE, True, 3),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu",
                   help="gpu (default; falls back to CPU with a warning if no GPU is visible) or cpu")
    p.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    p.add_argument("--images-dir", default=None,
                   help="Folder with NORMAL/ and PNEUMONIA/ (default: Kaggle test split)")
    p.add_argument("--n-images", type=int, default=100,
                   help="Number of distinct images to cycle through (default: 100)")
    p.add_argument("--warmup", type=int, default=10, help="Untimed runs before each measurement (default: 10)")
    p.add_argument("--repeats", type=int, default=200,
                   help="Timed single-image runs per model (default: 200)")
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE,
                   help=f"Batch size for the throughput test (default: {config.BATCH_SIZE})")
    p.add_argument("--batch-repeats", type=int, default=50,
                   help="Timed batches per model for throughput (default: 50)")
    p.add_argument("--untrained", action="store_true",
                   help="Build the models with random weights instead of loading checkpoints (testing only)")
    p.add_argument("--out", default=None, help="Output CSV (default: results/inference/benchmark_<device>.csv)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Hardware description
# ---------------------------------------------------------------------------
def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def gpu_name(tf):
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return None
    try:
        return tf.config.experimental.get_device_details(gpus[0]).get("device_name", gpus[0].name)
    except Exception:
        return gpus[0].name


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def pick_images(images_dir, n):
    """Up to n image paths, alternating NORMAL / PNEUMONIA, in sorted order."""
    from src.data import list_images

    per_class = [list_images(Path(images_dir) / c) for c in config.CLASS_NAMES]
    paths = []
    for i in range(max(len(p) for p in per_class)):
        for p in per_class:
            if i < len(p) and len(paths) < n:
                paths.append(p[i])
    return paths


def synthetic_images(n, out_dir):
    """Write n smooth noisy grayscale JPEGs (1200x1000, a typical X-ray size)."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(config.SEED)
    paths = []
    for i in range(n):
        base = cv2.GaussianBlur(rng.integers(0, 256, (120, 100), dtype=np.uint8), (0, 0), 3)
        img = cv2.resize(base, (1000, 1200), interpolation=cv2.INTER_CUBIC)
        img = cv2.add(img, rng.integers(0, 20, img.shape, dtype=np.uint8))
        path = Path(out_dir) / f"synthetic_{i:03d}.jpeg"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def resolve_images(args, tmp_dir):
    if args.images_dir:
        paths = pick_images(args.images_dir, args.n_images)
        if not paths:
            raise SystemExit(f"No images found in {args.images_dir}/NORMAL or /PNEUMONIA")
        return paths, str(args.images_dir)
    try:
        from src.data import dataset_root, find_split_dir
        test_dir = find_split_dir(dataset_root("main"), "test")
        paths = pick_images(test_dir, args.n_images)
        if paths:
            return paths, "kaggle test split"
    except FileNotFoundError:
        pass
    print("[images] Kaggle test split not found; using synthetic images "
          "(run 00_download_data.py or pass --images-dir for real X-rays)")
    return synthetic_images(min(args.n_images, 32), tmp_dir), "synthetic"


def preprocess(path, img_size, clahe, channels):
    """One image, exactly as for training. Returns (array, t_read_resize, t_clahe, t_rest) in seconds."""
    import cv2
    import numpy as np

    from src.data import read_gray_resized

    t0 = time.perf_counter()
    img = read_gray_resized(path, img_size)        # cv2 grayscale read + resize
    t1 = time.perf_counter()
    if clahe is not None:
        img = clahe.apply(img)                     # CLAHE after resizing, as in training
    t2 = time.perf_counter()
    if channels == 3:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    x = (img.astype(np.float32) / 255.0).reshape(1, img_size, img_size, channels)
    t3 = time.perf_counter()
    return x, t1 - t0, t2 - t1, t3 - t2


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_untrained(name):
    from src.models import build_custom_cnn, build_two_stage_model

    if name in ("vanilla", "intermediate"):
        return build_custom_cnn()
    model, _ = build_two_stage_model(name, weights=None)
    return model


def ms(seconds):
    return 1000.0 * seconds


def percentile(values, q):
    import numpy as np
    return float(np.percentile(values, q))


def benchmark_model(name, model, paths, args, tf):
    import numpy as np

    from src.data import make_clahe

    _, img_size, use_clahe, channels = MODEL_SPECS[name]
    clahe = make_clahe() if use_clahe else None

    @tf.function(input_signature=[tf.TensorSpec([None, img_size, img_size, channels], tf.float32)])
    def forward(x):
        return model(x, training=False)

    def run(x):
        return forward(x).numpy()  # .numpy() copies the result back and waits for the device

    # Single image: preprocessing + forward pass, timed separately in the same loop.
    for i in range(args.warmup):
        run(preprocess(paths[i % len(paths)], img_size, clahe, channels)[0])
    t_read, t_clahe, t_prep, t_fwd = [], [], [], []
    for i in range(args.repeats):
        x, a, b, c = preprocess(paths[i % len(paths)], img_size, clahe, channels)
        t0 = time.perf_counter()
        run(x)
        t_fwd.append(time.perf_counter() - t0)
        t_read.append(a); t_clahe.append(b); t_prep.append(a + b + c)
    t_e2e = [p + f for p, f in zip(t_prep, t_fwd)]

    # Throughput: forward pass only, on a preprocessed batch.
    batch = np.concatenate([preprocess(paths[i % len(paths)], img_size, clahe, channels)[0]
                            for i in range(args.batch_size)])
    for _ in range(args.warmup):
        run(batch)
    t_batch = []
    for _ in range(args.batch_repeats):
        t0 = time.perf_counter()
        run(batch)
        t_batch.append(time.perf_counter() - t0)
    batch_med = statistics.median(t_batch)

    return {
        "read_resize_ms": ms(statistics.median(t_read)),
        "clahe_ms": ms(statistics.median(t_clahe)) if use_clahe else 0.0,
        "preprocess_ms": ms(statistics.median(t_prep)),
        "latency_ms_median": ms(statistics.median(t_fwd)),
        "latency_ms_p95": ms(percentile(t_fwd, 95)),
        "e2e_ms_median": ms(statistics.median(t_e2e)),
        "e2e_ms_p95": ms(percentile(t_e2e, 95)),
        "batch_size": args.batch_size,
        "batch_ms_median": ms(batch_med),
        "throughput_img_s": args.batch_size / batch_med,
    }


def main():
    args = parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # must be set before TensorFlow is imported
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import keras
    import pandas as pd
    import tensorflow as tf

    # No set_seed() here: it enables op determinism, which can slow GPU kernels.
    gpu = gpu_name(tf)
    if args.device == "gpu" and gpu is None:
        print("[warn] --device gpu, but TensorFlow sees no GPU. Measuring on the CPU instead.")
    device = "gpu" if (args.device == "gpu" and gpu) else "cpu"
    device_name = gpu if device == "gpu" else cpu_name()
    tf_device = "/GPU:0" if device == "gpu" else "/CPU:0"
    print(f"Device: {device.upper()} ({device_name}); CPU: {cpu_name()}")
    print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}, Python {sys.version.split()[0]}")

    out = Path(args.out) if args.out else (
        config.RESULTS_DIR / "inference" /
        f"benchmark_{device}{'_untrained' if args.untrained else ''}.csv")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        paths, image_source = resolve_images(args, tmp)
        print(f"Images: {len(paths)} from {image_source}")
        for name in args.models:
            ckpt = config.MODELS_DIR / MODEL_SPECS[name][0]
            with tf.device(tf_device):
                if args.untrained:
                    model = build_untrained(name)
                    ckpt = Path(tmp) / f"{name}_untrained.keras"
                    model.save(ckpt)
                    source = "untrained (random weights)"
                elif ckpt.exists():
                    model = tf.keras.models.load_model(ckpt)
                    source = ckpt.name
                else:
                    print(f"\n[skip] {name}: {ckpt} not found (train it first, or use --untrained)")
                    continue
                print(f"\n=== {name} ({source}) ===")
                stats = benchmark_model(name, model, paths, args, tf)

            weights_bytes = sum(int(w.numpy().nbytes) for w in model.weights)
            row = {
                "model": name, "checkpoint": source, "device": device, "device_name": device_name,
                "cpu_name": cpu_name(), "input_shape": "x".join(map(str, model.input_shape[1:])),
                "params": model.count_params(),
                "file_mb": ckpt.stat().st_size / 1e6, "weights_mb": weights_bytes / 1e6,
                **stats,
                "n_images": len(paths), "image_source": image_source,
                "repeats": args.repeats, "batch_repeats": args.batch_repeats, "warmup": args.warmup,
                "tensorflow": tf.__version__,
            }
            rows.append(row)
            print(f"latency {row['latency_ms_median']:.2f} ms (p95 {row['latency_ms_p95']:.2f}), "
                  f"preprocessing {row['preprocess_ms']:.2f} ms (CLAHE {row['clahe_ms']:.2f}), "
                  f"throughput {row['throughput_img_s']:.1f} img/s")
            del model
            tf.keras.backend.clear_session()

    if not rows:
        print("No models benchmarked. Train them first (scripts 01-04) or use --untrained.")
        return

    df = pd.DataFrame(rows).round(4)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    table = df[["model", "params", "file_mb", "preprocess_ms", "clahe_ms", "latency_ms_median",
                "latency_ms_p95", "e2e_ms_median", "throughput_img_s"]].copy()
    table["params"] = table["params"].map(lambda v: f"{v / 1e6:.2f}M")
    table.columns = ["Model", "Params", "File MB", "Preproc ms", "CLAHE ms", "Latency ms",
                     "Latency p95", "End-to-end ms", f"Img/s (batch {args.batch_size})"]
    print(f"\n=== Inference benchmark: {device.upper()} ({device_name}) ===")
    if args.untrained:
        print("(UNTRAINED models: timings are valid for the architecture; file sizes are not the checkpoints')")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
