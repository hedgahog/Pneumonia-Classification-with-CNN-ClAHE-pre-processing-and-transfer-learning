"""Shared code for the chest X-ray pneumonia CNN project."""
import os

# Set before TensorFlow is imported anywhere, so they take effect.
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
# Scripts save figures to files instead of opening windows.
os.environ.setdefault("MPLBACKEND", "Agg")
