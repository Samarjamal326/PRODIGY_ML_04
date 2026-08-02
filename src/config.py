"""Configuration module for the Hand Gesture Recognition pipeline.

This module defines directory paths, file locations, target gesture classes,
and search parameters for training both Random Forest and Support Vector Machine models.
"""

from pathlib import Path
from typing import List

# Base directory: points to the root of the PRODIGY_ML_04 repository
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Core subdirectories
DATASET_DIR: Path = BASE_DIR / "dataset"
MODELS_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"
PLOTS_DIR: Path = RESULTS_DIR / "plots"
ASSETS_DIR: Path = BASE_DIR / "assets"
SCREENSHOTS_DIR: Path = ASSETS_DIR / "screenshots"

# File paths
MODEL_PATH: Path = MODELS_DIR / "gesture_classifier.pkl"
METRICS_PATH: Path = RESULTS_DIR / "metrics.txt"
REPORT_PATH: Path = RESULTS_DIR / "classification_report.txt"
LANDMARKS_CSV_PATH: Path = DATASET_DIR / "landmarks.csv"

# Target hand gesture classes
GESTURES: List[str] = ["Fist", "Open Palm", "Thumbs Up", "Peace", "OK"]

# MediaPipe Hand landmarks configuration
LANDMARK_COUNT: int = 21
FEATURE_DIM: int = 63 # 21 landmarks * 3 dimensions (x, y, z)

# Training configurations
RANDOM_STATE: int = 42
TEST_SIZE_FRACTION: float = 0.2

# Hyperparameter search grids
RF_PARAM_GRID = {
    "rf__n_estimators": [50, 100, 150],
    "rf__max_depth": [5, 10, None],
    "rf__min_samples_split": [2, 5]
}

SVM_PARAM_GRID = {
    "svm__C": [0.1, 1.0, 10.0],
    "svm__kernel": ["linear", "rbf"],
    "svm__gamma": ["scale", "auto"]
}
