"""Preprocessing module for normalizing landmark coordinate vectors.

This module cleans coordinate data and applies:
1. **Wrist Centering**: Subtracts the wrist coordinate (Landmark 0) from all joints,
   making coordinates translation-invariant.
2. **Scale Normalization**: Scales centered joints by the maximum distance from the
   wrist, bounding coordinates to [-1.0, 1.0] for distance invariance.
3. **Label Encoding**: Maps gesture strings to integer IDs.
4. **Train-Test Splits**: Splits coordinates for cross-validated fitting.
"""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    LANDMARKS_CSV_PATH,
    GESTURES,
    TEST_SIZE_FRACTION,
    RANDOM_STATE,
    LANDMARK_COUNT,
)
from src.utils import logger, generate_landmarks_dataset


def normalize_coordinates(row_coords: np.ndarray) -> np.ndarray:
    """Normalizes a single 63-dimensional coordinate array.

    Subtracts the wrist joint (landmark 0) to ensure translation invariance.
    Divides by the maximum distance to wrist to ensure scale/depth invariance.

    Args:
        row_coords: 1D array of 63 coordinates [x0, y0, z0, ..., x20, y20, z20].

    Returns:
        np.ndarray: Centered and scaled 63-dimensional coordinate array.
    """
    coords = row_coords.reshape(LANDMARK_COUNT, 3)
    
    # 1. Wrist Centering: Landmark 0 is the wrist
    wrist = coords[0].copy()
    centered_coords = coords - wrist

    # 2. Scale Normalization: Normalize by the maximum absolute coordinate value
    # to bound all relative coordinate locations inside the [-1.0, 1.0] box.
    max_val = np.max(np.abs(centered_coords))
    if max_val > 0:
        scaled_coords = centered_coords / max_val
    else:
        scaled_coords = centered_coords

    return scaled_coords.flatten()


def preprocess_landmarks(
    csv_path: str = str(LANDMARKS_CSV_PATH),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Loads CSV, standardizes landmark coordinates, encodes labels, and splits splits.

    Args:
        csv_path: Path to the landmarks.csv dataset.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
            X_train, X_test, y_train, y_test, label_mapping.
    """
    logger.info("Starting hand landmarks preprocessing...")

    # Ensure dataset is generated
    if not Path(csv_path).exists():
        logger.warning("Landmarks CSV not found. Triggering simulator...")
        generate_landmarks_dataset()

    df = pd.read_csv(csv_path)
    logger.info("Loaded landmarks CSV of shape: %s", df.shape)

    # 1. Extract coordinate columns (x_0 to z_20)
    coord_cols = []
    for joint_idx in range(LANDMARK_COUNT):
        coord_cols.extend([f"x_{joint_idx}", f"y_{joint_idx}", f"z_{joint_idx}"])
        
    X_raw = df[coord_cols].values
    y_labels = df["gesture"].values

    # 2. Normalize every sample row
    logger.info("Applying translation and scale normalization to all coordinates...")
    X_normalized = np.apply_along_axis(normalize_coordinates, 1, X_raw)

    # 3. Label Encoding
    label_mapping = {gesture: idx for idx, gesture in enumerate(GESTURES)}
    y_encoded = np.array([label_mapping[label] for label in y_labels])

    # 4. Train-Test Split
    logger.info("Performing %d/%d Train/Test split...", int((1 - TEST_SIZE_FRACTION)*100), int(TEST_SIZE_FRACTION*100))
    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized,
        y_encoded,
        test_size=TEST_SIZE_FRACTION,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    logger.info(
        "Preprocessing complete. Splits info: Train: %s | Test: %s",
        X_train.shape,
        X_test.shape,
    )
    return X_train, X_test, y_train, y_test, label_mapping


if __name__ == "__main__":
    # Configure root logging for direct execution
    import logging
    logging.basicConfig(level=logging.INFO)
    X_train, X_test, y_train, y_test, mapping = preprocess_landmarks()
    print("Label Mapping:", mapping)
