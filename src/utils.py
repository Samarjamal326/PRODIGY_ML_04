"""Utility functions for logging, directories, and synthetic landmark generation.

This module provides logging configurations, creates folder structures, and contains
a simulator that generates 3D joint landmark coordinates for hand gestures.
"""

import logging
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from src.config import (
    DATASET_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    ASSETS_DIR,
    SCREENSHOTS_DIR,
    GESTURES,
    LANDMARKS_CSV_PATH,
    LANDMARK_COUNT,
)


def setup_logger(log_file: Optional[Path] = None) -> logging.Logger:
    """Sets up a dual console and file logger for pipeline tracing.

    Args:
        log_file: Path to the log file. If None, defaults to results/pipeline.log.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger("PRODIGY_ML_04")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file is None:
        log_file = RESULTS_DIR / "pipeline.log"

    log_file.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


logger = setup_logger()


def initialize_directories() -> None:
    """Creates all required folders in the repository structure if they do not exist."""
    directories = [
        DATASET_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        PLOTS_DIR,
        ASSETS_DIR,
        SCREENSHOTS_DIR,
        ASSETS_DIR / "demo",
        ASSETS_DIR / "gifs",
    ]
    for directory in directories:
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            logger.info("Created directory: %s", directory)


def simulate_hand_landmark(gesture: str, seed: int) -> np.ndarray:
    """Simulates 21 hand joints (x, y, z) based on gesture kinematics.

    Landmark indexes:
      0: Wrist
      1-4: Thumb
      5-8: Index finger
      9-12: Middle finger
      13-16: Ring finger
      17-20: Pinky finger

    Args:
        gesture: Label string ('Fist', 'Open Palm', 'Thumbs Up', 'Peace', 'OK').
        seed: Random seed for introducing variations.

    Returns:
        np.ndarray: Flattened array of 63 coordinates (21 landmarks * 3 axes).
    """
    rng = np.random.default_rng(seed)
    
    # 1. Base knuckles layout relative to wrist at (0, 0, 0)
    wrist = np.array([0.0, 0.0, 0.0])
    
    # Knuckle base coordinates: [x, y, z]
    knuckles = {
        "thumb": np.array([0.15, 0.08, -0.02]),
        "index": np.array([0.08, 0.20, -0.01]),
        "middle": np.array([0.0, 0.22, 0.0]),
        "ring": np.array([-0.08, 0.20, -0.01]),
        "pinky": np.array([-0.15, 0.17, -0.02]),
    }

    landmarks = [wrist]

    def extend_finger(base_pt: np.ndarray, x_dir: float, y_dir: float) -> list:
        # Extend finger outwards
        joints = []
        curr = base_pt.copy()
        for i in range(3):
            # Advance coordinates outward
            curr += np.array([x_dir * 0.06, y_dir * 0.08, rng.uniform(-0.01, 0.01)])
            joints.append(curr.copy())
        return joints

    def fold_finger(base_pt: np.ndarray, x_dir: float, y_dir: float) -> list:
        # Curl finger back in towards palm
        joints = []
        curr = base_pt.copy()
        # Finger bends backward or loops down
        curr += np.array([x_dir * 0.02, y_dir * 0.04, rng.uniform(-0.01, 0.01)])
        joints.append(curr.copy())
        curr += np.array([-x_dir * 0.02, -y_dir * 0.04, rng.uniform(-0.02, 0.02)])
        joints.append(curr.copy())
        curr += np.array([-x_dir * 0.04, -y_dir * 0.05, rng.uniform(-0.02, 0.02)])
        joints.append(curr.copy())
        return joints

    # Assemble landmarks based on class rules
    if gesture == "Open Palm":
        # All extended
        # Thumb base + 3 joints
        landmarks.extend([knuckles["thumb"]])
        landmarks.extend(extend_finger(knuckles["thumb"], 0.6, 0.4))
        # Index
        landmarks.extend([knuckles["index"]])
        landmarks.extend(extend_finger(knuckles["index"], 0.1, 0.9))
        # Middle
        landmarks.extend([knuckles["middle"]])
        landmarks.extend(extend_finger(knuckles["middle"], 0.0, 1.0))
        # Ring
        landmarks.extend([knuckles["ring"]])
        landmarks.extend(extend_finger(knuckles["ring"], -0.1, 0.9))
        # Pinky
        landmarks.extend([knuckles["pinky"]])
        landmarks.extend(extend_finger(knuckles["pinky"], -0.4, 0.8))

    elif gesture == "Fist":
        # All folded
        # Thumb base + 3 joints folded across palm
        landmarks.extend([knuckles["thumb"]])
        landmarks.extend(fold_finger(knuckles["thumb"], -0.5, 0.2))
        # Index
        landmarks.extend([knuckles["index"]])
        landmarks.extend(fold_finger(knuckles["index"], 0.0, 0.5))
        # Middle
        landmarks.extend([knuckles["middle"]])
        landmarks.extend(fold_finger(knuckles["middle"], 0.0, 0.5))
        # Ring
        landmarks.extend([knuckles["ring"]])
        landmarks.extend(fold_finger(knuckles["ring"], 0.0, 0.5))
        # Pinky
        landmarks.extend([knuckles["pinky"]])
        landmarks.extend(fold_finger(knuckles["pinky"], 0.0, 0.5))

    elif gesture == "Thumbs Up":
        # Thumb extended upwards; other fingers folded into fist
        landmarks.extend([knuckles["thumb"]])
        landmarks.extend(extend_finger(knuckles["thumb"], 0.1, 0.95)) # Thumb points straight up
        # Index, Middle, Ring, Pinky folded
        landmarks.extend([knuckles["index"]])
        landmarks.extend(fold_finger(knuckles["index"], -0.3, -0.4))
        landmarks.extend([knuckles["middle"]])
        landmarks.extend(fold_finger(knuckles["middle"], -0.3, -0.4))
        landmarks.extend([knuckles["ring"]])
        landmarks.extend(fold_finger(knuckles["ring"], -0.3, -0.4))
        landmarks.extend([knuckles["pinky"]])
        landmarks.extend(fold_finger(knuckles["pinky"], -0.3, -0.4))

    elif gesture == "Peace":
        # Index and Middle extended; Thumb, Ring, Pinky folded
        landmarks.extend([knuckles["thumb"]])
        landmarks.extend(fold_finger(knuckles["thumb"], -0.4, 0.2))
        # Index extended
        landmarks.extend([knuckles["index"]])
        landmarks.extend(extend_finger(knuckles["index"], 0.2, 0.95)) # Angled slightly left
        # Middle extended
        landmarks.extend([knuckles["middle"]])
        landmarks.extend(extend_finger(knuckles["middle"], -0.2, 0.95)) # Angled slightly right
        # Ring and Pinky folded
        landmarks.extend([knuckles["ring"]])
        landmarks.extend(fold_finger(knuckles["ring"], 0.0, 0.5))
        landmarks.extend([knuckles["pinky"]])
        landmarks.extend(fold_finger(knuckles["pinky"], 0.0, 0.5))

    elif gesture == "OK":
        # Index tip (8) and Thumb tip (4) touch; Middle, Ring, Pinky extended
        # Create coordinates where tips meet in space
        touch_point = np.array([0.12, 0.15, 0.0])
        
        # Thumb (Landmarks 1, 2, 3, 4)
        t_base = knuckles["thumb"]
        t_1 = t_base + np.array([0.04, 0.03, 0.0])
        t_2 = t_1 + np.array([0.04, 0.02, 0.0])
        t_3 = touch_point.copy() # tip touches index tip
        landmarks.extend([t_base, t_1, t_2, t_3])
        
        # Index (Landmarks 5, 6, 7, 8)
        i_base = knuckles["index"]
        i_1 = i_base + np.array([0.02, -0.02, 0.0])
        i_2 = i_1 + np.array([0.02, -0.03, 0.0])
        i_3 = touch_point.copy() # tip touches thumb tip
        landmarks.extend([i_base, i_1, i_2, i_3])
        
        # Middle, Ring, Pinky extended
        landmarks.extend([knuckles["middle"]])
        landmarks.extend(extend_finger(knuckles["middle"], 0.0, 1.0))
        landmarks.extend([knuckles["ring"]])
        landmarks.extend(extend_finger(knuckles["ring"], -0.15, 0.9))
        landmarks.extend([knuckles["pinky"]])
        landmarks.extend(extend_finger(knuckles["pinky"], -0.4, 0.8))

    # Convert to NumPy array
    coords = np.array(landmarks)
    
    # 2. Add random coordinates jitter/noise to simulate human hand variations
    noise = rng.normal(0, 0.015, coords.shape)
    coords += noise

    # Ensure wrist remains at the origin (0, 0, 0)
    coords[0] = [0.0, 0.0, 0.0]

    return coords.flatten()


def generate_landmarks_dataset(samples_per_class: int = 500) -> None:
    """Compiles the simulated landmarks dataset and writes it to a local CSV.

    Args:
        samples_per_class: Number of samples to generate per gesture class.
    """
    initialize_directories()

    if LANDMARKS_CSV_PATH.exists():
        logger.info("Landmarks dataset already exists at: %s", LANDMARKS_CSV_PATH)
        return

    logger.info(
        "Generating geometric hand landmark coordinate dataset (%d samples/class)...",
        samples_per_class,
    )
    
    data_records = []
    
    for gesture in GESTURES:
        for i in range(samples_per_class):
            flat_coords = simulate_hand_landmark(gesture, seed=10000 + GESTURES.index(gesture) * 1000 + i)
            
            # Map flat coordinates to columns dictionary
            record = {}
            for joint_idx in range(LANDMARK_COUNT):
                record[f"x_{joint_idx}"] = flat_coords[joint_idx * 3]
                record[f"y_{joint_idx}"] = flat_coords[joint_idx * 3 + 1]
                record[f"z_{joint_idx}"] = flat_coords[joint_idx * 3 + 2]
            
            record["gesture"] = gesture
            data_records.append(record)

    df = pd.DataFrame(data_records)
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    df.to_csv(LANDMARKS_CSV_PATH, index=False)
    logger.info("Saved simulated landmarks dataset to: %s", LANDMARKS_CSV_PATH)


if __name__ == "__main__":
    # Configure root logging for direct execution
    import logging
    logging.basicConfig(level=logging.INFO)
    generate_landmarks_dataset()
