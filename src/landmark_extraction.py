"""MediaPipe landmark extraction wrapper for hand skeleton coordinate tracking.

This module processes raw images to locate hand landmarks and extracts
the 21 skeletal joints (x, y, z) into a unified 63-dimensional vector.
"""

from typing import Optional
import cv2
import numpy as np

# Try importing mediapipe; if not installed yet, we will log a warning.
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
except ImportError:
    mp = None
    mp_hands = None
    mp_drawing = None

from src.config import LANDMARK_COUNT, FEATURE_DIM
from src.utils import logger


def extract_landmarks_from_frame(image_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Uses MediaPipe Hands to detect a single hand and extract 21 3D landmarks.

    Skeletal coordinate landmarks are vastly superior to raw images because:
    1. **Noise Filtering**: MediaPipe abstracts away background clutter, clothes,
       skin tones, and room lighting, leaving only pure geometric structure.
    2. **Dimensionality Reduction**: Shrinks the feature space from thousands of
       pixels (e.g. 64x64x3 = 12,288 values) to just 63 joint coordinate values.
    3. **Efficiency**: Enables traditional models (SVM/RF) to execute predictions
       in under 1 millisecond, supporting real-time FPS on low-power devices.

    Args:
        image_rgb: Numpy array containing the image frame in RGB format.

    Returns:
        Optional[np.ndarray]: Flat array of 63 coordinates [x0, y0, z0, ...] if hand
                             is detected, else None.
    """
    if mp_hands is None:
        raise ImportError(
            "MediaPipe is not installed. Please run 'pip install -r requirements.txt' first."
        )

    # Configure MediaPipe Hands for static/single frame mode
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            flat_coords = []
            for lm in hand_landmarks.landmark:
                # lm contains relative coordinates normalized to [0.0, 1.0] by image width/height
                flat_coords.extend([lm.x, lm.y, lm.z])
                
            return np.array(flat_coords)

        return None


def get_mediapipe_solutions():
    """Retrieves MediaPipe solutions modules for drawing and overlays.

    Returns:
        Tuple: (mp_hands, mp_drawing) solutions objects.
    """
    if mp_hands is None or mp_drawing is None:
        raise ImportError("MediaPipe Solutions modules are not imported.")
    return mp_hands, mp_drawing
