"""Static image inference module for classifying hand gestures.

This script processes a target image file, detects skeletal hand joints via
MediaPipe, standardizes the joints (translation & scale normalized), predicts the
gesture and confidence, and exports a visual overlay display.
"""

import argparse
import sys
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import MODEL_PATH, ASSETS_DIR
from src.landmark_extraction import extract_landmarks_from_frame, get_mediapipe_solutions
from src.preprocess import normalize_coordinates
from src.utils import logger, initialize_directories


def run_image_prediction(
    image_path: Path, pipeline: Pipeline, output_dir: Path = ASSETS_DIR / "demo"
) -> None:
    """Classifies the gesture in a static image and exports the annotated overlay.

    Args:
        image_path: Path to the target image file.
        pipeline: Trained Pipeline object.
        output_dir: Folder to save the output visual classification.
    """
    initialize_directories()

    # 1. Read image
    logger.info("Reading image from: %s", image_path)
    bgr_img = cv2.imread(str(image_path))
    if bgr_img is None:
        print(f"Error: Failed to read image (file may be corrupted or missing): {image_path}", file=sys.stderr)
        sys.exit(1)

    # Convert to RGB for MediaPipe
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    # 2. Extract Landmarks using MediaPipe
    logger.info("Detecting hand joints using MediaPipe...")
    raw_landmarks = extract_landmarks_from_frame(rgb_img)

    if raw_landmarks is None:
        print("\n" + "=" * 60)
        print("INFERENCE WARNING: No hand detected in the image.")
        print("=" * 60)
        print("  * Note: MediaPipe Hands requires realistic visual hands to extract joints.")
        print("  * If you tested this on a synthetic shapes JPEG, MediaPipe will ignore it.")
        print("  * Please pass a real photo of a hand making a gesture.")
        print("=" * 60 + "\n")
        return

    # 3. Preprocess and normalize coordinates
    normalized_coords = normalize_coordinates(raw_landmarks)
    features = normalized_coords.reshape(1, -1)

    # 4. Predict
    class_id = int(pipeline.predict(features)[0])
    probabilities = pipeline.predict_proba(features)[0]

    gestures = getattr(pipeline, "gestures", GESTURES_FALLBACK := ["Fist", "Open Palm", "Thumbs Up", "Peace", "OK"])
    gesture_name = gestures[class_id]
    confidence = float(probabilities[class_id])

    # 5. Render overlays
    mp_hands, mp_drawing = get_mediapipe_solutions()
    
    # Re-extract coordinates to overlay them
    # Set static mode to process once
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        results = hands.process(rgb_img)
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                # Draw skeleton connections
                mp_drawing.draw_landmarks(
                    bgr_img,
                    hand_lms,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2), # green joints
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2) # blue bones
                )

    # Add text overlay box
    overlay_text = f"Pred: {gesture_name.upper()} ({confidence*100:.1f}%)"
    cv2.putText(
        bgr_img,
        overlay_text,
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0), # Green text
        2,
        cv2.LINE_AA
    )

    # Save output display image
    output_path = output_dir / f"prediction_{image_path.name}"
    cv2.imwrite(str(output_path), bgr_img)

    print("\n" + "=" * 60)
    print("HAND GESTURE CLASSIFICATION RESULTS")
    print("=" * 60)
    print(f"  Target Image     : {image_path.name}")
    print(f"  Predicted Gesture: {gesture_name.upper()}")
    print(f"  Confidence Score : {confidence*100:.2f}%")
    print(f"  Overlay Export   : {output_path.name}")
    print("=" * 60 + "\n")


def main() -> None:
    """CLI wrapper for predict.py."""
    parser = argparse.ArgumentParser(
        description="PRODIGY_ML_04: Hand Gesture Static Image Predictor"
    )
    parser.add_argument(
        "--image",
        "-i",
        type=str,
        required=True,
        help="Path to the hand image file (e.g. hand.jpg)",
    )

    args = parser.parse_args()
    image_path = Path(args.image)

    if not image_path.exists():
        print(f"Error: Target image file does not exist: {image_path}", file=sys.stderr)
        sys.exit(1)

    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained gesture model not found at {MODEL_PATH}. Run main.py first to train."
            )

        logger.info("Loading trained gesture model...")
        pipeline = joblib.load(MODEL_PATH)
        run_image_prediction(image_path, pipeline)

    except FileNotFoundError as fnf_err:
        print(f"Error: {fnf_err}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"An unexpected error occurred during prediction: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
