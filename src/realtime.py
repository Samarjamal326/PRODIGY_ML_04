"""Real-time webcam hand gesture recognition module.

This script captures frames from the default webcam, runs MediaPipe Hand tracking,
extracts joint coordinates, normalizes them, and predicts the hand gesture
in real-time, displaying coordinates, bounding boxes, FPS, and confidence.
"""

import sys
import time
import cv2
import joblib
import numpy as np

from src.config import MODEL_PATH, LANDMARK_COUNT
from src.landmark_extraction import get_mediapipe_solutions
from src.preprocess import normalize_coordinates
from src.utils import logger


def run_realtime_webcam() -> None:
    """Launches webcam feed and runs live gesture classification."""
    if not MODEL_PATH.exists():
        logger.error("Trained model not found at %s. Please train the model first.", MODEL_PATH)
        print("Error: Model file not found. Run main.py first to train.", file=sys.stderr)
        sys.exit(1)

    logger.info("Loading trained gesture classification model...")
    pipeline = joblib.load(MODEL_PATH)
    gestures = getattr(pipeline, "gestures", ["Fist", "Open Palm", "Thumbs Up", "Peace", "OK"])

    # Initialize MediaPipe Solutions
    try:
        mp_hands, mp_drawing = get_mediapipe_solutions()
    except ImportError as e:
        logger.error("MediaPipe imports failed: %s", str(e))
        sys.exit(1)

    logger.info("Accessing default webcam camera (index 0)...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        logger.error("Failed to open webcam. Ensure it is connected and not in use.")
        print("\n" + "=" * 60)
        print("WEBCAM INITIALIZATION ERROR")
        print("=" * 60)
        print("  - Webcam device index 0 could not be opened.")
        print("  - Ensure your camera is plugged in and permissions are allowed.")
        print("  - Try running in an interactive terminal on your computer.")
        print("=" * 60 + "\n")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("LIVE WEBCAM GESTURE RECOGNITION ACTIVE")
    print("=" * 60)
    print("  - Show your hand in front of the camera.")
    print("  - Recognized Gestures: Fist, Open Palm, Thumbs Up, Peace, OK")
    print("  - PRESS 'Q' TO QUIT LIVE FEED WINDOW.")
    print("=" * 60 + "\n")

    # Configure MediaPipe Hands for live tracking (static_image_mode=False)
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:
        
        # FPS calculations variables
        prev_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logger.warning("Empty frame received from webcam. Skipping...")
                continue

            # 1. Mirror the frame horizontally for intuitive interaction
            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 2. Process frame with MediaPipe Hands
            results = hands.process(rgb_frame)

            # If hands are detected
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw structural skeleton overlays
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2), # green joints
                        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2) # blue bones
                    )

                    # Extract landmark coordinate arrays
                    coords = []
                    x_pixel_coords = []
                    y_pixel_coords = []
                    
                    for lm in hand_landmarks.landmark:
                        coords.extend([lm.x, lm.y, lm.z])
                        # Denormalize to pixel locations for bounding box drawing
                        x_pixel_coords.append(int(lm.x * width))
                        y_pixel_coords.append(int(lm.y * height))

                    # 3. Calculate hand bounding box coordinates
                    x_min, x_max = min(x_pixel_coords), max(x_pixel_coords)
                    y_min, y_max = min(y_pixel_coords), max(y_pixel_coords)
                    
                    # Pad bounding box slightly
                    x_min = max(0, x_min - 20)
                    y_min = max(0, y_min - 20)
                    x_max = min(width, x_max + 20)
                    y_max = min(height, y_max + 20)

                    # Draw green bounding box rectangle
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                    # 4. Normalize landmarks and predict
                    normalized_coords = normalize_coordinates(np.array(coords))
                    features = normalized_coords.reshape(1, -1)

                    class_id = int(pipeline.predict(features)[0])
                    probabilities = pipeline.predict_proba(features)[0]

                    gesture_name = gestures[class_id]
                    confidence = float(probabilities[class_id])

                    # 5. Overlay predicted category text on top of the bounding box
                    label_text = f"{gesture_name} ({confidence*100:.1f}%)"
                    
                    # Ensure text is not drawn off-screen
                    text_y = y_min - 15 if y_min - 15 > 20 else y_min + 25
                    cv2.putText(
                        frame,
                        label_text,
                        (x_min, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0), # Green text
                        2,
                        cv2.LINE_AA
                    )

            # 6. Calculate and display FPS (Frames Per Second)
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time

            # Draw FPS overlay
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (width - 150, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0), # Yellow-cyan text
                2,
                cv2.LINE_AA
            )

            # Draw exit help instruction
            cv2.putText(
                frame,
                "Press 'Q' to Exit",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255), # Red text
                2,
                cv2.LINE_AA
            )

            # 7. Render frame in graphical window
            cv2.imshow("Hand Gesture Recognition - PRODIGY_ML_04", frame)

            # Check if user presses 'q' or 'Q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("User requested exit from live webcam view.")
                break

        # Cleanup video stream
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Camera capture stream closed successfully.")


if __name__ == "__main__":
    run_realtime_webcam()
