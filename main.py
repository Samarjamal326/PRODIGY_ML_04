"""Master orchestration script for the hand gesture recognition pipeline.

This script coordinates directory setup, data simulation, preprocessing,
Random Forest vs. SVM model training and comparison, metrics evaluation,
and diagnostic plotting.
"""

import argparse
import sys
import joblib

from src.utils import logger, initialize_directories
from src.preprocess import preprocess_landmarks
from src.train import train_and_compare_classifiers
from src.evaluate import run_model_evaluation
from src.visualize import generate_all_gesture_plots


def execute_pipeline(stage: str = "all") -> None:
    """Orchestrates coordinate generation, model comparisons, evaluation, and visualization.

    Args:
        stage: Pipeline stage to run ('preprocess', 'train', 'evaluate',
               'visualize', 'all').
    """
    logger.info("Initializing PRODIGY_ML_04 hand gesture pipeline...")
    initialize_directories()

    try:
        if stage == "preprocess":
            logger.info("=========================================")
            logger.info("STAGE: PREPROCESSING LANDMARK DATASET")
            logger.info("=========================================")
            preprocess_landmarks()

        elif stage == "train":
            logger.info("=========================================")
            logger.info("STAGE: COMPARING & TRAINING CLASSIFIERS")
            logger.info("=========================================")
            train_and_compare_classifiers()

        elif stage == "all":
            logger.info("=========================================")
            logger.info("STAGE 1/3: DATA SIMULATION & MODEL SEARCH")
            logger.info("=========================================")
            # train_and_compare_classifiers automatically calls preprocessing/simulation
            pipeline, X_train, X_test, y_test, label_mapping, fit_scores = train_and_compare_classifiers()

            logger.info("=========================================")
            logger.info("STAGE 2/3: PERFORMANCE PROFILE EVALUATION")
            logger.info("=========================================")
            metrics, y_pred, y_proba = run_model_evaluation(pipeline, X_test, y_test)

            logger.info("=========================================")
            logger.info("STAGE 3/3: DIAGNOSTIC VISUALIZATION")
            logger.info("=========================================")
            generate_all_gesture_plots(pipeline, X_test, y_test, y_pred, label_mapping, fit_scores)

        elif stage in ("evaluate", "visualize"):
            # For standalone evaluation/visualization, we need to load the saved resources
            logger.info("Running standalone stage: %s", stage.upper())
            from src.config import MODEL_PATH

            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train the model first.")

            logger.info("Loading saved model pipeline: %s", MODEL_PATH)
            pipeline = joblib.load(MODEL_PATH)
            label_mapping = pipeline.label_mapping
            fit_scores = pipeline.classifier_scores

            # Load splits
            X_train, X_test, y_train, y_test, _ = preprocess_landmarks()

            # Evaluate
            metrics, y_pred, y_proba = run_model_evaluation(pipeline, X_test, y_test)

            if stage == "visualize":
                generate_all_gesture_plots(pipeline, X_test, y_test, y_pred, label_mapping, fit_scores)

        logger.info("=========================================")
        logger.info("PIPELINE STAGE '%s' EXECUTED SUCCESSFULLY", stage.upper())
        logger.info("=========================================")

    except Exception as e:
        logger.error("Pipeline failure in stage '%s': %s", stage, str(e), exc_info=True)
        sys.exit(1)


def main() -> None:
    """CLI parser for main.py orchestrator."""
    parser = argparse.ArgumentParser(
        description="PRODIGY_ML_04: Gesture Classification Pipeline Orchestrator"
    )
    parser.add_argument(
        "--stage",
        "-s",
        choices=["preprocess", "train", "evaluate", "visualize", "all"],
        default="all",
        help="Specify which stage of the gesture pipeline to execute (default: all)",
    )

    args = parser.parse_args()
    execute_pipeline(args.stage)


if __name__ == "__main__":
    main()
