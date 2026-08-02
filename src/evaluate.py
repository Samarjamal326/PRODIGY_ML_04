"""Evaluation module for calculating hand gesture classifier statistics.

This module computes performance scores (Accuracy, Precision, Recall, F1)
for the selected gesture classifier, extracts model cross-validation comparison histories,
and writes comprehensive diagnostic report files.
"""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline

from src.config import METRICS_PATH, REPORT_PATH, GESTURES
from src.utils import logger, initialize_directories


def run_model_evaluation(
    pipeline: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    metrics_path: Path = METRICS_PATH,
    report_path: Path = REPORT_PATH,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluates the fitted Pipeline on test splits and saves metric reports.

    Args:
        pipeline: Serialized unified Pipeline object.
        X_test: 2D array of scaled, wrist-centered coordinates.
        y_test: 1D array of true labels.
        metrics_path: Output destination for metrics.txt summary.
        report_path: Output destination for classification_report.txt details.

    Returns:
        Tuple:
            - Dict containing metrics.
            - 1D array of predicted class IDs.
            - 2D array of predicted class probabilities.
    """
    logger.info("Evaluating gesture classification pipeline...")
    initialize_directories()

    # 1. Run predictions
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    # 2. Calculate performance scores
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    conf_mat = confusion_matrix(y_test, y_pred)
    class_rep = classification_report(y_test, y_pred, target_names=GESTURES)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }

    logger.info("=== Gesture Classifier Performance ===")
    logger.info("  - Accuracy  : %.4f", accuracy)
    logger.info("  - Precision : %.4f", precision)
    logger.info("  - Recall    : %.4f", recall)
    logger.info("  - F1 Score  : %.4f", f1)

    # Retrieve classifier CV comparison from model metadata
    cv_scores = getattr(pipeline, "classifier_scores", {"Random Forest": 0.0, "SVM": 0.0})

    # 3. Write metrics.txt report
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("===================================================\n")
        f.write("HAND GESTURE RECOGNITION - CLASSIFIER METRICS REPORT\n")
        f.write("===================================================\n")
        f.write(f"Active Pipeline Steps: {', '.join(pipeline.named_steps.keys())}\n")
        f.write(f"Classifier Algorithm : {pipeline.steps[-1][1].__class__.__name__}\n")
        f.write(f"Feature Space        : 63 Dimensions (Wrist-Centered Landmarks)\n")
        f.write(f"Gesture Classes      : {', '.join(GESTURES)}\n")
        f.write("---------------------------------------------------\n")
        f.write("Model Performance Summary:\n")
        f.write(f"  - Accuracy         : {accuracy:.4f}\n")
        f.write(f"  - Precision (Wtd)  : {precision:.4f}\n")
        f.write(f"  - Recall (Wtd)     : {recall:.4f}\n")
        f.write(f"  - F1 Score (Wtd)   : {f1:.4f}\n")
        f.write("---------------------------------------------------\n")
        f.write("Algorithm GridSearchCV Comparison (Cross-Validation Accuracy):\n")
        for model_name, cv_score in cv_scores.items():
            f.write(f"  - {model_name:<15}: {cv_score:.4f}\n")
        
        # Add visual separator matching chosen algorithm
        winner = max(cv_scores, key=cv_scores.get)
        f.write(f"  * Selected Winner  : {winner} (Best CV Accuracy)\n")
        f.write("---------------------------------------------------\n")
        f.write("Confusion Matrix:\n")
        f.write("           " + "".join([f"{g:<12}" for g in GESTURES]) + "\n")
        for idx, row in enumerate(conf_mat):
            f.write(f"{GESTURES[idx]:<10} " + "".join([f"{val:<12d}" for val in row]) + "\n")
        f.write("===================================================\n")

    # 4. Write classification_report.txt
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("===================================================\n")
        f.write("DETAILED GESTURE CLASSIFICATION REPORT\n")
        f.write("===================================================\n")
        f.write(class_rep)
        f.write("===================================================\n")

    logger.info("Evaluation reports exported successfully to %s and %s.", metrics_path, report_path)
    return metrics, y_pred, y_proba
