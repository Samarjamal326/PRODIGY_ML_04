"""Training module for fitting and comparing Random Forest and SVM classifiers.

This module loads preprocessed coordinates splits, performs grid searches for
both classifiers, compares cross-validation scores, serializes the best-performing
pipeline, and stores class labels dynamically on the model object.
"""

from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    MODEL_PATH,
    RANDOM_STATE,
    RF_PARAM_GRID,
    SVM_PARAM_GRID,
    GESTURES,
)
from src.utils import logger, initialize_directories
from src.preprocess import preprocess_landmarks


def train_and_compare_classifiers(
    model_path: Path = MODEL_PATH,
) -> Tuple[Pipeline, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, float]]:
    """Loads preprocessed data, tunes Random Forest & SVM, saves the best model.

    Args:
        model_path: Destination path to serialize the best classifier pipeline.

    Returns:
        Tuple:
            - Best Pipeline object.
            - X_test array.
            - y_test array.
            - label_mapping dictionary.
            - Fit scores dictionary (for visualization comparisons).
    """
    logger.info("Initializing gesture classifier training pipeline...")
    initialize_directories()

    # 1. Load preprocessed coordinates
    X_train, X_test, y_train, y_test, label_mapping = preprocess_landmarks()

    # 2. Train Random Forest Grid Search
    logger.info("Starting Random Forest hyperparameter tuning...")
    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE))
    ])
    
    rf_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=RF_PARAM_GRID,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0
    )
    rf_search.fit(X_train, y_train)
    rf_best_score = rf_search.best_score_
    logger.info("  - Random Forest Best CV Accuracy: %.4f", rf_best_score)
    logger.info("  - Best parameters: %s", rf_search.best_params_)

    # 3. Train Support Vector Machine Grid Search
    logger.info("Starting SVM hyperparameter tuning...")
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(probability=True, random_state=RANDOM_STATE))
    ])
    
    svm_search = GridSearchCV(
        estimator=svm_pipeline,
        param_grid=SVM_PARAM_GRID,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0
    )
    svm_search.fit(X_train, y_train)
    svm_best_score = svm_search.best_score_
    logger.info("  - SVM Best CV Accuracy          : %.4f", svm_best_score)
    logger.info("  - Best parameters: %s", svm_search.best_params_)

    # 4. Compare and select the best model
    fit_scores = {
        "Random Forest": rf_best_score,
        "SVM": svm_best_score
    }

    if rf_best_score >= svm_best_score:
        logger.info("Selected Classifier: Random Forest (Accuracy: %.4f)", rf_best_score)
        best_pipeline = rf_search.best_estimator_
    else:
        logger.info("Selected Classifier: SVM (Accuracy: %.4f)", svm_best_score)
        best_pipeline = svm_search.best_estimator_

    # Attach label mapping directly to the Pipeline object for self-contained inference
    # This stores class configurations on the pickle asset, preventing config misalignment!
    best_pipeline.label_mapping = label_mapping
    best_pipeline.gestures = GESTURES
    best_pipeline.classifier_scores = fit_scores

    # Save to disk
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)
    logger.info("Unified gesture classifier model successfully saved to: %s", model_path)

    return best_pipeline, X_train, X_test, y_test, label_mapping, fit_scores


if __name__ == "__main__":
    # Configure root logging for direct execution
    import logging
    logging.basicConfig(level=logging.INFO)
    train_and_compare_classifiers()
