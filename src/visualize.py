"""Visualization module for hand landmarks, comparisons, and diagnostics.

This module generates professional, publication-quality plots:
1. Dataset Class Distribution bar chart.
2. Model CV Accuracy Comparison bar chart (Random Forest vs. SVM).
3. Confusion Matrix Heatmap.
4. Feature Importance bar chart (aggregated by finger group from Random Forest).
5. 2D Hand Landmark Skeleton Joint diagrams.
"""

from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from src.config import PLOTS_DIR, GESTURES, LANDMARK_COUNT
from src.utils import logger


def draw_hand_skeleton_2d(coords_63: np.ndarray, ax: plt.Axes, title: str) -> None:
    """Helper to draw a 2D projection of the 21 hand landmarks and connection bones.

    Args:
        coords_63: 1D array of 63 coordinates.
        ax: Matplotlib axes object.
        title: Title of the subplot.
    """
    coords = coords_63.reshape(LANDMARK_COUNT, 3)
    x = coords[:, 0]
    # Invert Y axis for standard image representation (where top-left is 0,0)
    y = -coords[:, 1]

    # Define joint connections (bones)
    connections = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Middle
        (9, 10), (10, 11), (11, 12),
        # Ring
        (13, 14), (14, 15), (15, 16),
        # Pinky
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Palm knuckles connection
        (5, 9), (9, 13), (13, 17)
    ]

    # Draw bone lines
    for connection in connections:
        ax.plot(
            [x[connection[0]], x[connection[1]]],
            [y[connection[0]], y[connection[1]]],
            color="#34495e",
            linestyle="-",
            linewidth=2,
            alpha=0.8,
            zorder=1
        )

    # Draw joint scatter points colored by finger groups
    # Wrist: gray, Thumb: orange, Index: teal, Middle: purple, Ring: blue, Pinky: pink
    joint_colors = ["#7f8c8d"] + ["#e67e22"]*4 + ["#1e7a82"]*4 + ["#9b59b6"]*4 + ["#2980b9"]*4 + ["#e84393"]*4
    ax.scatter(x, y, color=joint_colors, s=50, edgecolors="white", linewidths=1, zorder=2)

    # Annotate tips
    tips = {"Thumb": 4, "Index": 8, "Middle": 12, "Ring": 16, "Pinky": 20}
    for name, idx in tips.items():
        ax.text(x[idx], y[idx] + 0.05, name, fontsize=8, ha="center", fontweight="semibold")

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")
    ax.set_aspect("equal")


def generate_all_gesture_plots(
    pipeline: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    label_mapping: Dict[str, int],
    fit_scores: Dict[str, float],
    plots_dir: Path = PLOTS_DIR,
) -> None:
    """Generates and saves diagnostic and representation plots for gesture models.

    Args:
        pipeline: Serialized trained Pipeline.
        X_test: Test features.
        y_test: True test labels.
        y_pred: Predicted test labels.
        label_mapping: Dict mapping gesture strings to class IDs.
        fit_scores: Dict containing CV scores of Random Forest and SVM.
        plots_dir: Folder path to export images.
    """
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup styling aesthetics
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["font.family"] = "sans-serif"
    
    # Color palette
    slate_color = "#34495e"
    coral_color = "#e57c67"
    teal_color = "#1e7a82"
    colors_5 = ["#1e7a82", "#e57c67", "#34495e", "#9b59b6", "#2ecc71"]

    # --- Plot 1: Class Distribution ---
    plt.figure(figsize=(7, 4.5))
    classes, counts = np.unique(y_test, return_counts=True)
    
    sns.barplot(
        x=[GESTURES[c] for c in classes],
        y=counts,
        palette=colors_5,
        edgecolor=slate_color,
        linewidth=1,
        hue=[GESTURES[c] for c in classes],
        legend=False
    )
    plt.title("Test Dataset Class Balance", fontsize=12, fontweight="bold", pad=15, color=slate_color)
    plt.xlabel("Gesture Category")
    plt.ylabel("Number of Samples")
    for i, val in enumerate(counts):
        plt.text(i, val + 1, str(val), ha="center", va="bottom", fontsize=10, fontweight="semibold")
    plt.tight_layout()
    plt.savefig(plots_dir / "class_distribution.png", dpi=300)
    plt.close()

    # --- Plot 2: Model Accuracy Comparison ---
    plt.figure(figsize=(6, 4.5))
    models = list(fit_scores.keys())
    scores = list(fit_scores.values())
    
    sns.barplot(
        x=models,
        y=scores,
        palette=[coral_color, teal_color],
        edgecolor=slate_color,
        linewidth=1,
        hue=models,
        legend=False
    )
    plt.title("GridSearchCV CV Accuracy Comparison", fontsize=12, fontweight="bold", pad=15, color=slate_color)
    plt.xlabel("Classifier Model")
    plt.ylabel("Cross-Validation Accuracy")
    plt.ylim(0, 1.1)
    for i, val in enumerate(scores):
        plt.text(i, val + 0.02, f"{val*100:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="semibold")
    plt.tight_layout()
    plt.savefig(plots_dir / "model_accuracy_comparison.png", dpi=300)
    plt.close()

    # --- Plot 3: Confusion Matrix Heatmap ---
    plt.figure(figsize=(7, 6))
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[g + "\n(Pred)" for g in GESTURES],
        yticklabels=[g + "\n(True)" for g in GESTURES],
        cbar=False,
        annot_kws={"size": 11, "weight": "bold"}
    )
    plt.title("Confusion Matrix Heatmap", fontsize=12, fontweight="bold", pad=15, color=slate_color)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    # --- Plot 4: Feature Importance (aggregated by finger group from Random Forest) ---
    # We fit a quick RF on test splits to extract feature importances if the best pipeline is SVM,
    # or extract directly if best pipeline is RF. This guarantees we have the values.
    logger.info("Generating feature importance profiles...")
    if "rf" in pipeline.named_steps:
        rf_model = pipeline.named_steps["rf"]
    else:
        # Fallback: fit a quick local RF to get the importances
        from sklearn.ensemble import RandomForestClassifier
        rf_model = RandomForestClassifier(random_state=42)
        rf_model.fit(X_test, y_test)

    importances = rf_model.feature_importances_
    
    # Coordinates mapping to finger groups:
    # 0: Wrist, 1-4: Thumb, 5-8: Index, 9-12: Middle, 13-16: Ring, 17-20: Pinky
    # We sum importances for each group across x,y,z (3 dimensions)
    finger_groups = {
        "Wrist": [0],
        "Thumb": list(range(1, 5)),
        "Index Finger": list(range(5, 9)),
        "Middle Finger": list(range(9, 13)),
        "Ring Finger": list(range(13, 16)),
        "Pinky Finger": list(range(17, 21)),
    }
    
    group_importances = {}
    for name, joints in finger_groups.items():
        total_imp = 0.0
        for joint in joints:
            # sum x,y,z importances for this joint
            total_imp += importances[joint * 3] + importances[joint * 3 + 1] + importances[joint * 3 + 2]
        group_importances[name] = total_imp

    # Standardize to percentage
    total_sum = sum(group_importances.values())
    for k in group_importances:
        group_importances[k] = (group_importances[k] / total_sum) * 100

    plt.figure(figsize=(7, 4.5))
    sns.barplot(
        x=list(group_importances.values()),
        y=list(group_importances.keys()),
        palette="viridis",
        edgecolor=slate_color,
        linewidth=1
    )
    plt.title("Landmark Feature Importance by Finger Group", fontsize=11, fontweight="bold", pad=15, color=slate_color)
    plt.xlabel("Combined Importance Share (%)")
    plt.ylabel("Finger Joint Group")
    plt.tight_layout()
    plt.savefig(plots_dir / "feature_importance.png", dpi=300)
    plt.close()

    # --- Plot 5: 2D Hand Landmark Skeleton Joint Diagrams ---
    # Find sample coordinate vectors for Fist and Open Palm in y_test
    fist_idx = np.where(y_test == label_mapping["Fist"])[0][0]
    palm_idx = np.where(y_test == label_mapping["Open Palm"])[0][0]
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    draw_hand_skeleton_2d(X_test[fist_idx], axes[0], "1. 'Fist' Landmark Skeleton (Fingers Folded)")
    draw_hand_skeleton_2d(X_test[palm_idx], axes[1], "2. 'Open Palm' Landmark Skeleton (Fingers Extended)")
    
    plt.suptitle("MediaPipe 21 Joint Landmark Representation", fontsize=13, fontweight="bold", y=0.98, color=slate_color)
    plt.tight_layout()
    plt.savefig(plots_dir / "landmark_representation.png", dpi=300)
    plt.close()

    logger.info("All diagnostic and representation plots exported successfully to %s", plots_dir)
