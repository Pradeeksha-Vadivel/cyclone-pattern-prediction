"""Evaluation metrics, reporting, and confusion-matrix plotting helpers."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)

from src.config import PLOTS_DIR, REPORTS_DIR
from src.utils import save_json, setup_logger

logger = setup_logger(__name__, log_file="evaluation.log")


def evaluate_classification(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    report_name: str = "classification_metrics.json",
    plot_name: str = "confusion_matrix.png",
) -> dict[str, float]:
    """Compute accuracy and macro F1, then save report and confusion matrix plot."""
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }

    report_path = REPORTS_DIR / report_name
    save_json(metrics, report_path)
    save_confusion_matrix_plot(y_true, y_pred, class_names, PLOTS_DIR / plot_name)
    logger.info("Classification metrics saved to %s: %s", report_path, metrics)
    return metrics


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    report_name: str = "intensity_metrics.json",
) -> dict[str, float]:
    """Compute MAE and RMSE for cyclone wind speed and central pressure predictions."""
    metrics = {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
    }
    report_path = REPORTS_DIR / report_name
    save_json(metrics, report_path)
    logger.info("Regression metrics saved to %s: %s", report_path, metrics)
    return metrics


def save_confusion_matrix_plot(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    output_path: Path,
) -> Path:
    """Render and save a confusion matrix figure to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(labels, labels=class_names, rotation=35, ha="right")
    ax.set_yticks(labels, labels=class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Tropical Cyclone Classification Confusion Matrix")

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
