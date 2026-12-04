"""Cyclone pattern and intensity category classification module.

Loads the pre-trained `models/best_model.joblib` (Random Forest) and
`models/target_label_encoder.joblib` without retraining or modifying them,
predicts `USA_SSHS` intensity categories on `data/processed/cyclone_feature_selected.csv`,
evaluates classification metrics across all 10 `USA_SSHS` classes (both on the
unseen holdout test split and across the full dataset), generates distribution
and per-class metric plots in `outputs/plots/`, and saves the classification
results CSV and JSON metrics report in `outputs/reports/`.

Run from the project root:
    python src/cyclone_classification.py
or:
    python -m src.cyclone_classification
"""

import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

# Use a non-interactive backend so plots save cleanly without opening GUI windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Allow running directly via `python src/cyclone_classification.py` as well as `-m src.cyclone_classification`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_TRAIN_CONFIG,
    MODELS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from src.utils import ensure_directories, save_json, setup_logger

logger = setup_logger(__name__, log_file="cyclone_classification.log")

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "target_label_encoder.joblib"
FEATURE_SELECTED_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_feature_selected.csv"

CLASSIFICATION_RESULTS_CSV_PATH = REPORTS_DIR / "cyclone_classification_results.csv"
CLASSIFICATION_METRICS_JSON_PATH = REPORTS_DIR / "cyclone_classification_metrics.json"
DISTRIBUTION_PLOT_PATH = PLOTS_DIR / "classification_distribution.png"
PER_CLASS_METRICS_PLOT_PATH = PLOTS_DIR / "classification_per_class_metrics.png"

TARGET_COLUMN = "USA_SSHS"
EXPECTED_SSHS_CLASSES: tuple[int, ...] = (-5, -4, -3, -1, 0, 1, 2, 3, 4, 5)

# Complete mapping for all 10 USA_SSHS classes present in the dataset
USA_SSHS_CATEGORY_NAMES: dict[int, str] = {
    -5: "Unknown / Non-USA Wind (-5)",
    -4: "Post-Tropical (-4)",
    -3: "Misc. Disturbance (-3)",
    -1: "Tropical Depression (-1)",
    0: "Tropical Storm (0)",
    1: "Category 1 (1)",
    2: "Category 2 (2)",
    3: "Category 3 (3)",
    4: "Category 4 (4)",
    5: "Category 5 (5)",
}

USA_SSHS_SHORT_NAMES: dict[int, str] = {
    -5: "Unknown (-5)",
    -4: "Post-Trop (-4)",
    -3: "Misc Dist (-3)",
    -1: "TD (-1)",
    0: "TS (0)",
    1: "Cat 1 (1)",
    2: "Cat 2 (2)",
    3: "Cat 3 (3)",
    4: "Cat 4 (4)",
    5: "Cat 5 (5)",
}


def load_trained_artifacts(
    model_path: Path = BEST_MODEL_PATH,
    encoder_path: Path = LABEL_ENCODER_PATH,
) -> tuple[Any, LabelEncoder]:
    """Load the pre-trained best model and target label encoder in read-only mode."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python src/model_training.py` first."
        )
    if not encoder_path.exists():
        raise FileNotFoundError(
            f"Target label encoder not found at {encoder_path}. Run `python src/model_training.py` first."
        )

    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)

    encoded_classes = tuple(int(c) for c in label_encoder.classes_)
    if len(encoded_classes) != len(EXPECTED_SSHS_CLASSES):
        raise ValueError(
            f"Expected {len(EXPECTED_SSHS_CLASSES)} USA_SSHS classes in label encoder, "
            f"got {len(encoded_classes)}: {encoded_classes}"
        )

    logger.info(
        "Loaded trained model (%s) from %s and label encoder (%d classes) from %s",
        type(model).__name__,
        model_path,
        len(encoded_classes),
        encoder_path,
    )
    return model, label_encoder


def load_feature_selected_data(
    dataset_path: Path = FEATURE_SELECTED_DATASET_PATH,
    model: Any | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    """Load `cyclone_feature_selected.csv` and align the 5 input features with the model."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Feature-selected dataset not found at {dataset_path}. "
            "Run `python src/feature_selection.py` first."
        )

    df = pd.read_csv(dataset_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in {dataset_path}.")

    if model is not None and hasattr(model, "feature_names_in_"):
        feature_cols = [str(col) for col in model.feature_names_in_]
        missing_cols = [col for col in feature_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Dataset is missing model input features: {missing_cols}")
    else:
        feature_cols = [col for col in df.columns if col != TARGET_COLUMN]

    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    logger.info(
        "Loaded %d records from %s with %d input features %s",
        len(df),
        dataset_path,
        len(feature_cols),
        feature_cols,
    )
    return df, X, y, feature_cols


def assign_split_labels(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> pd.Series:
    """Reproduce the stratified train/test split indices so holdout metrics stay leakage-free."""
    _, test_idx = train_test_split(
        X.index,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    split_series = pd.Series("train", index=X.index, dtype="object")
    split_series.loc[test_idx] = "test"
    return split_series


def classify_cyclones(
    model: Any,
    label_encoder: LabelEncoder,
    X: pd.DataFrame,
    y_actual: pd.Series,
    split_labels: pd.Series,
) -> pd.DataFrame:
    """Predict cyclone intensity categories and confidence scores without retraining."""
    encoded_preds = np.asarray(model.predict(X), dtype=int)
    predicted_codes = label_encoder.inverse_transform(encoded_preds).astype(int)
    actual_codes = y_actual.to_numpy(dtype=int)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        confidences = np.max(probabilities, axis=1)
    else:
        confidences = np.ones(len(X), dtype=float)

    results_df = X.copy()
    results_df["Data_Split"] = split_labels.values
    results_df["Actual_USA_SSHS"] = actual_codes
    results_df["Actual_Category"] = [
        USA_SSHS_CATEGORY_NAMES.get(int(code), str(code)) for code in actual_codes
    ]
    results_df["Predicted_USA_SSHS"] = predicted_codes
    results_df["Predicted_Category"] = [
        USA_SSHS_CATEGORY_NAMES.get(int(code), str(code)) for code in predicted_codes
    ]
    results_df["Confidence"] = np.round(confidences, 4)
    results_df["Correct"] = actual_codes == predicted_codes

    logger.info(
        "Classified %d cyclone observations across %d predicted classes",
        len(results_df),
        int(pd.Series(predicted_codes).nunique()),
    )
    return results_df


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    classes: Sequence[int],
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics across all 10 USA_SSHS classes."""
    class_list = [int(c) for c in classes]
    target_names = [USA_SSHS_SHORT_NAMES.get(c, str(c)) for c in class_list]

    accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
    precision_w = round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    recall_w = round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    f1_w = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4)

    precision_m = round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    recall_m = round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    f1_m = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=class_list,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=class_list,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    return {
        "sample_count": int(len(y_true)),
        "accuracy": accuracy,
        "precision_weighted": precision_w,
        "recall_weighted": recall_w,
        "f1_weighted": f1_w,
        "precision_macro": precision_m,
        "recall_macro": recall_m,
        "f1_macro": f1_m,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


def build_category_distribution_table(
    results_df: pd.DataFrame,
    classes: Sequence[int],
) -> pd.DataFrame:
    """Build an actual vs. predicted count table covering all 10 USA_SSHS classes."""
    actual_counts = results_df["Actual_USA_SSHS"].value_counts()
    pred_counts = results_df["Predicted_USA_SSHS"].value_counts()

    rows = []
    for code in classes:
        code_int = int(code)
        act_cnt = int(actual_counts.get(code_int, 0))
        prd_cnt = int(pred_counts.get(code_int, 0))
        rows.append(
            {
                "USA_SSHS": code_int,
                "Category": USA_SSHS_CATEGORY_NAMES.get(code_int, str(code_int)),
                "Actual_Count": act_cnt,
                "Predicted_Count": prd_cnt,
                "Difference": prd_cnt - act_cnt,
            }
        )
    return pd.DataFrame(rows)


def save_distribution_plot(
    distribution_df: pd.DataFrame,
    output_path: Path = DISTRIBUTION_PLOT_PATH,
) -> Path:
    """Plot and save Actual vs. Predicted counts across all 10 USA_SSHS classes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [USA_SSHS_SHORT_NAMES.get(int(c), str(c)) for c in distribution_df["USA_SSHS"]]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 6))
    bars_actual = ax.bar(
        x - width / 2,
        distribution_df["Actual_Count"],
        width=width,
        label="Actual Category",
        color="#2b6cb0",
        edgecolor="#1a202c",
    )
    bars_pred = ax.bar(
        x + width / 2,
        distribution_df["Predicted_Count"],
        width=width,
        label="Predicted Category (Random Forest)",
        color="#38a169",
        edgecolor="#1a202c",
    )

    max_count = max(
        int(distribution_df["Actual_Count"].max()),
        int(distribution_df["Predicted_Count"].max()),
        1,
    )
    for bars in (bars_actual, bars_pred):
        for bar in bars:
            height = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + max_count * 0.012,
                f"{height:,}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0, max_count * 1.14)
    ax.set_title(
        "Tropical Cyclone Classification Distribution: Actual vs. Predicted (All 10 USA_SSHS Classes)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("USA_SSHS Intensity Category")
    ax.set_ylabel("Number of Observations")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved classification distribution graph to %s", output_path)
    return output_path


def save_per_class_metrics_plot(
    holdout_metrics: dict[str, Any],
    classes: Sequence[int],
    output_path: Path = PER_CLASS_METRICS_PLOT_PATH,
) -> Path:
    """Plot and save per-class Precision, Recall, and F1-score on the holdout test split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dict = holdout_metrics["classification_report_dict"]

    labels = [USA_SSHS_SHORT_NAMES.get(int(c), str(c)) for c in classes]
    precisions = [float(report_dict.get(lbl, {}).get("precision", 0.0)) for lbl in labels]
    recalls = [float(report_dict.get(lbl, {}).get("recall", 0.0)) for lbl in labels]
    f1_scores = [float(report_dict.get(lbl, {}).get("f1-score", 0.0)) for lbl in labels]

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12.5, 6))
    bars_p = ax.bar(x - width, precisions, width=width, label="Precision", color="#3182ce")
    bars_r = ax.bar(x, recalls, width=width, label="Recall", color="#dd6b20")
    bars_f = ax.bar(x + width, f1_scores, width=width, label="F1-Score", color="#2f855a")

    for container in (bars_p, bars_r, bars_f):
        for bar in container:
            val = bar.get_height()
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_title(
        "Per-Class Classification Metrics on Holdout Test Split (All 10 USA_SSHS Classes)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("USA_SSHS Intensity Category")
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved per-class metrics plot to %s", output_path)
    return output_path


def save_classification_outputs(
    results_df: pd.DataFrame,
    distribution_df: pd.DataFrame,
    holdout_metrics: dict[str, Any],
    full_metrics: dict[str, Any],
    model: Any,
    feature_cols: Sequence[str],
    classes: Sequence[int],
    results_csv_path: Path = CLASSIFICATION_RESULTS_CSV_PATH,
    metrics_json_path: Path = CLASSIFICATION_METRICS_JSON_PATH,
) -> tuple[Path, Path]:
    """Save classification predictions CSV and evaluation JSON inside `outputs/reports/`."""
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_csv_path, index=False)
    logger.info("Saved classification results CSV to %s (%d rows)", results_csv_path, len(results_df))

    payload = {
        "model_path": str(BEST_MODEL_PATH),
        "model_type": type(model).__name__,
        "label_encoder_path": str(LABEL_ENCODER_PATH),
        "dataset_path": str(FEATURE_SELECTED_DATASET_PATH),
        "input_features": list(feature_cols),
        "target_variable": TARGET_COLUMN,
        "classes": [int(c) for c in classes],
        "class_names": {str(int(c)): USA_SSHS_CATEGORY_NAMES[int(c)] for c in classes},
        "holdout_test_metrics": {
            key: val
            for key, val in holdout_metrics.items()
            if key != "classification_report_text"
        },
        "full_dataset_metrics": {
            key: val
            for key, val in full_metrics.items()
            if key != "classification_report_text"
        },
        "category_distribution": distribution_df.to_dict(orient="records"),
    }
    save_json(payload, metrics_json_path)
    logger.info("Saved classification metrics JSON to %s", metrics_json_path)
    return results_csv_path, metrics_json_path


def print_classification_summary(
    results_df: pd.DataFrame,
    distribution_df: pd.DataFrame,
    holdout_metrics: dict[str, Any],
    full_metrics: dict[str, Any],
    model: Any,
    feature_cols: Sequence[str],
    results_csv_path: Path,
    metrics_json_path: Path,
    distribution_plot_path: Path,
    per_class_plot_path: Path,
) -> None:
    """Display sample predicted vs. actual categories, distributions, metrics, and saved files."""
    separator = "=" * 82
    print(f"\n{separator}")
    print("TROPICAL CYCLONE PATTERN & INTENSITY CLASSIFICATION SUMMARY")
    print(separator)
    print(f"Loaded model:           {BEST_MODEL_PATH} ({type(model).__name__}, read-only)")
    print(f"Loaded label encoder:   {LABEL_ENCODER_PATH}")
    print(f"Classified dataset:     {FEATURE_SELECTED_DATASET_PATH} ({len(results_df):,} rows)")
    print(f"Input features (5):     {', '.join(feature_cols)}")
    print(f"Target classes (10):    {list(EXPECTED_SSHS_CLASSES)}")

    print("\n1. Sample Predicted vs. Actual Cyclone Categories (One Example per Class)")
    sample_rows = (
        results_df.groupby("Actual_USA_SSHS", group_keys=False)
        .head(1)
        .sort_values("Actual_USA_SSHS")
    )
    display_cols = [
        "Data_Split",
        "WIND_SPEED",
        "USA_PRES",
        "Actual_USA_SSHS",
        "Actual_Category",
        "Predicted_USA_SSHS",
        "Predicted_Category",
        "Confidence",
        "Correct",
    ]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(sample_rows[display_cols].to_string(index=False))

    print("\n2. Classification Distribution Across All 10 USA_SSHS Classes (Full Dataset)")
    print(distribution_df.to_string(index=False))

    print("\n3. Classification Metrics Summary")
    metrics_summary = pd.DataFrame(
        [
            {
                "Evaluation_Scope": f"Holdout Test Split ({holdout_metrics['sample_count']:,} rows)",
                "Accuracy": holdout_metrics["accuracy"],
                "Precision_Weighted": holdout_metrics["precision_weighted"],
                "Recall_Weighted": holdout_metrics["recall_weighted"],
                "F1_Weighted": holdout_metrics["f1_weighted"],
                "Precision_Macro": holdout_metrics["precision_macro"],
                "Recall_Macro": holdout_metrics["recall_macro"],
                "F1_Macro": holdout_metrics["f1_macro"],
            },
            {
                "Evaluation_Scope": f"Full Dataset ({full_metrics['sample_count']:,} rows)",
                "Accuracy": full_metrics["accuracy"],
                "Precision_Weighted": full_metrics["precision_weighted"],
                "Recall_Weighted": full_metrics["recall_weighted"],
                "F1_Weighted": full_metrics["f1_weighted"],
                "Precision_Macro": full_metrics["precision_macro"],
                "Recall_Macro": full_metrics["recall_macro"],
                "F1_Macro": full_metrics["f1_macro"],
            },
        ]
    )
    print(metrics_summary.to_string(index=False))

    print("\n4. Detailed Per-Class Report (Holdout Test Split — Unseen Samples)")
    print(holdout_metrics["classification_report_text"])

    print("5. Saved Outputs")
    print(f"   - Results CSV:        {results_csv_path}")
    print(f"   - Metrics JSON:       {metrics_json_path}")
    print(f"   - Distribution plot:  {distribution_plot_path}")
    print(f"   - Per-class plot:     {per_class_plot_path}")
    print(separator)


def run_cyclone_classification(
    model_path: Path = BEST_MODEL_PATH,
    encoder_path: Path = LABEL_ENCODER_PATH,
    dataset_path: Path = FEATURE_SELECTED_DATASET_PATH,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end cyclone classification inference, evaluation, and reporting."""
    ensure_directories()

    model, label_encoder = load_trained_artifacts(model_path=model_path, encoder_path=encoder_path)
    _, X, y_actual, feature_cols = load_feature_selected_data(dataset_path=dataset_path, model=model)
    split_labels = assign_split_labels(X, y_actual)

    results_df = classify_cyclones(
        model=model,
        label_encoder=label_encoder,
        X=X,
        y_actual=y_actual,
        split_labels=split_labels,
    )

    classes = [int(c) for c in label_encoder.classes_]
    test_mask = results_df["Data_Split"] == "test"
    holdout_metrics = compute_classification_metrics(
        y_true=results_df.loc[test_mask, "Actual_USA_SSHS"],
        y_pred=results_df.loc[test_mask, "Predicted_USA_SSHS"],
        classes=classes,
    )
    full_metrics = compute_classification_metrics(
        y_true=results_df["Actual_USA_SSHS"],
        y_pred=results_df["Predicted_USA_SSHS"],
        classes=classes,
    )

    distribution_df = build_category_distribution_table(results_df, classes=classes)
    distribution_plot_path = save_distribution_plot(distribution_df)
    per_class_plot_path = save_per_class_metrics_plot(holdout_metrics, classes=classes)
    results_csv_path, metrics_json_path = save_classification_outputs(
        results_df=results_df,
        distribution_df=distribution_df,
        holdout_metrics=holdout_metrics,
        full_metrics=full_metrics,
        model=model,
        feature_cols=feature_cols,
        classes=classes,
    )

    if verbose:
        print_classification_summary(
            results_df=results_df,
            distribution_df=distribution_df,
            holdout_metrics=holdout_metrics,
            full_metrics=full_metrics,
            model=model,
            feature_cols=feature_cols,
            results_csv_path=results_csv_path,
            metrics_json_path=metrics_json_path,
            distribution_plot_path=distribution_plot_path,
            per_class_plot_path=per_class_plot_path,
        )

    return results_df, holdout_metrics


def main() -> None:
    """CLI entry point for tropical cyclone category classification."""
    run_cyclone_classification()


if __name__ == "__main__":
    main()
