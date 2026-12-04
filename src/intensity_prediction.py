"""Tabular cyclone intensity prediction module.

Loads the pre-trained Random Forest model (`models/best_model.joblib`) and
target label encoder (`models/target_label_encoder.joblib`) without retraining
or modifying them, generates intensity category predictions on
`data/processed/cyclone_feature_selected.csv`, clearly separates holdout test
predictions from training predictions to avoid leakage, evaluates classification
metrics strictly on the unseen holdout test split across all 10 `USA_SSHS`
categories, saves prediction results and metrics inside `outputs/reports/`,
and saves actual-versus-predicted graphs inside `outputs/plots/`.

Run from the project root:
    python -m src.intensity_prediction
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
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Allow running directly via `python src/intensity_prediction.py` as well as `-m src.intensity_prediction`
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

logger = setup_logger(__name__, log_file="intensity_prediction.log")

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "target_label_encoder.joblib"
FEATURE_SELECTED_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_feature_selected.csv"

RESULTS_CSV_PATH = REPORTS_DIR / "intensity_prediction_results.csv"
METRICS_JSON_PATH = REPORTS_DIR / "intensity_prediction_metrics.json"
ACTUAL_VS_PRED_PLOT_PATH = PLOTS_DIR / "intensity_actual_vs_predicted.png"
ACTUAL_VS_PRED_HEATMAP_PATH = PLOTS_DIR / "intensity_actual_vs_predicted_heatmap.png"

TARGET_COLUMN = "USA_SSHS"
EXPECTED_FEATURES: tuple[str, ...] = ("USA_PRES", "WIND_SPEED", "SEASON", "LAT", "LON")
EXPECTED_SSHS_CLASSES: tuple[int, ...] = (-5, -4, -3, -1, 0, 1, 2, 3, 4, 5)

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


def load_model_and_encoder(
    model_path: Path = BEST_MODEL_PATH,
    encoder_path: Path = LABEL_ENCODER_PATH,
) -> tuple[Any, LabelEncoder]:
    """Load the pre-trained Random Forest model and label encoder in read-only mode."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.model_training` first."
        )
    if not encoder_path.exists():
        raise FileNotFoundError(
            f"Label encoder not found at {encoder_path}. Run `python -m src.model_training` first."
        )

    try:
        model = joblib.load(model_path)
        label_encoder = joblib.load(encoder_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load saved model artifacts: {exc}") from exc

    if not hasattr(model, "predict"):
        raise TypeError(f"Loaded artifact at {model_path} does not implement `predict()`.")
    if not hasattr(label_encoder, "classes_") or not hasattr(label_encoder, "inverse_transform"):
        raise TypeError(f"Loaded artifact at {encoder_path} is not a valid LabelEncoder.")

    encoder_classes = tuple(int(c) for c in label_encoder.classes_)
    if encoder_classes != EXPECTED_SSHS_CLASSES:
        raise ValueError(
            f"Expected {len(EXPECTED_SSHS_CLASSES)} USA_SSHS classes {EXPECTED_SSHS_CLASSES}, "
            f"got {encoder_classes}."
        )

    logger.info(
        "Loaded read-only model (%s) from %s and label encoder (%d classes) from %s",
        type(model).__name__,
        model_path,
        len(encoder_classes),
        encoder_path,
    )
    return model, label_encoder


def load_and_validate_dataset(
    dataset_path: Path = FEATURE_SELECTED_DATASET_PATH,
    model: Any | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load `cyclone_feature_selected.csv` and validate features and target column."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Feature-selected dataset not found at {dataset_path}. "
            "Run `python -m src.feature_selection` first."
        )

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError(f"Dataset at {dataset_path} is empty.")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in {dataset_path}.")

    if model is not None and hasattr(model, "feature_names_in_"):
        feature_cols = [str(col) for col in model.feature_names_in_]
    else:
        feature_cols = list(EXPECTED_FEATURES)

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required input features: {missing_features}")

    if df[feature_cols + [TARGET_COLUMN]].isna().any().any():
        null_counts = df[feature_cols + [TARGET_COLUMN]].isna().sum()
        raise ValueError(
            f"Dataset contains unexpected missing values: "
            f"{null_counts[null_counts > 0].to_dict()}"
        )

    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    logger.info("Loaded %d rows from %s with features %s", len(df), dataset_path, feature_cols)
    return X, y, feature_cols


def split_holdout_and_train_indices(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> tuple[pd.Index, pd.Index]:
    """Reproduce the stratified split from `model_training.py` to isolate holdout test rows."""
    min_class_count = int(y.value_counts().min())
    if min_class_count < 2:
        raise ValueError(
            f"Stratified splitting requires at least 2 samples per class; smallest has {min_class_count}."
        )

    train_idx, test_idx = train_test_split(
        X.index,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if not set(train_idx).isdisjoint(set(test_idx)):
        raise AssertionError("Split leakage detected: train and test indices overlap.")

    logger.info(
        "Separated holdout test split (%d rows) from training split (%d rows) using seed=%d",
        len(test_idx),
        len(train_idx),
        random_state,
    )
    return train_idx, test_idx


def predict_intensity_categories(
    model: Any,
    label_encoder: LabelEncoder,
    X: pd.DataFrame,
    y_actual: pd.Series,
    train_idx: pd.Index,
    test_idx: pd.Index,
) -> pd.DataFrame:
    """Predict USA_SSHS intensity categories without retraining and tag split origin."""
    encoded_preds = np.asarray(model.predict(X), dtype=int)
    predicted_codes = label_encoder.inverse_transform(encoded_preds).astype(int)
    actual_codes = y_actual.to_numpy(dtype=int)

    if hasattr(model, "predict_proba"):
        confidences = np.max(model.predict_proba(X), axis=1)
    else:
        confidences = np.ones(len(X), dtype=float)

    split_labels = pd.Series(index=X.index, dtype="object")
    split_labels.loc[train_idx] = "train"
    split_labels.loc[test_idx] = "test"

    results_df = X.copy()
    results_df["Data_Split"] = split_labels.values
    results_df["Actual_USA_SSHS"] = actual_codes
    results_df["Actual_Intensity_Category"] = [
        USA_SSHS_CATEGORY_NAMES.get(int(code), str(code)) for code in actual_codes
    ]
    results_df["Predicted_USA_SSHS"] = predicted_codes
    results_df["Predicted_Intensity_Category"] = [
        USA_SSHS_CATEGORY_NAMES.get(int(code), str(code)) for code in predicted_codes
    ]
    results_df["Confidence"] = np.round(confidences, 4)
    results_df["Correct"] = actual_codes == predicted_codes

    logger.info(
        "Generated predictions for %d test rows and %d train rows (no retraining performed)",
        int((results_df["Data_Split"] == "test").sum()),
        int((results_df["Data_Split"] == "train").sum()),
    )
    return results_df


def evaluate_holdout_predictions(
    test_results_df: pd.DataFrame,
    classes: Sequence[int] = EXPECTED_SSHS_CLASSES,
) -> dict[str, Any]:
    """Compute classification metrics strictly on the unseen holdout test split."""
    if test_results_df.empty:
        raise ValueError("Holdout test split is empty; cannot compute evaluation metrics.")
    if not (test_results_df["Data_Split"] == "test").all():
        raise AssertionError("Data leakage detected: non-test rows included in holdout evaluation.")

    y_true = test_results_df["Actual_USA_SSHS"].to_numpy(dtype=int)
    y_pred = test_results_df["Predicted_USA_SSHS"].to_numpy(dtype=int)

    class_list = [int(c) for c in classes]
    target_names = [USA_SSHS_SHORT_NAMES.get(c, str(c)) for c in class_list]

    metrics = {
        "evaluation_scope": "holdout_test_split_only",
        "holdout_test_samples": int(len(test_results_df)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_list,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
        "classification_report_text": classification_report(
            y_true,
            y_pred,
            labels=class_list,
            target_names=target_names,
            digits=4,
            zero_division=0,
        ),
    }

    logger.info(
        "Holdout test metrics (%d samples) | Accuracy=%.4f | Precision(W)=%.4f | Recall(W)=%.4f | F1(W)=%.4f | F1(M)=%.4f",
        metrics["holdout_test_samples"],
        metrics["accuracy"],
        metrics["precision_weighted"],
        metrics["recall_weighted"],
        metrics["f1_weighted"],
        metrics["f1_macro"],
    )
    return metrics


def build_holdout_comparison_table(
    test_results_df: pd.DataFrame,
    classes: Sequence[int] = EXPECTED_SSHS_CLASSES,
) -> pd.DataFrame:
    """Summarize actual vs. predicted counts on the holdout test set for all 10 classes."""
    actual_counts = test_results_df["Actual_USA_SSHS"].value_counts()
    pred_counts = test_results_df["Predicted_USA_SSHS"].value_counts()

    rows = []
    for code in classes:
        code_int = int(code)
        actual_cnt = int(actual_counts.get(code_int, 0))
        pred_cnt = int(pred_counts.get(code_int, 0))
        rows.append(
            {
                "USA_SSHS": code_int,
                "Intensity_Category": USA_SSHS_CATEGORY_NAMES.get(code_int, str(code_int)),
                "Test_Actual_Count": actual_cnt,
                "Test_Predicted_Count": pred_cnt,
                "Difference": pred_cnt - actual_cnt,
            }
        )
    return pd.DataFrame(rows)


def save_actual_vs_predicted_plot(
    comparison_df: pd.DataFrame,
    output_path: Path = ACTUAL_VS_PRED_PLOT_PATH,
) -> Path:
    """Save a grouped bar chart comparing actual vs. predicted holdout test counts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [USA_SSHS_SHORT_NAMES.get(int(c), str(c)) for c in comparison_df["USA_SSHS"]]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 6))
    actual_bars = ax.bar(
        x - width / 2,
        comparison_df["Test_Actual_Count"],
        width=width,
        label="Actual Category (Holdout Test)",
        color="#2b6cb0",
        edgecolor="#1a202c",
    )
    pred_bars = ax.bar(
        x + width / 2,
        comparison_df["Test_Predicted_Count"],
        width=width,
        label="Predicted Category (Random Forest)",
        color="#38a169",
        edgecolor="#1a202c",
    )

    max_count = max(
        int(comparison_df["Test_Actual_Count"].max()),
        int(comparison_df["Test_Predicted_Count"].max()),
        1,
    )
    for bars in (actual_bars, pred_bars):
        for bar in bars:
            height = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + max_count * 0.015,
                f"{height:,}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0, max_count * 1.15)
    ax.set_title(
        "Holdout Test Intensity Prediction: Actual vs. Predicted (All 10 USA_SSHS Categories)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("USA_SSHS Intensity Category")
    ax.set_ylabel("Holdout Test Sample Count")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved actual-vs-predicted bar plot to %s", output_path)
    return output_path


def save_actual_vs_predicted_heatmap(
    test_results_df: pd.DataFrame,
    classes: Sequence[int] = EXPECTED_SSHS_CLASSES,
    output_path: Path = ACTUAL_VS_PRED_HEATMAP_PATH,
) -> Path:
    """Save an actual-vs-predicted intensity heatmap strictly for the holdout test split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_list = [int(c) for c in classes]
    display_labels = [USA_SSHS_SHORT_NAMES.get(c, str(c)) for c in class_list]

    cm = confusion_matrix(
        test_results_df["Actual_USA_SSHS"].to_numpy(dtype=int),
        test_results_df["Predicted_USA_SSHS"].to_numpy(dtype=int),
        labels=class_list,
    )

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=display_labels,
        yticklabels=display_labels,
        linewidths=0.5,
        cbar_kws={"label": "Holdout Test Sample Count"},
        ax=ax,
    )
    ax.set_title(
        "Actual vs. Predicted Cyclone Intensity Heatmap (Holdout Test Split Only)",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Predicted Intensity Category", fontsize=11)
    ax.set_ylabel("Actual Intensity Category", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved actual-vs-predicted heatmap to %s", output_path)
    return output_path


def save_outputs(
    results_df: pd.DataFrame,
    holdout_metrics: dict[str, Any],
    comparison_df: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    train_count: int,
    test_count: int,
    results_csv_path: Path = RESULTS_CSV_PATH,
    metrics_json_path: Path = METRICS_JSON_PATH,
) -> tuple[Path, Path]:
    """Save prediction CSV and holdout test metrics JSON inside `outputs/reports/`."""
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_csv_path, index=False)
    logger.info("Saved intensity prediction results CSV to %s (%d rows)", results_csv_path, len(results_df))

    metrics_payload = {
        "model_path": str(BEST_MODEL_PATH),
        "model_type": type(model).__name__,
        "label_encoder_path": str(LABEL_ENCODER_PATH),
        "dataset_path": str(FEATURE_SELECTED_DATASET_PATH),
        "input_features": list(feature_cols),
        "target_variable": TARGET_COLUMN,
        "classes": list(EXPECTED_SSHS_CLASSES),
        "class_names": {str(code): USA_SSHS_CATEGORY_NAMES[code] for code in EXPECTED_SSHS_CLASSES},
        "split_counts": {
            "holdout_test_samples": test_count,
            "training_samples_excluded_from_metrics": train_count,
        },
        "holdout_test_metrics": {
            key: val
            for key, val in holdout_metrics.items()
            if key != "classification_report_text"
        },
        "holdout_test_category_comparison": comparison_df.to_dict(orient="records"),
    }
    save_json(metrics_payload, metrics_json_path)
    logger.info("Saved holdout intensity prediction metrics JSON to %s", metrics_json_path)
    return results_csv_path, metrics_json_path


def print_intensity_prediction_summary(
    test_results_df: pd.DataFrame,
    train_count: int,
    comparison_df: pd.DataFrame,
    holdout_metrics: dict[str, Any],
    model: Any,
    feature_cols: Sequence[str],
    results_csv_path: Path,
    metrics_json_path: Path,
    bar_plot_path: Path,
    heatmap_plot_path: Path,
) -> None:
    """Display holdout test predictions, category counts, metrics, and saved artifacts."""
    separator = "=" * 84
    print(f"\n{separator}")
    print("TROPICAL CYCLONE INTENSITY PREDICTION SUMMARY (HOLDOUT TEST EVALUATION)")
    print(separator)
    print(f"Loaded model:              {BEST_MODEL_PATH} ({type(model).__name__}, read-only)")
    print(f"Loaded label encoder:      {LABEL_ENCODER_PATH}")
    print(f"Input features (5):        {', '.join(feature_cols)}")
    print(f"Holdout test predictions:  {len(test_results_df):,} rows (evaluated)")
    print(f"Training split tagged:     {train_count:,} rows (excluded from evaluation metrics)")
    print(f"All 10 USA_SSHS classes:   {list(EXPECTED_SSHS_CLASSES)}")

    print("\n1. Sample Holdout Test Predictions (Actual vs. Predicted Intensity Categories)")
    sample_test = (
        test_results_df.groupby("Actual_USA_SSHS", group_keys=False)
        .head(1)
        .sort_values("Actual_USA_SSHS")
    )
    display_cols = [
        "Data_Split",
        "USA_PRES",
        "WIND_SPEED",
        "Actual_USA_SSHS",
        "Actual_Intensity_Category",
        "Predicted_USA_SSHS",
        "Predicted_Intensity_Category",
        "Confidence",
        "Correct",
    ]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(sample_test[display_cols].to_string(index=False))

    print("\n2. Holdout Test Actual vs. Predicted Counts (All 10 USA_SSHS Categories)")
    print(comparison_df.to_string(index=False))

    print("\n3. Holdout Test Classification Metrics (Unseen Test Split Only)")
    summary_table = pd.DataFrame(
        [
            {
                "Evaluation_Split": f"Holdout Test ({holdout_metrics['holdout_test_samples']:,} rows)",
                "Accuracy": holdout_metrics["accuracy"],
                "Precision_Weighted": holdout_metrics["precision_weighted"],
                "Recall_Weighted": holdout_metrics["recall_weighted"],
                "F1_Weighted": holdout_metrics["f1_weighted"],
                "Precision_Macro": holdout_metrics["precision_macro"],
                "Recall_Macro": holdout_metrics["recall_macro"],
                "F1_Macro": holdout_metrics["f1_macro"],
            }
        ]
    )
    print(summary_table.to_string(index=False))

    print("\n4. Detailed Per-Class Report (Holdout Test Split)")
    print(holdout_metrics["classification_report_text"])

    print("5. Saved Outputs")
    print(f"   - Results CSV:              {results_csv_path}")
    print(f"   - Metrics JSON:             {metrics_json_path}")
    print(f"   - Actual vs Predicted plot: {bar_plot_path}")
    print(f"   - Actual vs Pred heatmap:   {heatmap_plot_path}")
    print(separator)


def run_intensity_prediction(
    model_path: Path = BEST_MODEL_PATH,
    encoder_path: Path = LABEL_ENCODER_PATH,
    dataset_path: Path = FEATURE_SELECTED_DATASET_PATH,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run leakage-free tabular cyclone intensity prediction and holdout evaluation."""
    ensure_directories()

    model, label_encoder = load_model_and_encoder(model_path=model_path, encoder_path=encoder_path)
    X, y_actual, feature_cols = load_and_validate_dataset(dataset_path=dataset_path, model=model)
    train_idx, test_idx = split_holdout_and_train_indices(X, y_actual)

    results_df = predict_intensity_categories(
        model=model,
        label_encoder=label_encoder,
        X=X,
        y_actual=y_actual,
        train_idx=train_idx,
        test_idx=test_idx,
    )

    test_results_df = results_df.loc[results_df["Data_Split"] == "test"].copy()
    train_count = int((results_df["Data_Split"] == "train").sum())

    holdout_metrics = evaluate_holdout_predictions(test_results_df, classes=EXPECTED_SSHS_CLASSES)
    comparison_df = build_holdout_comparison_table(test_results_df, classes=EXPECTED_SSHS_CLASSES)

    bar_plot_path = save_actual_vs_predicted_plot(comparison_df)
    heatmap_plot_path = save_actual_vs_predicted_heatmap(
        test_results_df,
        classes=EXPECTED_SSHS_CLASSES,
    )
    results_csv_path, metrics_json_path = save_outputs(
        results_df=results_df,
        holdout_metrics=holdout_metrics,
        comparison_df=comparison_df,
        model=model,
        feature_cols=feature_cols,
        train_count=train_count,
        test_count=len(test_results_df),
    )

    if verbose:
        print_intensity_prediction_summary(
            test_results_df=test_results_df,
            train_count=train_count,
            comparison_df=comparison_df,
            holdout_metrics=holdout_metrics,
            model=model,
            feature_cols=feature_cols,
            results_csv_path=results_csv_path,
            metrics_json_path=metrics_json_path,
            bar_plot_path=bar_plot_path,
            heatmap_plot_path=heatmap_plot_path,
        )

    return results_df, holdout_metrics


def main() -> None:
    """CLI entry point for tabular cyclone intensity prediction."""
    try:
        run_intensity_prediction()
    except (FileNotFoundError, ValueError, TypeError, AssertionError, RuntimeError) as exc:
        logger.error("Cyclone intensity prediction failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
