"""Model training and evaluation module for the Tropical Cyclone AI system.

Loads `data/processed/cyclone_feature_selected.csv`, splits into stratified
training and testing sets without data leakage, handles class imbalance via
balanced class/sample weights on the training split, trains Random Forest,
Decision Tree, and (if installed) XGBoost classifiers on the five selected
features to predict `USA_SSHS`, evaluates all models, saves trained models in
`models/` and evaluation reports/plots in `outputs/`, and prints a model
comparison summary identifying the best-performing model.

Run from the project root:
    python src/model_training.py
or:
    python -m src.model_training
"""

import sys
from dataclasses import dataclass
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
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

# Optional XGBoost dependency (trained only if installed in the active environment)
try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - environment dependent
    XGBClassifier = None

# Allow running directly via `python src/model_training.py` as well as `-m src.model_training`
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

logger = setup_logger(__name__, log_file="model_training.log")

FEATURE_SELECTED_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_feature_selected.csv"
TARGET_COLUMN = "USA_SSHS"
EXPECTED_FEATURE_COUNT = 7
FORBIDDEN_FEATURE_COLUMNS = ("SID_ENCODED", "NAME_ENCODED", "BASIN_ENCODED", TARGET_COLUMN)

COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
EVALUATION_JSON_PATH = REPORTS_DIR / "model_evaluation_results.json"
TRAINING_METADATA_PATH = MODELS_DIR / "training_metadata.json"
LABEL_ENCODER_PATH = MODELS_DIR / "target_label_encoder.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
CONFUSION_MATRIX_PLOT_PATH = PLOTS_DIR / "best_model_confusion_matrix.png"
MODEL_COMPARISON_PLOT_PATH = PLOTS_DIR / "model_comparison.png"

# Human-readable labels for IBTrACS USA_SSHS codes
USA_SSHS_LABELS: dict[int, str] = {
    -5: "Unknown (-5)",
    -4: "Post-Trop (-4)",
    -3: "Misc Dist (-3)",
    -2: "Subtrop (-2)",
    -1: "TD (-1)",
    0: "TS (0)",
    1: "Cat 1 (1)",
    2: "Cat 2 (2)",
    3: "Cat 3 (3)",
    4: "Cat 4 (4)",
    5: "Cat 5 (5)",
}

MODEL_FILENAME_MAP: dict[str, str] = {
    "Random Forest": "random_forest_model.joblib",
    "Decision Tree": "decision_tree_model.joblib",
    "XGBoost": "xgboost_model.joblib",
}


@dataclass
class ModelEvaluationResult:
    """Container for a trained model, its test metrics, predictions, and saved path."""

    model_name: str
    estimator: Any
    y_pred: np.ndarray
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    classification_report_dict: dict[str, Any]
    classification_report_text: str
    model_path: Path | None = None
    confusion_matrix_path: Path | None = None


def load_feature_selected_dataset(
    input_path: Path = FEATURE_SELECTED_DATASET_PATH,
) -> pd.DataFrame:
    """Load and validate the feature-selected cyclone dataset."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature-selected dataset not found at {input_path}. "
            "Run `python src/feature_selection.py` first."
        )

    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Loaded dataset at {input_path} is empty.")
    if df.isna().any().any():
        null_counts = df.isna().sum()
        raise ValueError(
            f"Unexpected missing values found in {input_path}: "
            f"{null_counts[null_counts > 0].to_dict()}"
        )

    logger.info("Loaded feature-selected dataset from %s (%d rows x %d columns)", input_path, *df.shape)
    return df


def extract_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    expected_feature_count: int = EXPECTED_FEATURE_COUNT,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Separate the five selected input features from `USA_SSHS` with leakage checks."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    feature_cols = [col for col in df.columns if col != target_col]
    if len(feature_cols) != expected_feature_count:
        raise ValueError(
            f"Expected {expected_feature_count} input features, found {len(feature_cols)}: {feature_cols}"
        )

    for forbidden in FORBIDDEN_FEATURE_COLUMNS:
        if forbidden in feature_cols:
            raise AssertionError(f"Data leakage detected: '{forbidden}' present in input features.")

    X = df[feature_cols].copy()
    y = df[target_col].astype(int).copy()
    logger.info("Extracted %d selected features %s and target '%s'", len(feature_cols), feature_cols, target_col)
    return X, y, feature_cols


def split_stratified_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a leakage-free stratified train/test split before any fitting."""
    min_class_count = int(y.value_counts().min())
    if min_class_count < 2:
        raise ValueError(
            f"Stratified splitting requires at least 2 samples per class; smallest class has {min_class_count}."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if not set(X_train.index).isdisjoint(set(X_test.index)):
        raise AssertionError("Data leakage detected: overlapping indices between train and test splits.")

    logger.info(
        "Stratified split complete (test_size=%.2f, seed=%d): train=%d rows, test=%d rows",
        test_size,
        random_state,
        len(X_train),
        len(X_test),
    )
    return X_train, X_test, y_train, y_test


def compute_training_imbalance_summary(
    y_train: pd.Series,
    label_encoder: LabelEncoder,
) -> tuple[dict[int, float], np.ndarray, dict[str, Any]]:
    """Compute balanced class weights and sample weights strictly on the training split."""
    encoded_y_train = label_encoder.transform(y_train)
    encoded_classes = np.arange(len(label_encoder.classes_))
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=encoded_classes,
        y=encoded_y_train,
    )
    sample_weights = compute_sample_weight(class_weight="balanced", y=encoded_y_train)

    original_class_weights = {
        int(orig_cls): round(float(weight), 4)
        for orig_cls, weight in zip(label_encoder.classes_, raw_weights)
    }

    counts = y_train.value_counts().sort_index()
    total_train = len(y_train)
    distribution_summary = {
        str(int(cls)): {
            "label": USA_SSHS_LABELS.get(int(cls), str(cls)),
            "count": int(cnt),
            "percentage": round(float(cnt / total_train * 100.0), 3),
            "balanced_weight": original_class_weights[int(cls)],
        }
        for cls, cnt in counts.items()
    }

    logger.info(
        "Computed balanced class weights on training split across %d classes (min=%d, max=%d samples)",
        len(counts),
        int(counts.min()),
        int(counts.max()),
    )
    return original_class_weights, sample_weights, distribution_summary


def build_candidate_models(
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> dict[str, Any]:
    """Instantiate Random Forest, Decision Tree, and optional XGBoost classifiers."""
    models: dict[str, Any] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            eval_metric="mlogloss",
            n_jobs=-1,
        )
        logger.info("XGBoost detected and included in training pipeline.")
    else:
        logger.warning(
            "XGBoost is not installed in the current environment; skipping XGBoost classifier."
        )

    return models


def train_and_evaluate_model(
    model_name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train_encoded: np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    label_encoder: LabelEncoder,
    sample_weights: np.ndarray,
) -> ModelEvaluationResult:
    """Fit a single classifier on training data and evaluate it on the holdout test set."""
    logger.info("Training %s on %d training samples...", model_name, len(X_train))
    if model_name == "XGBoost":
        estimator.fit(X_train, y_train_encoded, sample_weight=sample_weights)
    else:
        estimator.fit(X_train, y_train_encoded)

    y_pred_encoded = estimator.predict(X_test)
    y_pred = label_encoder.inverse_transform(np.asarray(y_pred_encoded, dtype=int))
    y_true = y_test.to_numpy(dtype=int)

    labels = [int(c) for c in label_encoder.classes_]
    target_names = [USA_SSHS_LABELS.get(c, str(c)) for c in labels]

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    precision_m = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_m = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    logger.info(
        "%s evaluated | Accuracy=%.4f | Precision(W)=%.4f | Recall(W)=%.4f | F1(W)=%.4f | F1(M)=%.4f",
        model_name,
        accuracy,
        precision_w,
        recall_w,
        f1_w,
        f1_m,
    )

    return ModelEvaluationResult(
        model_name=model_name,
        estimator=estimator,
        y_pred=y_pred,
        accuracy=accuracy,
        precision_weighted=precision_w,
        recall_weighted=recall_w,
        f1_weighted=f1_w,
        precision_macro=precision_m,
        recall_macro=recall_m,
        f1_macro=f1_m,
        classification_report_dict=report_dict,
        classification_report_text=report_text,
    )


def build_comparison_dataframe(results: Sequence[ModelEvaluationResult]) -> pd.DataFrame:
    """Create a sorted comparison DataFrame ranked by weighted F1, macro F1, and accuracy."""
    rows = [
        {
            "Model": res.model_name,
            "Accuracy": round(res.accuracy, 4),
            "Precision_Weighted": round(res.precision_weighted, 4),
            "Recall_Weighted": round(res.recall_weighted, 4),
            "F1_Weighted": round(res.f1_weighted, 4),
            "Precision_Macro": round(res.precision_macro, 4),
            "Recall_Macro": round(res.recall_macro, 4),
            "F1_Macro": round(res.f1_macro, 4),
        }
        for res in results
    ]
    comparison_df = pd.DataFrame(rows).sort_values(
        by=["F1_Weighted", "F1_Macro", "Accuracy"],
        ascending=False,
    ).reset_index(drop=True)
    return comparison_df


def select_best_result(results: Sequence[ModelEvaluationResult]) -> ModelEvaluationResult:
    """Identify the best-performing model using F1_Weighted, F1_Macro, and Accuracy."""
    return max(
        results,
        key=lambda r: (round(r.f1_weighted, 6), round(r.f1_macro, 6), round(r.accuracy, 6)),
    )


def save_trained_artifacts(
    results: Sequence[ModelEvaluationResult],
    best_result: ModelEvaluationResult,
    label_encoder: LabelEncoder,
    feature_cols: Sequence[str],
    models_dir: Path = MODELS_DIR,
) -> list[Path]:
    """Persist trained models, the best model, target label encoder, and metadata in `models/`."""
    models_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for res in results:
        filename = MODEL_FILENAME_MAP.get(
            res.model_name,
            f"{res.model_name.lower().replace(' ', '_')}_model.joblib",
        )
        model_path = models_dir / filename
        joblib.dump(res.estimator, model_path)
        res.model_path = model_path
        saved_paths.append(model_path)
        logger.info("Saved %s model to %s", res.model_name, model_path)

    best_path = models_dir / BEST_MODEL_PATH.name
    joblib.dump(best_result.estimator, best_path)
    saved_paths.append(best_path)
    logger.info("Saved best model (%s) to %s", best_result.model_name, best_path)

    encoder_path = models_dir / LABEL_ENCODER_PATH.name
    joblib.dump(label_encoder, encoder_path)
    saved_paths.append(encoder_path)
    logger.info("Saved target label encoder to %s", encoder_path)

    metadata = {
        "target_column": TARGET_COLUMN,
        "selected_features": list(feature_cols),
        "classes": [int(c) for c in label_encoder.classes_],
        "class_labels": {
            str(int(c)): USA_SSHS_LABELS.get(int(c), str(int(c)))
            for c in label_encoder.classes_
        },
        "best_model": best_result.model_name,
        "best_model_file": str(best_path),
        "saved_models": {res.model_name: str(res.model_path) for res in results},
    }
    metadata_path = models_dir / TRAINING_METADATA_PATH.name
    save_json(metadata, metadata_path)
    saved_paths.append(metadata_path)
    return saved_paths


def save_confusion_matrix_plot(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    classes: Sequence[int],
    model_name: str,
    output_path: Path,
    is_best: bool = False,
) -> Path:
    """Plot and save a confusion matrix for a trained classifier."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [int(c) for c in classes]
    display_labels = [USA_SSHS_LABELS.get(c, str(c)) for c in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        linewidths=0.5,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    prefix = "Best Model: " if is_best else ""
    ax.set_title(
        f"Confusion Matrix — {prefix}{model_name} (Target: {TARGET_COLUMN})",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Predicted USA_SSHS Category", fontsize=11)
    ax.set_ylabel("True USA_SSHS Category", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix plot for %s to %s", model_name, output_path)
    return output_path


def save_all_confusion_matrices(
    y_true: Sequence[int],
    results: Sequence[ModelEvaluationResult],
    best_result: ModelEvaluationResult,
    classes: Sequence[int],
    plots_dir: Path = PLOTS_DIR,
) -> tuple[list[Path], Path]:
    """Generate and save confusion matrices for every trained model and the best model."""
    per_model_paths: list[Path] = []
    for res in results:
        slug = res.model_name.lower().replace(" ", "_")
        cm_path = plots_dir / f"confusion_matrix_{slug}.png"
        save_confusion_matrix_plot(
            y_true=y_true,
            y_pred=res.y_pred,
            classes=classes,
            model_name=res.model_name,
            output_path=cm_path,
            is_best=(res.model_name == best_result.model_name),
        )
        res.confusion_matrix_path = cm_path
        per_model_paths.append(cm_path)

    best_cm_path = save_confusion_matrix_plot(
        y_true=y_true,
        y_pred=best_result.y_pred,
        classes=classes,
        model_name=best_result.model_name,
        output_path=plots_dir / CONFUSION_MATRIX_PLOT_PATH.name,
        is_best=True,
    )
    return per_model_paths, best_cm_path


def save_model_comparison_plot(
    comparison_df: pd.DataFrame,
    output_path: Path = MODEL_COMPARISON_PLOT_PATH,
) -> Path:
    """Plot and save a grouped bar chart comparing evaluation metrics across models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_cols = ["Accuracy", "Precision_Weighted", "Recall_Weighted", "F1_Weighted", "F1_Macro"]
    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette="viridis", ax=ax)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Comparison on Holdout Test Set", fontsize=13, pad=12)
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(title="Classifier", loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved model comparison plot to %s", output_path)
    return output_path


def save_evaluation_outputs(
    comparison_df: pd.DataFrame,
    results: Sequence[ModelEvaluationResult],
    best_result: ModelEvaluationResult,
    class_distribution: dict[str, Any],
    feature_cols: Sequence[str],
    train_size: int,
    test_size: int,
    xgboost_available: bool,
    comparison_csv_path: Path = COMPARISON_CSV_PATH,
    evaluation_json_path: Path = EVALUATION_JSON_PATH,
) -> tuple[Path, Path]:
    """Save comparison CSV and detailed JSON evaluation results inside `outputs/reports/`."""
    comparison_csv_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(comparison_csv_path, index=False)
    logger.info("Saved model comparison CSV to %s", comparison_csv_path)

    payload: dict[str, Any] = {
        "dataset": str(FEATURE_SELECTED_DATASET_PATH),
        "target_variable": TARGET_COLUMN,
        "selected_features": list(feature_cols),
        "split": {
            "strategy": "stratified",
            "train_samples": train_size,
            "test_samples": test_size,
            "test_ratio": round(test_size / (train_size + test_size), 4),
            "random_state": DEFAULT_TRAIN_CONFIG.random_seed,
        },
        "class_imbalance_handling": {
            "technique": "balanced class weights (class_weight='balanced' / training sample weights)",
            "fit_scope": "training split only (zero test leakage)",
            "train_class_distribution": class_distribution,
        },
        "xgboost_installed": xgboost_available,
        "best_model": {
            "name": best_result.model_name,
            "selection_criterion": "F1_Weighted (tie-breakers: F1_Macro, Accuracy)",
            "accuracy": round(best_result.accuracy, 4),
            "precision_weighted": round(best_result.precision_weighted, 4),
            "recall_weighted": round(best_result.recall_weighted, 4),
            "f1_weighted": round(best_result.f1_weighted, 4),
            "f1_macro": round(best_result.f1_macro, 4),
            "model_path": str(best_result.model_path) if best_result.model_path else None,
        },
        "models": {
            res.model_name: {
                "accuracy": round(res.accuracy, 4),
                "precision_weighted": round(res.precision_weighted, 4),
                "recall_weighted": round(res.recall_weighted, 4),
                "f1_weighted": round(res.f1_weighted, 4),
                "precision_macro": round(res.precision_macro, 4),
                "recall_macro": round(res.recall_macro, 4),
                "f1_macro": round(res.f1_macro, 4),
                "model_path": str(res.model_path) if res.model_path else None,
                "confusion_matrix_path": (
                    str(res.confusion_matrix_path) if res.confusion_matrix_path else None
                ),
                "classification_report": res.classification_report_dict,
            }
            for res in results
        },
    }
    save_json(payload, evaluation_json_path)
    logger.info("Saved detailed evaluation JSON to %s", evaluation_json_path)
    return comparison_csv_path, evaluation_json_path


def print_training_summary(
    input_path: Path,
    feature_cols: Sequence[str],
    train_size: int,
    test_size: int,
    class_distribution: dict[str, Any],
    comparison_df: pd.DataFrame,
    best_result: ModelEvaluationResult,
    xgboost_available: bool,
    saved_model_paths: Sequence[Path],
    comparison_csv_path: Path,
    evaluation_json_path: Path,
    cm_plot_paths: Sequence[Path],
    best_cm_plot_path: Path,
    comparison_plot_path: Path,
) -> None:
    """Print a clear summary of training setup, imbalance handling, comparison table, and best model."""
    separator = "=" * 78
    print(f"\n{separator}")
    print("TROPICAL CYCLONE MODEL TRAINING & EVALUATION SUMMARY")
    print(separator)
    print(f"Dataset loaded:            {input_path}")
    print(f"Target variable:           {TARGET_COLUMN}")
    print(f"Selected features ({len(feature_cols)}):     {', '.join(feature_cols)}")
    print(f"Stratified split (80/20):  train={train_size:,} rows | test={test_size:,} rows")
    print("Leakage prevention:        Split performed before label encoding & class-weight estimation")
    print("Class imbalance handling:  Balanced class weights computed strictly on training split")
    print(
        f"XGBoost status:            {'Installed & trained' if xgboost_available else 'Not installed (skipped gracefully)'}"
    )

    print("\n1. Training Split Class Distribution & Balanced Weights")
    dist_rows = [
        {
            "USA_SSHS": code,
            "Category": info["label"],
            "Train_Count": info["count"],
            "Share_%": info["percentage"],
            "Balanced_Weight": info["balanced_weight"],
        }
        for code, info in class_distribution.items()
    ]
    print(pd.DataFrame(dist_rows).to_string(index=False))

    print("\n2. Model Comparison Table (Holdout Test Set)")
    print(comparison_df.to_string(index=False))

    print(f"\n3. Best-Performing Model: {best_result.model_name}")
    print(
        f"   - Accuracy:           {best_result.accuracy:.4f}\n"
        f"   - Precision (W / M):  {best_result.precision_weighted:.4f} / {best_result.precision_macro:.4f}\n"
        f"   - Recall (W / M):     {best_result.recall_weighted:.4f} / {best_result.recall_macro:.4f}\n"
        f"   - F1-Score (W / M):   {best_result.f1_weighted:.4f} / {best_result.f1_macro:.4f}"
    )

    print(f"\n4. Per-Class Classification Report ({best_result.model_name})")
    print(best_result.classification_report_text)

    print("5. Saved Artifacts")
    for path in saved_model_paths:
        print(f"   - Model artifact:     {path}")
    print(f"   - Comparison CSV:     {comparison_csv_path}")
    print(f"   - Evaluation JSON:    {evaluation_json_path}")
    for cm_path in cm_plot_paths:
        print(f"   - Confusion matrix:   {cm_path}")
    print(f"   - Best CM plot:       {best_cm_plot_path}")
    print(f"   - Comparison chart:   {comparison_plot_path}")
    print(separator)


def run_model_training(
    input_path: Path = FEATURE_SELECTED_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
    verbose: bool = True,
) -> tuple[pd.DataFrame, ModelEvaluationResult]:
    """Execute the full leakage-free model training, evaluation, and artifact-saving pipeline."""
    ensure_directories()

    df = load_feature_selected_dataset(input_path)
    X, y, feature_cols = extract_features_and_target(df)
    X_train, X_test, y_train, y_test = split_stratified_train_test(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    # Fit target LabelEncoder strictly on training labels to prevent any leakage
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)

    _, sample_weights, class_distribution = compute_training_imbalance_summary(
        y_train=y_train,
        label_encoder=label_encoder,
    )

    candidate_models = build_candidate_models(random_state=random_state)
    xgboost_available = "XGBoost" in candidate_models

    results: list[ModelEvaluationResult] = []
    for model_name, estimator in candidate_models.items():
        eval_result = train_and_evaluate_model(
            model_name=model_name,
            estimator=estimator,
            X_train=X_train,
            y_train_encoded=y_train_encoded,
            X_test=X_test,
            y_test=y_test,
            label_encoder=label_encoder,
            sample_weights=sample_weights,
        )
        results.append(eval_result)

    comparison_df = build_comparison_dataframe(results)
    best_result = select_best_result(results)

    saved_model_paths = save_trained_artifacts(
        results=results,
        best_result=best_result,
        label_encoder=label_encoder,
        feature_cols=feature_cols,
    )
    cm_plot_paths, best_cm_plot_path = save_all_confusion_matrices(
        y_true=y_test.to_numpy(dtype=int),
        results=results,
        best_result=best_result,
        classes=label_encoder.classes_,
    )
    comparison_plot_path = save_model_comparison_plot(comparison_df)
    comparison_csv_path, evaluation_json_path = save_evaluation_outputs(
        comparison_df=comparison_df,
        results=results,
        best_result=best_result,
        class_distribution=class_distribution,
        feature_cols=feature_cols,
        train_size=len(X_train),
        test_size=len(X_test),
        xgboost_available=xgboost_available,
    )

    if verbose:
        print_training_summary(
            input_path=input_path,
            feature_cols=feature_cols,
            train_size=len(X_train),
            test_size=len(X_test),
            class_distribution=class_distribution,
            comparison_df=comparison_df,
            best_result=best_result,
            xgboost_available=xgboost_available,
            saved_model_paths=saved_model_paths,
            comparison_csv_path=comparison_csv_path,
            evaluation_json_path=evaluation_json_path,
            cm_plot_paths=cm_plot_paths,
            best_cm_plot_path=best_cm_plot_path,
            comparison_plot_path=comparison_plot_path,
        )

    return comparison_df, best_result


def main() -> None:
    """CLI entry point for tabular tropical cyclone model training."""
    run_model_training()


if __name__ == "__main__":
    main()
