"""Feature selection module for the Tropical Cyclone AI system.

Loads the preprocessed cyclone dataset (`data/processed/cyclone_preprocessed.csv`),
performs leakage-free correlation analysis and Random Forest feature importance
ranking against `USA_SSHS`, plots feature importances to `outputs/plots/`, and
saves the selected feature dataset to `data/processed/cyclone_feature_selected.csv`.

Run from the project root:
    python src/feature_selection.py
or:
    python -m src.feature_selection
"""

import sys
from pathlib import Path
from typing import Sequence

import matplotlib

# Use a non-interactive backend so plots save cleanly without opening GUI windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Allow running directly via `python src/feature_selection.py` as well as `-m src.feature_selection`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_TRAIN_CONFIG, PLOTS_DIR, PROCESSED_DATA_DIR
from src.utils import setup_logger

logger = setup_logger(__name__, log_file="feature_selection.log")

PREPROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_preprocessed.csv"
FEATURE_SELECTED_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_feature_selected.csv"
FEATURE_IMPORTANCE_PLOT_PATH = PLOTS_DIR / "feature_importance.png"
CORRELATION_HEATMAP_PATH = PLOTS_DIR / "feature_correlation_heatmap.png"

TARGET_COLUMN = "USA_SSHS"
EXCLUDED_COLUMNS = ("SID_ENCODED", "NAME_ENCODED", "BASIN_ENCODED")
DEFAULT_IMPORTANCE_THRESHOLD = 0.03
COLLINEARITY_THRESHOLD = 0.85


def load_preprocessed_dataset(
    input_path: Path = PREPROCESSED_DATASET_PATH,
) -> pd.DataFrame:
    """Load the preprocessed cyclone dataset from `data/processed/`."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at {input_path}. "
            "Run `python src/data_preprocessing.py` first."
        )
    df = pd.read_csv(input_path)
    logger.info("Loaded preprocessed dataset from %s (%d rows x %d columns)", input_path, *df.shape)
    return df


def prepare_feature_target_split(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    excluded_cols: Sequence[str] = EXCLUDED_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Separate predictive input features from the target and excluded ID columns."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    excluded_set = set(excluded_cols) | {target_col}
    feature_cols = [col for col in df.columns if col not in excluded_set]

    if not feature_cols:
        raise ValueError("No candidate predictive features remain after exclusions.")
    if target_col in feature_cols:
        raise AssertionError("Target leakage detected: target column present in input features.")

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    logger.info(
        "Prepared %d candidate features (excluded=%s, target=%s)",
        len(feature_cols),
        [col for col in excluded_cols if col in df.columns],
        target_col,
    )
    return X, y, feature_cols


def split_train_test_no_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split so feature selection never inspects test rows."""
    stratify_target = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )
    logger.info(
        "Split data without leakage: train=%d rows, holdout=%d rows",
        len(X_train),
        len(X_test),
    )
    return X_train, X_test, y_train, y_test


def perform_correlation_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    collinearity_threshold: float = COLLINEARITY_THRESHOLD,
) -> tuple[pd.DataFrame, pd.Series, list[tuple[str, str, float]]]:
    """Compute feature correlation matrix, target correlations, and collinear pairs."""
    feature_corr_matrix = X_train.corr(numeric_only=True)
    target_corr = X_train.corrwith(y_train).sort_values(key=lambda s: s.abs(), ascending=False)

    collinear_pairs: list[tuple[str, str, float]] = []
    cols = list(feature_corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_val = float(feature_corr_matrix.iloc[i, j])
            if abs(corr_val) >= collinearity_threshold:
                collinear_pairs.append((cols[i], cols[j], corr_val))

    logger.info(
        "Correlation analysis complete on training split (%d collinear pairs |r| >= %.2f)",
        len(collinear_pairs),
        collinearity_threshold,
    )
    return feature_corr_matrix, target_corr, collinear_pairs


def compute_rf_feature_importance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_corr: pd.Series,
    importance_threshold: float = DEFAULT_IMPORTANCE_THRESHOLD,
    n_estimators: int = 200,
    random_state: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> tuple[pd.DataFrame, list[str]]:
    """Rank features using a Random Forest trained strictly on the training split."""
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    importances = pd.Series(rf_model.feature_importances_, index=X_train.columns)
    importance_df = pd.DataFrame(
        {
            "Feature": importances.index,
            "RF_Importance": importances.values,
            "Target_Correlation": [float(target_corr.get(col, 0.0)) for col in importances.index],
        }
    )
    importance_df["Abs_Target_Correlation"] = importance_df["Target_Correlation"].abs()
    importance_df = importance_df.sort_values(by="RF_Importance", ascending=False).reset_index(
        drop=True
    )
    importance_df["Selected"] = importance_df["RF_Importance"] >= importance_threshold

    selected_features = importance_df.loc[importance_df["Selected"], "Feature"].tolist()
    if not selected_features:
        # Ensure at least the top feature is retained if a strict threshold filters everything out
        importance_df.loc[0, "Selected"] = True
        selected_features = [str(importance_df.loc[0, "Feature"])]

    logger.info(
        "Random Forest selected %d/%d features (threshold >= %.3f): %s",
        len(selected_features),
        len(importance_df),
        importance_threshold,
        selected_features,
    )
    return importance_df, selected_features


def save_feature_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path = FEATURE_IMPORTANCE_PLOT_PATH,
    threshold: float = DEFAULT_IMPORTANCE_THRESHOLD,
) -> Path:
    """Render and save a horizontal bar chart of Random Forest feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = importance_df.sort_values(by="RF_Importance", ascending=True)
    colors = ["#2b6cb0" if selected else "#a0aec0" for selected in ordered["Selected"]]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(ordered["Feature"], ordered["RF_Importance"], color=colors, edgecolor="#1a202c")
    ax.axvline(
        threshold,
        color="#e53e3e",
        linestyle="--",
        linewidth=1.5,
        label=f"Selection Threshold ({threshold:.2f})",
    )

    max_val = float(ordered["RF_Importance"].max()) if len(ordered) > 0 else 1.0
    for bar, score in zip(bars, ordered["RF_Importance"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.set_title("Random Forest Feature Importance (Target: USA_SSHS)", fontsize=13, pad=12)
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance plot to %s", output_path)
    return output_path


def save_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    output_path: Path = CORRELATION_HEATMAP_PATH,
) -> Path:
    """Save a correlation heatmap for candidate input features."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Input Feature Correlation Matrix (Training Split)", fontsize=13, pad=12)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved correlation heatmap to %s", output_path)
    return output_path


def save_selected_dataset(
    df: pd.DataFrame,
    selected_features: Sequence[str],
    target_col: str = TARGET_COLUMN,
    output_path: Path = FEATURE_SELECTED_DATASET_PATH,
) -> tuple[pd.DataFrame, Path]:
    """Save selected predictive features alongside the target column to CSV."""
    for forbidden in (*EXCLUDED_COLUMNS, target_col):
        if forbidden in selected_features:
            raise ValueError(f"Column '{forbidden}' must not appear in selected input features.")

    output_columns = list(selected_features) + [target_col]
    selected_df = df[output_columns].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_df.to_csv(output_path, index=False)
    logger.info(
        "Saved feature-selected dataset to %s (%d rows x %d columns)",
        output_path,
        *selected_df.shape,
    )
    return selected_df, output_path


def print_feature_selection_summary(
    input_path: Path,
    output_path: Path,
    plot_path: Path,
    heatmap_path: Path,
    raw_shape: tuple[int, int],
    selected_df: pd.DataFrame,
    candidate_features: Sequence[str],
    selected_features: Sequence[str],
    importance_df: pd.DataFrame,
    collinear_pairs: Sequence[tuple[str, str, float]],
    importance_threshold: float,
) -> None:
    """Print a structured summary of correlation analysis and feature selection."""
    separator = "=" * 72
    print(f"\n{separator}")
    print("TROPICAL CYCLONE FEATURE SELECTION SUMMARY")
    print(separator)
    print(f"Input preprocessed dataset:  {input_path}")
    print(f"Saved selected dataset:      {output_path}")
    print(f"Feature importance plot:     {plot_path}")
    print(f"Correlation heatmap plot:    {heatmap_path}")
    print(f"Input shape:                 {raw_shape[0]:,} rows x {raw_shape[1]} columns")
    print(f"Output shape:                {selected_df.shape[0]:,} rows x {selected_df.shape[1]} columns")

    print("\n1. Leakage Prevention & Exclusions")
    print(f"   - Target variable (excluded from X): {TARGET_COLUMN}")
    print(f"   - Excluded identifier columns:       {', '.join(EXCLUDED_COLUMNS)}")
    print(f"   - Candidate predictive features ({len(candidate_features)}): {', '.join(candidate_features)}")
    print("   - Analysis fit strictly on stratified 80% training split (no test leakage)")

    print("\n2. Correlation & Collinearity Analysis (Training Split)")
    if collinear_pairs:
        for col_a, col_b, corr_val in collinear_pairs:
            print(f"   - High collinearity: {col_a} vs {col_b} (r = {corr_val:+.4f})")
    else:
        print(f"   - No feature pairs exceeded |r| >= {COLLINEARITY_THRESHOLD:.2f}")

    print("\n3. Random Forest Feature Importance & Target Correlation")
    display_df = importance_df.copy()
    display_df["RF_Importance"] = display_df["RF_Importance"].round(4)
    display_df["Target_Correlation"] = display_df["Target_Correlation"].round(4)
    display_df["Abs_Target_Correlation"] = display_df["Abs_Target_Correlation"].round(4)
    print(display_df.to_string(index=False))

    print(f"\n4. Selected Input Features (RF Importance >= {importance_threshold:.2f})")
    selected_rows = importance_df[importance_df["Selected"]]
    for _, row in selected_rows.iterrows():
        print(
            f"   - {row['Feature']:<12} | Importance = {row['RF_Importance']:.4f} "
            f"| Corr(USA_SSHS) = {row['Target_Correlation']:+.4f}"
        )

    dropped_features = [f for f in candidate_features if f not in selected_features]
    print(f"   - Dropped low-importance features: {', '.join(dropped_features) if dropped_features else 'None'}")

    print("\n5. Preview (First 5 Records of cyclone_feature_selected.csv)")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(selected_df.head(5))
    print(separator)


def run_feature_selection(
    input_path: Path = PREPROCESSED_DATASET_PATH,
    output_path: Path = FEATURE_SELECTED_DATASET_PATH,
    plot_path: Path = FEATURE_IMPORTANCE_PLOT_PATH,
    heatmap_path: Path = CORRELATION_HEATMAP_PATH,
    importance_threshold: float = DEFAULT_IMPORTANCE_THRESHOLD,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute correlation analysis, Random Forest ranking, plotting, and saving."""
    df = load_preprocessed_dataset(input_path)
    X, y, candidate_features = prepare_feature_target_split(df)
    X_train, _, y_train, _ = split_train_test_no_leakage(X, y)

    corr_matrix, target_corr, collinear_pairs = perform_correlation_analysis(X_train, y_train)
    importance_df, selected_features = compute_rf_feature_importance(
        X_train,
        y_train,
        target_corr=target_corr,
        importance_threshold=importance_threshold,
    )

    saved_plot_path = save_feature_importance_plot(
        importance_df,
        output_path=plot_path,
        threshold=importance_threshold,
    )
    saved_heatmap_path = save_correlation_heatmap(corr_matrix, output_path=heatmap_path)
    selected_df, saved_csv_path = save_selected_dataset(
        df,
        selected_features=selected_features,
        output_path=output_path,
    )

    if verbose:
        print_feature_selection_summary(
            input_path=input_path,
            output_path=saved_csv_path,
            plot_path=saved_plot_path,
            heatmap_path=saved_heatmap_path,
            raw_shape=df.shape,
            selected_df=selected_df,
            candidate_features=candidate_features,
            selected_features=selected_features,
            importance_df=importance_df,
            collinear_pairs=collinear_pairs,
            importance_threshold=importance_threshold,
        )

    return selected_df, importance_df


def main() -> None:
    """CLI entry point for cyclone feature selection."""
    run_feature_selection()


if __name__ == "__main__":
    main()
