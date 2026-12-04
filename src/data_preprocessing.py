"""Data loading, tabular cyclone preprocessing, image preprocessing, and splits.

Run from the project root:
    python src/data_preprocessing.py
or:
    python -m src.data_preprocessing
"""

import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Allow running directly via `python src/data_preprocessing.py` as well as `-m src.data_preprocessing`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_TRAIN_CONFIG, IMAGE_SIZE, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.utils import setup_logger

logger = setup_logger(__name__, log_file="preprocessing.log")

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# Tabular cyclone dataset paths (matches the dataset used by src/analyze_data.py)
EDA_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_cleaned.csv"
PREPROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "cyclone_preprocessed.csv"

ESSENTIAL_COLUMNS = ("LAT", "LON", "WIND_SPEED")
CATEGORICAL_COLUMNS = ("SID", "NAME", "BASIN")
CONTINUOUS_NUMERICAL_COLUMNS = (
    "SEASON",
    "MONTH",
    "DAY",
    "HOUR",
    "LAT",
    "LON",
    "WIND_SPEED",
    "USA_PRES",
)


def list_satellite_images(directory: Path = RAW_DATA_DIR) -> list[Path]:
    """Return sorted paths to all supported satellite images under `directory`."""
    if not directory.exists():
        logger.warning("Image directory does not exist: %s", directory)
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def preprocess_image(
    image_path: Path,
    target_size: tuple[int, int] = IMAGE_SIZE,
    normalize: bool = True,
) -> np.ndarray:
    """Load an image as RGB, resize it, and optionally scale pixels to [0, 1]."""
    with Image.open(image_path) as img:
        rgb_image = img.convert("RGB")
        resized = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32)

    if normalize:
        array = array / 255.0
    return array


def batch_preprocess_images(
    image_paths: Iterable[Path],
    output_dir: Path = PROCESSED_DATA_DIR / "images",
    target_size: tuple[int, int] = IMAGE_SIZE,
) -> list[Path]:
    """Resize raw satellite images and save standardized PNGs to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for src_path in image_paths:
        processed = preprocess_image(src_path, target_size=target_size, normalize=False)
        dest_path = output_dir / f"{src_path.stem}.png"
        Image.fromarray(processed.astype(np.uint8)).save(dest_path)
        saved_paths.append(dest_path)

    logger.info("Preprocessed %d images into %s", len(saved_paths), output_dir)
    return saved_paths


def split_dataset_indices(
    num_samples: int,
    val_split: float = DEFAULT_TRAIN_CONFIG.val_split,
    test_split: float = DEFAULT_TRAIN_CONFIG.test_split,
    random_seed: int = DEFAULT_TRAIN_CONFIG.random_seed,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sample indices into train, validation, and test partitions."""
    if num_samples < 3:
        raise ValueError("At least 3 samples are required to create train/val/test splits.")
    if val_split + test_split >= 1.0:
        raise ValueError("Sum of val_split and test_split must be less than 1.0.")

    indices = np.arange(num_samples)
    holdout_ratio = val_split + test_split
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        random_state=random_seed,
    )
    relative_test_ratio = test_split / holdout_ratio
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=relative_test_ratio,
        random_state=random_seed,
    )
    return train_idx, val_idx, test_idx


def load_eda_dataset(input_path: Path = EDA_DATASET_PATH) -> pd.DataFrame:
    """Load the cleaned cyclone dataset used by the EDA module."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"EDA dataset not found at {input_path}. Run `python src/preprocess.py` first."
        )
    df = pd.read_csv(input_path)
    logger.info("Loaded EDA dataset from %s (%d rows x %d columns)", input_path, *df.shape)
    return df


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean blank strings, drop incomplete essential rows, and impute remaining gaps."""
    cleaned = df.copy()

    # Normalize stray whitespace in text columns to proper missing values
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())
        cleaned[col] = cleaned[col].replace("", pd.NA)

    missing_before = {col: int(count) for col, count in cleaned.isna().sum().items()}
    rows_before = len(cleaned)

    # Drop rows missing core location or target wind speed measurements
    essential_present = [col for col in ESSENTIAL_COLUMNS if col in cleaned.columns]
    if essential_present:
        cleaned = cleaned.dropna(subset=essential_present)
    essential_rows_dropped = rows_before - len(cleaned)

    imputation_notes: list[str] = []

    # Impute central pressure using category-level median (with global median fallback)
    if "USA_PRES" in cleaned.columns and cleaned["USA_PRES"].isna().any():
        cleaned["USA_PRES"] = pd.to_numeric(cleaned["USA_PRES"], errors="coerce")
        global_pres_median = (
            float(cleaned["USA_PRES"].median()) if cleaned["USA_PRES"].notna().any() else 0.0
        )
        if "USA_SSHS" in cleaned.columns:
            group_medians = cleaned.groupby("USA_SSHS")["USA_PRES"].transform("median")
            cleaned["USA_PRES"] = cleaned["USA_PRES"].fillna(group_medians)
            imputation_notes.append(
                "USA_PRES: imputed missing values using USA_SSHS group median "
                f"(global median fallback = {global_pres_median:.1f} hPa)"
            )
        cleaned["USA_PRES"] = cleaned["USA_PRES"].fillna(global_pres_median)

    # Impute any remaining numeric columns with their column median
    for col in cleaned.select_dtypes(include=[np.number]).columns:
        if cleaned[col].isna().any():
            median_val = float(cleaned[col].median()) if cleaned[col].notna().any() else 0.0
            cleaned[col] = cleaned[col].fillna(median_val)
            imputation_notes.append(f"{col}: imputed with median ({median_val:.4f})")

    # Impute any remaining categorical/text columns with mode (or 'UNKNOWN')
    for col in cleaned.select_dtypes(exclude=[np.number]).columns:
        if cleaned[col].isna().any():
            modes = cleaned[col].mode(dropna=True)
            fill_val = str(modes.iloc[0]) if not modes.empty else "UNKNOWN"
            cleaned[col] = cleaned[col].fillna(fill_val)
            imputation_notes.append(f"{col}: imputed with '{fill_val}'")

    cleaned = cleaned.reset_index(drop=True)
    missing_after = {col: int(count) for col, count in cleaned.isna().sum().items()}

    report: dict[str, Any] = {
        "missing_before": missing_before,
        "missing_after": missing_after,
        "essential_rows_dropped": essential_rows_dropped,
        "imputation_notes": imputation_notes,
    }
    logger.info(
        "Handled missing values: dropped %d incomplete essential rows, remaining nulls=%d",
        essential_rows_dropped,
        sum(missing_after.values()),
    )
    return cleaned, report


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate rows and duplicate (SID, ISO_TIME) observations."""
    deduped = df.copy()

    before_exact = len(deduped)
    deduped = deduped.drop_duplicates(keep="first")
    exact_removed = before_exact - len(deduped)

    key_removed = 0
    if {"SID", "ISO_TIME"}.issubset(deduped.columns):
        before_key = len(deduped)
        deduped = deduped.drop_duplicates(subset=["SID", "ISO_TIME"], keep="first")
        key_removed = before_key - len(deduped)

    deduped = deduped.reset_index(drop=True)
    stats = {
        "exact_duplicates_removed": exact_removed,
        "key_duplicates_removed": key_removed,
        "total_duplicates_removed": exact_removed + key_removed,
    }
    logger.info(
        "Duplicate check complete: removed %d exact and %d (SID, ISO_TIME) duplicates",
        exact_removed,
        key_removed,
    )
    return deduped, stats


def encode_categorical_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Convert timestamps and categorical string columns into numerical columns."""
    encoded_df = df.copy()
    encoding_summary: dict[str, dict[str, Any]] = {}

    # Extract numerical calendar features from ISO_TIME and drop raw timestamp string
    if "ISO_TIME" in encoded_df.columns:
        parsed_time = pd.to_datetime(encoded_df["ISO_TIME"], errors="coerce")
        time_parts = {
            "MONTH": (parsed_time.dt.month, np.int64),
            "DAY": (parsed_time.dt.day, np.int64),
            # Preserve sub-hourly timestamps (e.g. 03:30 -> 3.5) without creating a sparse MINUTE column
            "HOUR": (parsed_time.dt.hour + parsed_time.dt.minute / 60.0, np.float64),
        }
        for part_name, (series, dtype) in time_parts.items():
            if series.isna().any():
                fallback = series.median() if series.notna().any() else 0
                series = series.fillna(fallback)
            encoded_df[part_name] = series.astype(dtype)
        encoded_df = encoded_df.drop(columns=["ISO_TIME"])
        encoding_summary["ISO_TIME"] = {
            "method": "datetime feature extraction -> MONTH, DAY, HOUR (fractional)",
            "num_classes": 3,
            "sample_mapping": {"MONTH": "1-12", "DAY": "1-31", "HOUR": "0.0-23.99"},
        }

    # Label-encode known categorical columns plus any other non-numeric columns
    remaining_object_cols = list(
        encoded_df.select_dtypes(include=["object", "category", "string"]).columns
    )
    cols_to_encode = list(
        dict.fromkeys(
            [col for col in CATEGORICAL_COLUMNS if col in encoded_df.columns]
            + remaining_object_cols
        )
    )

    for col in cols_to_encode:
        encoder = LabelEncoder()
        encoded_col = f"{col}_ENCODED"
        encoded_df[encoded_col] = encoder.fit_transform(encoded_df[col].astype(str)).astype(np.int64)

        sample_classes = list(encoder.classes_[:5])
        sample_codes = [int(code) for code in encoder.transform(sample_classes)]
        encoding_summary[col] = {
            "method": f"LabelEncoder -> {encoded_col}",
            "num_classes": len(encoder.classes_),
            "sample_mapping": dict(zip(sample_classes, sample_codes)),
        }
        encoded_df = encoded_df.drop(columns=[col])

    # Order columns cleanly so identifiers, time, features, and target sit together
    preferred_order = [
        "SID_ENCODED",
        "NAME_ENCODED",
        "BASIN_ENCODED",
        "SEASON",
        "MONTH",
        "DAY",
        "HOUR",
        "LAT",
        "LON",
        "WIND_SPEED",
        "USA_PRES",
        "USA_SSHS",
    ]
    ordered_cols = [col for col in preferred_order if col in encoded_df.columns]
    extra_cols = [col for col in encoded_df.columns if col not in ordered_cols]
    encoded_df = encoded_df[ordered_cols + extra_cols]

    logger.info("Converted categorical features into numerical columns: %s", list(encoding_summary))
    return encoded_df, encoding_summary


def normalize_numerical_features(
    df: pd.DataFrame,
    columns: Sequence[str] = CONTINUOUS_NUMERICAL_COLUMNS,
) -> tuple[pd.DataFrame, StandardScaler, dict[str, dict[str, float]]]:
    """Standardize continuous numerical features using z-score normalization."""
    normalized_df = df.copy()
    target_cols = [col for col in columns if col in normalized_df.columns]
    if not target_cols:
        raise ValueError("No matching continuous numerical columns found for normalization.")

    stats_summary: dict[str, dict[str, float]] = {}
    for col in target_cols:
        stats_summary[col] = {
            "before_mean": float(normalized_df[col].mean()),
            "before_std": float(normalized_df[col].std(ddof=0)),
            "before_min": float(normalized_df[col].min()),
            "before_max": float(normalized_df[col].max()),
        }

    scaler = StandardScaler()
    normalized_df[target_cols] = scaler.fit_transform(normalized_df[target_cols].astype(np.float64))

    for col in target_cols:
        stats_summary[col].update(
            {
                "after_mean": float(normalized_df[col].mean()),
                "after_std": float(normalized_df[col].std(ddof=0)),
                "after_min": float(normalized_df[col].min()),
                "after_max": float(normalized_df[col].max()),
            }
        )

    logger.info("Normalized %d numerical features with StandardScaler: %s", len(target_cols), target_cols)
    return normalized_df, scaler, stats_summary


def save_preprocessed_dataset(
    df: pd.DataFrame,
    output_path: Path = PREPROCESSED_DATASET_PATH,
) -> Path:
    """Save the preprocessed dataset inside `data/processed/`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved preprocessed dataset to %s (%d rows x %d columns)", output_path, *df.shape)
    return output_path


def print_preprocessing_summary(
    input_path: Path,
    output_path: Path,
    raw_shape: tuple[int, int],
    final_df: pd.DataFrame,
    missing_report: dict[str, Any],
    duplicate_stats: dict[str, int],
    encoding_summary: dict[str, dict[str, Any]],
    scaling_stats: dict[str, dict[str, float]],
) -> None:
    """Print a structured summary of every preprocessing step and result."""
    separator = "=" * 72
    print(f"\n{separator}")
    print("TROPICAL CYCLONE DATA PREPROCESSING SUMMARY")
    print(separator)
    print(f"Input dataset (EDA source): {input_path}")
    print(f"Saved preprocessed dataset: {output_path}")
    print(f"Shape before preprocessing: {raw_shape[0]:,} rows x {raw_shape[1]} columns")
    print(f"Shape after preprocessing:  {final_df.shape[0]:,} rows x {final_df.shape[1]} columns")

    print("\n1. Missing Value Handling")
    missing_before = {k: v for k, v in missing_report["missing_before"].items() if v > 0}
    print(f"   - Missing counts before: {missing_before if missing_before else 'None'}")
    print(f"   - Essential rows dropped: {missing_report['essential_rows_dropped']:,}")
    for note in missing_report["imputation_notes"]:
        print(f"   - {note}")
    print(f"   - Total missing values after handling: {sum(missing_report['missing_after'].values())}")

    print("\n2. Duplicate Record Removal")
    print(f"   - Exact duplicate rows removed:         {duplicate_stats['exact_duplicates_removed']:,}")
    print(f"   - Duplicate (SID, ISO_TIME) removed:    {duplicate_stats['key_duplicates_removed']:,}")
    print(f"   - Total duplicate records removed:      {duplicate_stats['total_duplicates_removed']:,}")

    print("\n3. Categorical-to-Numerical Conversion")
    for col, details in encoding_summary.items():
        print(
            f"   - {col:<10} -> {details['method']} "
            f"({details['num_classes']} unique; sample={details['sample_mapping']})"
        )

    print("\n4. Numerical Feature Normalization (StandardScaler)")
    preserved_cols = [col for col in final_df.columns if col not in scaling_stats]
    print(f"   - Normalized columns: {', '.join(scaling_stats.keys())}")
    print(f"   - Preserved unnormalized (IDs/label): {', '.join(preserved_cols)}")
    stats_rows = [
        {
            "Feature": col,
            "Orig Mean": round(vals["before_mean"], 2),
            "Orig Std": round(vals["before_std"], 2),
            "Scaled Mean": round(vals["after_mean"], 4),
            "Scaled Std": round(vals["after_std"], 4),
            "Scaled Min": round(vals["after_min"], 2),
            "Scaled Max": round(vals["after_max"], 2),
        }
        for col, vals in scaling_stats.items()
    ]
    print(pd.DataFrame(stats_rows).to_string(index=False))

    print("\n5. Final Dataset Columns & Data Types")
    dtype_df = pd.DataFrame({"Column": final_df.columns, "Dtype": final_df.dtypes.astype(str).values})
    print(dtype_df.to_string(index=False))

    print("\n6. Preview (First 5 Preprocessed Records)")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(final_df.head(5))
    print(separator)


def preprocess_cyclone_dataset(
    input_path: Path = EDA_DATASET_PATH,
    output_path: Path = PREPROCESSED_DATASET_PATH,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the full tabular cyclone preprocessing pipeline and save the result."""
    raw_df = load_eda_dataset(input_path)
    raw_shape = raw_df.shape

    cleaned_df, missing_report = handle_missing_values(raw_df)
    deduped_df, duplicate_stats = remove_duplicates(cleaned_df)
    encoded_df, encoding_summary = encode_categorical_features(deduped_df)
    normalized_df, _, scaling_stats = normalize_numerical_features(encoded_df)
    saved_path = save_preprocessed_dataset(normalized_df, output_path=output_path)

    if verbose:
        print_preprocessing_summary(
            input_path=input_path,
            output_path=saved_path,
            raw_shape=raw_shape,
            final_df=normalized_df,
            missing_report=missing_report,
            duplicate_stats=duplicate_stats,
            encoding_summary=encoding_summary,
            scaling_stats=scaling_stats,
        )

    return normalized_df


def main() -> None:
    """CLI entry point for tabular cyclone data preprocessing."""
    preprocess_cyclone_dataset()


if __name__ == "__main__":
    main()
