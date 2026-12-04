"""Preprocess the NOAA IBTrACS tropical cyclone dataset for the North Indian Ocean.

Reads the raw IBTrACS CSV file (without modifying it), skips the units row,
filters to the North Indian Ocean basin (BASIN = 'NI'), constructs a unified
WIND_SPEED column from USA_WIND with WMO_WIND as a fallback, cleans missing
essential values, and writes the result to data/processed/cyclone_cleaned.csv.
"""

from pathlib import Path
import pandas as pd


# Define project paths relative to the repository root
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = BASE_DIR / "data" / "raw" / "ibtracs.since1980.list.v04r01.csv"
CLEANED_CSV_PATH = BASE_DIR / "data" / "processed" / "cyclone_cleaned.csv"

# Final columns to retain in the cleaned dataset
SELECTED_COLUMNS = [
    "SID",
    "SEASON",
    "NAME",
    "ISO_TIME",
    "LAT",
    "LON",
    "BASIN",
    "WIND_SPEED",
    "USA_PRES",
    "USA_SSHS",
]


def preprocess_ibtracs(
    input_path: Path = RAW_CSV_PATH,
    output_path: Path = CLEANED_CSV_PATH,
) -> pd.DataFrame:
    """Load, clean, and save North Indian Ocean cyclone records from IBTrACS."""
    if not input_path.exists():
        raise FileNotFoundError(f"Raw IBTrACS file not found: {input_path}")

    # 1 & 2. Load the CSV and skip the second row (index 1), which holds units.
    # IBTrACS represents missing fields as single spaces (" "), so treat blanks as NaN.
    print(f"Loading raw dataset from: {input_path}")
    df = pd.read_csv(
        input_path,
        skiprows=[1],
        na_values=[" ", ""],
        low_memory=False,
    )

    records_before_cleaning = len(df)

    # 3. Display dataset shape and column names
    print(f"\nRaw dataset shape: {df.shape}")
    print(f"Total columns: {len(df.columns)}")
    print("Column names:")
    print(list(df.columns))

    # 4. Handle missing values / whitespace in text columns before filtering
    for text_col in ["SID", "NAME", "ISO_TIME", "BASIN"]:
        if text_col in df.columns:
            # Strip stray whitespace while preserving actual missing (NaN) values
            df[text_col] = df[text_col].where(
                df[text_col].isna(),
                df[text_col].astype(str).str.strip(),
            )
            df[text_col] = df[text_col].replace("", pd.NA)

    # 6. Filter records belonging to the North Indian Ocean (BASIN = NI)
    ni_df = df[df["BASIN"] == "NI"].copy()
    print(f"\nRecords in North Indian Ocean (BASIN = NI): {len(ni_df):,}")

    # 5. Convert latitude, longitude, wind speed, and pressure into numeric values
    numeric_columns = ["LAT", "LON", "USA_WIND", "WMO_WIND", "USA_PRES", "SEASON", "USA_SSHS"]
    for col in numeric_columns:
        ni_df[col] = pd.to_numeric(ni_df[col], errors="coerce")

    # 7. Use USA_WIND as primary wind speed and WMO_WIND as fallback where missing
    ni_df["WIND_SPEED"] = ni_df["USA_WIND"].fillna(ni_df["WMO_WIND"])

    # Fill missing storm names with "UNNAMED" if any occur
    ni_df["NAME"] = ni_df["NAME"].fillna("UNNAMED")

    # 8. Keep only the required columns in the specified order
    cleaned_df = ni_df[SELECTED_COLUMNS].copy()

    print("\nMissing values in NI subset before dropping incomplete rows:")
    print(cleaned_df.isna().sum())

    # 9. Remove records missing essential location (LAT, LON) or wind speed (WIND_SPEED)
    cleaned_df = cleaned_df.dropna(subset=["LAT", "LON", "WIND_SPEED"]).reset_index(drop=True)

    # 10. Save the cleaned dataset without modifying the original CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    # 11. Print the number of records before and after cleaning
    records_after_cleaning = len(cleaned_df)
    print("\n--- Cleaning Summary ---")
    print(f"Records before cleaning (full raw dataset): {records_before_cleaning:,}")
    print(f"Records in NI basin before essential dropna: {len(ni_df):,}")
    print(f"Records after cleaning:                     {records_after_cleaning:,}")
    print(f"Cleaned dataset saved to: {output_path}")

    return cleaned_df


if __name__ == "__main__":
    preprocess_ibtracs()
