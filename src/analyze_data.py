"""Exploratory data analysis for the cleaned North Indian cyclone dataset.

Run from the project root:
    python src/analyze_data.py
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots save cleanly without opening GUI windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Resolve project paths relative to this script so it works from any working directory
BASE_DIR = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = BASE_DIR / "data" / "processed" / "cyclone_cleaned.csv"
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "ibtracs.since1980.list.v04r01.csv"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"

# Human-readable labels for IBTrACS USA_SSHS (Saffir-Simpson Hurricane Wind Scale) codes
USA_SSHS_LABELS = {
    -5: "Unknown / Non-USA Wind (-5)",
    -4: "Post-Tropical (-4)",
    -3: "Misc. Disturbance (-3)",
    -2: "Subtropical (-2)",
    -1: "Tropical Depression (-1)",
    0: "Tropical Storm (0)",
    1: "Category 1 (1)",
    2: "Category 2 (2)",
    3: "Category 3 (3)",
    4: "Category 4 (4)",
    5: "Category 5 (5)",
}


def wind_speed_to_sshs_code(wind_knots: float) -> int:
    """Convert wind speed (knots) into a standard Saffir-Simpson numeric code."""
    if pd.isna(wind_knots):
        return -5
    if wind_knots < 34:
        return -1
    if wind_knots < 64:
        return 0
    if wind_knots < 83:
        return 1
    if wind_knots < 96:
        return 2
    if wind_knots < 113:
        return 3
    if wind_knots < 137:
        return 4
    return 5


def get_usa_sshs_series(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return USA_SSHS codes for each row without modifying the cleaned CSV file.

    If USA_SSHS is already present in the cleaned DataFrame, return it directly.
    Otherwise, look it up in memory from the raw IBTrACS CSV using (SID, ISO_TIME),
    or fall back to deriving Saffir-Simpson codes from WIND_SPEED.
    """
    if "USA_SSHS" in df.columns:
        codes = pd.to_numeric(df["USA_SSHS"], errors="coerce").fillna(-5).astype(int)
        return codes, "cleaned CSV column 'USA_SSHS'"

    if RAW_DATA_PATH.exists():
        # Read only the columns needed for matching so memory usage stays low
        raw_sshs = pd.read_csv(
            RAW_DATA_PATH,
            skiprows=[1],
            usecols=["SID", "ISO_TIME", "BASIN", "USA_SSHS"],
            low_memory=False,
        )
        raw_sshs = raw_sshs[raw_sshs["BASIN"].astype(str).str.strip() == "NI"].copy()
        raw_sshs["SID"] = raw_sshs["SID"].astype(str).str.strip()
        raw_sshs["ISO_TIME"] = raw_sshs["ISO_TIME"].astype(str).str.strip()
        raw_sshs["USA_SSHS"] = pd.to_numeric(raw_sshs["USA_SSHS"], errors="coerce")
        raw_sshs = raw_sshs.drop_duplicates(subset=["SID", "ISO_TIME"])

        keys = df[["SID", "ISO_TIME"]].copy()
        keys["SID"] = keys["SID"].astype(str).str.strip()
        keys["ISO_TIME"] = keys["ISO_TIME"].astype(str).str.strip()

        merged = keys.merge(
            raw_sshs[["SID", "ISO_TIME", "USA_SSHS"]],
            on=["SID", "ISO_TIME"],
            how="left",
        )
        codes = merged["USA_SSHS"].fillna(-5).astype(int)
        return codes, "raw IBTrACS lookup matched on (SID, ISO_TIME)"

    # Fallback when the raw CSV is unavailable
    codes = df["WIND_SPEED"].apply(wind_speed_to_sshs_code)
    return codes, "derived from WIND_SPEED thresholds"


def print_section_header(title: str) -> None:
    """Print a clean section separator in the terminal."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_sshs_distribution_plot(sshs_counts: pd.Series, output_path: Path) -> None:
    """Plot and save the cyclone intensity category distribution (USA_SSHS)."""
    labels = [USA_SSHS_LABELS.get(code, f"Code {code}") for code in sshs_counts.index]
    values = sshs_counts.values

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(labels, values, color="#2b6cb0", edgecolor="#1a365d")
    ax.invert_yaxis()  # Show categories from lowest/special codes down to Category 5
    ax.set_title("Cyclone Intensity Category Distribution (USA_SSHS)", fontsize=13, pad=12)
    ax.set_xlabel("Number of Observations")
    ax.set_ylabel("USA_SSHS Intensity Category")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Annotate exact counts next to each bar
    max_val = max(values) if len(values) > 0 else 1
    for bar, count in zip(bars, values):
        ax.text(
            bar.get_width() + max_val * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max_val * 1.12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_wind_speed_distribution_plot(wind_series: pd.Series, output_path: Path) -> None:
    """Plot and save a histogram of wind speeds with mean and median markers."""
    mean_wind = wind_series.mean()
    median_wind = wind_series.median()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(wind_series.dropna(), bins=25, color="#3182ce", edgecolor="white", alpha=0.85)
    ax.axvline(mean_wind, color="#e53e3e", linestyle="--", linewidth=2, label=f"Mean: {mean_wind:.2f} kt")
    ax.axvline(median_wind, color="#38a169", linestyle="-.", linewidth=2, label=f"Median: {median_wind:.2f} kt")

    ax.set_title("Distribution of Tropical Cyclone Wind Speeds", fontsize=13, pad=12)
    ax.set_xlabel("Wind Speed (knots)")
    ax.set_ylabel("Frequency (Observations)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_top_cyclones_plot(df: pd.DataFrame, output_path: Path, top_n: int = 15) -> None:
    """Plot and save the top N named cyclones by observation count."""
    # Exclude UNNAMED entries so individual named storms remain clearly visible
    named_df = df[df["NAME"].astype(str).str.upper() != "UNNAMED"]
    top_storms = (
        named_df.groupby(["SID", "NAME"])
        .size()
        .sort_values(ascending=False)
        .head(top_n)
    )
    storm_labels = [f"{name} ({sid[:4]})" for sid, name in top_storms.index]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(storm_labels, top_storms.values, color="#dd6b20", edgecolor="#7b341e")
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} Named Cyclones by Number of Observations", fontsize=13, pad=12)
    ax.set_xlabel("Number of Observations")
    ax.set_ylabel("Cyclone Name (Year)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    max_val = max(top_storms.values) if len(top_storms) > 0 else 1
    for bar, count in zip(bars, top_storms.values):
        ax.text(
            bar.get_width() + max_val * 0.01,
            bar.get_y() + bar.get_height() / 2,
            str(count),
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max_val * 1.1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_wind_vs_pressure_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Plot and save a scatter plot of central pressure vs. wind speed."""
    valid = df[["USA_PRES", "WIND_SPEED"]].dropna()

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        valid["USA_PRES"],
        valid["WIND_SPEED"],
        alpha=0.35,
        s=18,
        color="#805ad5",
        edgecolors="none",
    )
    ax.set_title("Cyclone Central Pressure vs. Wind Speed", fontsize=13, pad=12)
    ax.set_xlabel("Central Pressure (hPa / mb)")
    ax.set_ylabel("Wind Speed (knots)")
    ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_observations_per_season_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Plot and save the number of cyclone observations per year (SEASON)."""
    season_counts = df["SEASON"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(season_counts.index.astype(int), season_counts.values, color="#319795", edgecolor="#234e52")
    ax.set_title("North Indian Basin Cyclone Observations per Season", fontsize=13, pad=12)
    ax.set_xlabel("Season (Year)")
    ax.set_ylabel("Number of Observations")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run exploratory data analysis and generate Matplotlib visualizations."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {CLEANED_DATA_PATH}")

    # 1. Load the cleaned CSV using Pandas
    print_section_header("1. Loading Cleaned Cyclone Dataset")
    df = pd.read_csv(CLEANED_DATA_PATH)
    print(f"Loaded dataset from: {CLEANED_DATA_PATH}")
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 2. Display the first 10 records
    print_section_header("2. First 10 Records")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(df.head(10))

    # 3. Display all column names and data types
    print_section_header("3. Column Names and Data Types")
    dtype_summary = pd.DataFrame({"Column": df.columns, "Data Type": df.dtypes.astype(str).values})
    print(dtype_summary.to_string(index=False))

    # 4. Show missing values in each column
    print_section_header("4. Missing Values per Column")
    missing_summary = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Count": df.isna().sum().values,
            "Missing (%)": (df.isna().mean() * 100).round(2).values,
        }
    )
    print(missing_summary.to_string(index=False))

    # 5. Display unique cyclone names
    print_section_header("5. Unique Cyclone Names")
    unique_names = sorted(df["NAME"].dropna().astype(str).unique())
    print(f"Total unique cyclone names: {len(unique_names)}")
    print(unique_names)

    # 6. Show the number of observations per cyclone
    print_section_header("6. Number of Observations per Cyclone")
    obs_by_name = df["NAME"].value_counts()
    print(f"Total unique storm IDs (SID): {df['SID'].nunique()}")
    print("\nObservations by Cyclone NAME (top 20 shown):")
    print(obs_by_name.head(20).to_string())

    obs_by_sid = df.groupby(["SID", "NAME"]).size().sort_values(ascending=False)
    print("\nObservations by Storm ID and Name (top 15 shown):")
    print(obs_by_sid.head(15).to_string())

    # 7. Display minimum, maximum, mean and median wind speed
    print_section_header("7. Wind Speed Summary Statistics (knots)")
    wind_stats = {
        "Minimum": df["WIND_SPEED"].min(),
        "Maximum": df["WIND_SPEED"].max(),
        "Mean": df["WIND_SPEED"].mean(),
        "Median": df["WIND_SPEED"].median(),
    }
    for stat_name, value in wind_stats.items():
        print(f"{stat_name:<8}: {value:.2f} kt")

    # 8. Show cyclone intensity category distribution using USA_SSHS
    print_section_header("8. Cyclone Intensity Category Distribution (USA_SSHS)")
    usa_sshs_series, sshs_source = get_usa_sshs_series(df)
    print(f"USA_SSHS source: {sshs_source}")
    sshs_counts = usa_sshs_series.value_counts().sort_index()
    sshs_table = pd.DataFrame(
        {
            "USA_SSHS": sshs_counts.index,
            "Category Description": [
                USA_SSHS_LABELS.get(code, f"Code {code}") for code in sshs_counts.index
            ],
            "Observations": sshs_counts.values,
            "Percentage (%)": (sshs_counts.values / len(df) * 100).round(2),
        }
    )
    print(sshs_table.to_string(index=False))

    # 9 & 10. Generate useful graphs using Matplotlib and save inside outputs/plots/
    print_section_header("9 & 10. Generating and Saving Matplotlib Graphs")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_files = {
        "USA_SSHS Category Distribution": PLOTS_DIR / "usa_sshs_distribution.png",
        "Wind Speed Distribution": PLOTS_DIR / "wind_speed_distribution.png",
        "Top Named Cyclones": PLOTS_DIR / "top_cyclones_observations.png",
        "Wind Speed vs Pressure": PLOTS_DIR / "wind_vs_pressure.png",
        "Observations per Season": PLOTS_DIR / "observations_per_season.png",
    }

    save_sshs_distribution_plot(sshs_counts, plot_files["USA_SSHS Category Distribution"])
    save_wind_speed_distribution_plot(df["WIND_SPEED"], plot_files["Wind Speed Distribution"])
    save_top_cyclones_plot(df, plot_files["Top Named Cyclones"])
    save_wind_vs_pressure_plot(df, plot_files["Wind Speed vs Pressure"])
    save_observations_per_season_plot(df, plot_files["Observations per Season"])

    for label, path in plot_files.items():
        print(f"Saved {label:<32} -> {path}")

    print("\nExploratory data analysis completed successfully.")


if __name__ == "__main__":
    main()

