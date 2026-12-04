"""CSV-based cyclone track and intensity pattern identification."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR

DATA_PATH = PROCESSED_DATA_DIR / "cyclone_cleaned.csv"


def load_cyclone_data():
    df = pd.read_csv(DATA_PATH)
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df["WIND_SPEED"] = pd.to_numeric(df["WIND_SPEED"], errors="coerce")
    df["USA_PRES"] = pd.to_numeric(df["USA_PRES"], errors="coerce")
    df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
    return df


def get_cyclone_list():
    df = load_cyclone_data()
    cyclones = (
        df.groupby("SID")
        .agg(NAME=("NAME", "first"), SEASON=("SEASON", "first"),
             OBSERVATIONS=("SID", "size"))
        .reset_index()
        .sort_values(["SEASON", "NAME"], ascending=[False, True])
    )
    return cyclones


def identify_movement(lat_change, lon_change):
    if abs(lat_change) < 0.1 and abs(lon_change) < 0.1:
        return "Nearly Stationary"

    angle = np.degrees(np.arctan2(lon_change, lat_change)) % 360
    directions = [
        "North", "North-East", "East", "South-East",
        "South", "South-West", "West", "North-West"
    ]
    index = int(((angle + 22.5) % 360) // 45)
    return directions[index]


def analyze_cyclone(sid):
    df = load_cyclone_data()
    track = df[df["SID"].astype(str) == str(sid)].copy()
    track = track.dropna(subset=["ISO_TIME"])
    track = track.sort_values("ISO_TIME")

    if track.empty:
        raise ValueError("No observations found for this cyclone.")

    first = track.iloc[0]
    last = track.iloc[-1]

    wind = track["WIND_SPEED"].dropna()
    pressure = track["USA_PRES"].dropna()
    locations = track.dropna(subset=["LAT", "LON"])

    if len(wind) >= 2:
        wind_change = float(wind.iloc[-1] - wind.iloc[0])
        if wind_change > 5:
            intensity_trend = "Strengthening"
        elif wind_change < -5:
            intensity_trend = "Weakening"
        else:
            intensity_trend = "Relatively Stable"
    else:
        wind_change = None
        intensity_trend = "Insufficient wind observations"

    if len(pressure) >= 2:
        pressure_change = float(pressure.iloc[-1] - pressure.iloc[0])
        if pressure_change < -5:
            pressure_trend = "Falling"
        elif pressure_change > 5:
            pressure_trend = "Rising"
        else:
            pressure_trend = "Relatively Stable"
    else:
        pressure_change = None
        pressure_trend = "Insufficient pressure observations"

    if len(locations) >= 2:
        lat_change = float(locations["LAT"].iloc[-1] - locations["LAT"].iloc[0])
        lon_change = float(locations["LON"].iloc[-1] - locations["LON"].iloc[0])
        movement = identify_movement(lat_change, lon_change)
    else:
        lat_change = None
        lon_change = None
        movement = "Insufficient location observations"

    return {
        "sid": str(sid),
        "name": str(first["NAME"]),
        "season": int(first["SEASON"]),
        "observations": int(len(track)),
        "start_time": str(first["ISO_TIME"]),
        "latest_time": str(last["ISO_TIME"]),
        "intensity_trend": intensity_trend,
        "wind_change": wind_change,
        "pressure_trend": pressure_trend,
        "pressure_change": pressure_change,
        "movement": movement,
        "latitude_change": lat_change,
        "longitude_change": lon_change,
        "track": track,
    }


if __name__ == "__main__":
    cyclones = get_cyclone_list()
    print("Available cyclones:", len(cyclones))
    print(cyclones.head(10).to_string(index=False))

    if not cyclones.empty:
        result = analyze_cyclone(cyclones.iloc[0]["SID"])
        print("\nPATTERN IDENTIFICATION RESULT")
        for key, value in result.items():
            if key != "track":
                print(f"{key}: {value}")
