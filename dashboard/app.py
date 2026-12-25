
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st


# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Import project modules after adding project root
from src.config import MODELS_DIR
from src.pattern_analysis import get_cyclone_list, analyze_cyclone


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

MODEL_FEATURES = [
    "WIND_SPEED",
    "USA_PRES",
    "SEASON",
    "LAT",
    "LON",
    "DAY",
    "MONTH",
]


CATEGORY_NAMES = {
    -5: "Unknown / Non-USA Wind",
    -4: "Post-Tropical",
    -3: "Miscellaneous Disturbance",
    -1: "Tropical Depression",
    0: "Tropical Storm",
    1: "Category 1",
    2: "Category 2",
    3: "Category 3",
    4: "Category 4",
    5: "Category 5",
}


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_models():

    model = joblib.load(MODELS_DIR / "best_model.joblib")

    encoder = joblib.load(
        MODELS_DIR / "target_label_encoder.joblib"
    )

    with open(
        MODELS_DIR / "training_metadata.json",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    return model, encoder, metadata


# --------------------------------------------------
# LOAD HISTORICAL CYCLONE DATA
# --------------------------------------------------

@st.cache_data
def load_cyclones():
    return get_cyclone_list()


# --------------------------------------------------
# TAB 1: CATEGORY AND INTENSITY PREDICTION
# --------------------------------------------------

def prediction_tab():

    st.header("Cyclone Category and Intensity Prediction")

    st.write(
        "Enter cyclone observation details in the sidebar."
    )

    season = st.sidebar.number_input(
        "Season / Year",
        1900,
        2100,
        2025
    )

    month = st.sidebar.number_input(
        "Month",
        1,
        12,
        8
    )

    day = st.sidebar.number_input(
        "Day",
        1,
        31,
        15
    )

    latitude = st.sidebar.number_input(
        "Latitude",
        -90.0,
        90.0,
        15.0
    )

    longitude = st.sidebar.number_input(
        "Longitude",
        -180.0,
        180.0,
        75.0
    )

    wind_speed = st.sidebar.number_input(
        "Wind Speed (knots)",
        0.0,
        300.0,
        65.0
    )

    pressure = st.sidebar.number_input(
        "USA Pressure (hPa)",
        800.0,
        1100.0,
        980.0
    )

    if st.button(
        "Predict Cyclone Category",
        type="primary"
    ):

        try:

            model, encoder, metadata = load_models()

            raw_input = pd.DataFrame(
                [{
                    "WIND_SPEED": wind_speed,
                    "USA_PRES": pressure,
                    "SEASON": season,
                    "LAT": latitude,
                    "LON": longitude,
                    "DAY": day,
                    "MONTH": month,
                }],
                columns=MODEL_FEATURES
            )

            feature_order = metadata["selected_features"]

            X = raw_input[list(feature_order)]

            encoded = int(model.predict(X)[0])

            category_code = int(
                encoder.inverse_transform(
                    np.array([encoded])
                )[0]
            )

            category = CATEGORY_NAMES.get(
                category_code,
                str(category_code)
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Cyclone Category",
                    category
                )

            probabilities = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(X)[0]

                confidence = float(
                    np.max(probabilities)
                )

                with col2:

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2%}"
                    )

            st.subheader("Intensity Classification")

            st.info(
                f"The model classified this observation as {category}."
            )

            if probabilities is not None:

                rows = []

                for encoded_class, probability in zip(
                    model.classes_,
                    probabilities
                ):

                    code = int(
                        encoder.inverse_transform(
                            np.array([int(encoded_class)])
                        )[0]
                    )

                    rows.append({
                        "Category": CATEGORY_NAMES.get(
                            code,
                            str(code)
                        ),
                        "Probability": float(probability)
                    })

                probability_df = pd.DataFrame(
                    rows
                ).sort_values(
                    "Probability",
                    ascending=False
                )

                st.subheader(
                    "Category Probability Distribution"
                )

                st.bar_chart(
                    probability_df.set_index("Category")
                )

            st.subheader("Input Observation")

            st.dataframe(
                raw_input,
                use_container_width=True
            )

            st.caption(
                "Category and intensity are classified by the same "
                "Random Forest model using USA_SSHS."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# --------------------------------------------------
# TAB 2: HISTORICAL CYCLONE PATTERN IDENTIFICATION
# --------------------------------------------------

def pattern_tab():

    st.header("Cyclone Pattern Identification")

    st.write(
        "Analyze historical cyclone movement, wind speed and "
        "pressure changes using the cyclone observation dataset."
    )

    try:

        cyclones = load_cyclones()

        if cyclones.empty:

            st.warning("No cyclone records found.")

            return

        st.metric(
            "Available Cyclones",
            len(cyclones)
        )

        sid_list = cyclones["SID"].astype(str).tolist()

        name_lookup = dict(
            zip(
                cyclones["SID"].astype(str),
                cyclones["NAME"].astype(str)
            )
        )

        season_lookup = dict(
            zip(
                cyclones["SID"].astype(str),
                cyclones["SEASON"]
            )
        )

        selected_sid = st.selectbox(
            "Select a cyclone",
            sid_list,
            format_func=lambda sid:
                f"{name_lookup[sid]} "
                f"({season_lookup[sid]}) - {sid}"
        )

        if st.button(
            "Identify Cyclone Patterns",
            type="primary"
        ):

            result = analyze_cyclone(selected_sid)

            st.divider()

            st.subheader(
                f"{result['name']} — {result['season']}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Intensity Trend",
                result["intensity_trend"]
            )

            c2.metric(
                "Movement Direction",
                result["movement"]
            )

            c3.metric(
                "Observations",
                result["observations"]
            )

            # WIND SPEED ANALYSIS

            st.subheader("Wind Speed Pattern")

            if result["wind_change"] is not None:

                st.metric(
                    "Wind Speed Change",
                    f"{result['wind_change']:+.1f} knots"
                )

            track = result["track"]

            wind_data = track.dropna(
                subset=["WIND_SPEED"]
            ).set_index("ISO_TIME")

            if not wind_data.empty:

                st.line_chart(
                    wind_data[["WIND_SPEED"]]
                )

            # PRESSURE ANALYSIS

            st.subheader("Pressure Pattern")

            if result["pressure_change"] is not None:

                st.metric(
                    "Pressure Change",
                    f"{result['pressure_change']:+.1f} hPa"
                )

                st.write(
                    f"Pressure trend: "
                    f"**{result['pressure_trend']}**"
                )

            else:

                st.info(
                    "Insufficient pressure observations."
                )

            # MOVEMENT ANALYSIS

            st.subheader("Cyclone Movement")

            st.write(
                f"Movement direction: **{result['movement']}**"
            )

            if result["latitude_change"] is not None:

                st.write(
                    f"Latitude change: "
                    f"{result['latitude_change']:.2f}°"
                )

                st.write(
                    f"Longitude change: "
                    f"{result['longitude_change']:.2f}°"
                )

            # PREPARE CYCLONE COORDINATES

            locations = track.dropna(
                subset=["LAT", "LON"]
            )[["LAT", "LON"]].rename(
                columns={
                    "LAT": "lat",
                    "LON": "lon"
                }
            )

            # CYCLONE MOVEMENT MAP

            if not locations.empty:

                map_center_lat = locations["lat"].mean()

                map_center_lon = locations["lon"].mean()

                layers = []

                # Cyclone movement path

                if len(locations) > 1:

                    path_data = [{
                        "path": locations[
                            ["lon", "lat"]
                        ].values.tolist()
                    }]

                    layers.append(
                        pdk.Layer(
                            "PathLayer",
                            data=path_data,
                            get_path="path",
                            get_color=[255, 140, 0],
                            width_scale=20,
                            width_min_pixels=3,
                            pickable=True,
                        )
                    )

                # Cyclone observation points

                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        data=locations,
                        get_position="[lon, lat]",
                        get_fill_color=[0, 180, 255],
                        get_radius=50000,
                        radius_min_pixels=5,
                        pickable=True,
                    )
                )

                view_state = pdk.ViewState(
                    latitude=map_center_lat,
                    longitude=map_center_lon,
                    zoom=3,
                    pitch=0,
                )

                deck = pdk.Deck(
                    layers=layers,
                    initial_view_state=view_state,
                    map_style=pdk.map_styles.CARTO_DARK,
                    tooltip={
                        "text": (
                            "Longitude: {lon}\n"
                            "Latitude: {lat}"
                        )
                    },
                )

                st.pydeck_chart(
                    deck,
                    use_container_width=True
                )

            else:

                st.warning(
                    "No valid cyclone coordinates available."
                )

            # OBSERVATION HISTORY

            st.subheader(
                "Cyclone Observation History"
            )

            st.dataframe(
                track[
                    [
                        "ISO_TIME",
                        "LAT",
                        "LON",
                        "WIND_SPEED",
                        "USA_PRES",
                        "USA_SSHS"
                    ]
                ],
                use_container_width=True
            )

            st.caption(
                "Patterns are derived from historical CSV observations. "
                "They do not represent satellite cloud-shape classification."
            )

    except Exception as error:

        st.error(
            f"Pattern analysis failed: {error}"
        )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    st.set_page_config(
        page_title="Tropical Cyclone AI System",
        page_icon="🌀",
        layout="wide"
    )

    st.title(
        "🌀 AI-Based Tropical Cyclone Analysis System"
    )

    st.caption(
        "Pattern Identification • Category Classification • "
        "Intensity Prediction"
    )

    try:

        load_models()

        st.success(
            "Trained Random Forest model loaded successfully."
        )

    except Exception as error:

        st.error(
            f"Model loading failed: {error}"
        )

        st.stop()

    tab1, tab2 = st.tabs(
        [
            "Category & Intensity Prediction",
            "Pattern Identification"
        ]
    )

    with tab1:

        prediction_tab()

    with tab2:

        pattern_tab()

    st.divider()

    st.subheader("About This System")

    st.write(
        "This academic project analyzes tropical cyclone observations "
        "using machine learning and historical track data."
    )

    st.warning(
        "This is an academic project, not an official cyclone "
        "forecast or weather warning system."
    )


if __name__ == "__main__":

    main()
