"""Streamlit dashboard for tropical cyclone pattern, category, and intensity analysis."""

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

# Ensure project root is on sys.path when running `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import CycloneClassifier, predict_category
from src.config import IMAGE_SIZE, MODELS_DIR
from src.intensity_prediction import CycloneIntensityModel, predict_intensity
from src.pattern_identification import CyclonePatternModel, predict_pattern


@st.cache_resource
def load_models() -> tuple[CyclonePatternModel, CycloneClassifier, CycloneIntensityModel, bool]:
    """Load trained checkpoints from `models/` if available, else baseline models."""
    pattern_model = CyclonePatternModel()
    classifier_model = CycloneClassifier()
    intensity_model = CycloneIntensityModel()

    checkpoints = {
        pattern_model: MODELS_DIR / "pattern_model.pt",
        classifier_model: MODELS_DIR / "classification_model.pt",
        intensity_model: MODELS_DIR / "intensity_model.pt",
    }

    loaded_all = True
    for model, path in checkpoints.items():
        if path.exists():
            model.load_state_dict(torch.load(path, map_location="cpu"))
        else:
            loaded_all = False

    return pattern_model, classifier_model, intensity_model, loaded_all


def prepare_uploaded_image(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    """Convert an uploaded image into a displayable PIL image and normalized array."""
    pil_image = Image.open(uploaded_file).convert("RGB")
    resized = pil_image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return pil_image, array


def main() -> None:
    st.set_page_config(
        page_title="Tropical Cyclone AI System",
        page_icon="🌀",
        layout="wide",
    )

    st.title("AI-Based Tropical Cyclone Analysis System")
    st.caption("Pattern Identification • Category Classification • Intensity Prediction")

    pattern_model, classifier_model, intensity_model, loaded_all = load_models()
    if not loaded_all:
        st.warning(
            "Trained checkpoints were not found in `models/`. "
            "Predictions below use untrained baseline weights for UI preview only."
        )

    uploaded_file = st.file_uploader(
        "Upload a satellite cyclone image (PNG, JPG, TIFF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )

    if uploaded_file is None:
        st.info("Upload a satellite image to inspect predicted pattern, category, and intensity.")
        return

    pil_image, image_array = prepare_uploaded_image(uploaded_file)
    pattern_pred = predict_pattern(pattern_model, image_array)
    category_pred = predict_category(classifier_model, image_array)
    intensity_pred = predict_intensity(intensity_model, image_array)

    col_img, col_results = st.columns([1, 1.3])
    with col_img:
        st.image(pil_image, caption="Uploaded Satellite Image", use_container_width=True)

    with col_results:
        st.subheader("Model Predictions")
        st.metric("Identified Cloud Pattern", pattern_pred.pattern_label, f"{pattern_pred.confidence:.1%} confidence")
        st.metric("Cyclone Category", category_pred.category_label, f"{category_pred.confidence:.1%} confidence")

        wind_col, pressure_col = st.columns(2)
        wind_col.metric("Estimated Max Wind", f"{intensity_pred.wind_speed_knots:.1f} kt")
        pressure_col.metric("Estimated Central Pressure", f"{intensity_pred.central_pressure_hpa:.1f} hPa")

        st.subheader("Category Probabilities")
        st.bar_chart(category_pred.probabilities)


if __name__ == "__main__":
    main()
