"""Central configuration for paths, cyclone scales, and training settings."""

from dataclasses import dataclass
from pathlib import Path

# Base project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
LOGS_DIR = OUTPUTS_DIR / "logs"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Standard satellite image dimensions (height, width)
IMAGE_SIZE = (224, 224)
NUM_CHANNELS = 3

# Dvorak-inspired cyclone cloud pattern labels
CYCLONE_PATTERNS = [
    "Curved Band",
    "Shear",
    "Central Dense Overcast (CDO)",
    "Embedded Center",
    "Eye",
]

# Saffir-Simpson / Tropical Cyclone intensity categories (wind speed in knots)
CYCLONE_CATEGORIES = [
    "Tropical Depression (<34 kt)",
    "Tropical Storm (34-63 kt)",
    "Category 1 (64-82 kt)",
    "Category 2 (83-95 kt)",
    "Category 3 (96-112 kt)",
    "Category 4 (113-136 kt)",
    "Category 5 (>=137 kt)",
]


@dataclass(frozen=True)
class TrainingConfig:
    """Default hyperparameters for training cyclone models."""

    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-3
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42


DEFAULT_TRAIN_CONFIG = TrainingConfig()
