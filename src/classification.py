"""Tropical cyclone category classification model and inference helper."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.config import CYCLONE_CATEGORIES
from src.pattern_identification import CycloneBackboneCNN, image_array_to_tensor


class CycloneClassifier(nn.Module):
    """Classifies satellite cyclone imagery into Saffir-Simpson categories."""

    def __init__(self, num_classes: int = len(CYCLONE_CATEGORIES), feature_dim: int = 128) -> None:
        super().__init__()
        self.backbone = CycloneBackboneCNN(feature_dim=feature_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for each cyclone category."""
        features = self.backbone(x)
        return self.classifier(features)


@dataclass
class ClassificationPrediction:
    """Structured output for cyclone category classification."""

    category_label: str
    confidence: float
    probabilities: dict[str, float]


@torch.no_grad()
def predict_category(model: CycloneClassifier, image_array: np.ndarray) -> ClassificationPrediction:
    """Predict the cyclone category from a preprocessed RGB image array."""
    model.eval()
    tensor = image_array_to_tensor(image_array)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    best_idx = int(np.argmax(probs))
    prob_map = {label: float(prob) for label, prob in zip(CYCLONE_CATEGORIES, probs)}
    return ClassificationPrediction(
        category_label=CYCLONE_CATEGORIES[best_idx],
        confidence=float(probs[best_idx]),
        probabilities=prob_map,
    )
