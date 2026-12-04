"""Cyclone cloud pattern identification and shared CNN backbone."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.config import CYCLONE_PATTERNS


class CycloneBackboneCNN(nn.Module):
    """Lightweight convolutional feature extractor for satellite cyclone imagery."""

    def __init__(self, feature_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract a compact feature vector of shape `(batch, feature_dim)`."""
        return self.projection(self.features(x))


class CyclonePatternModel(nn.Module):
    """Identifies tropical cyclone cloud organization patterns (e.g., Eye, CDO)."""

    def __init__(self, num_patterns: int = len(CYCLONE_PATTERNS), feature_dim: int = 128) -> None:
        super().__init__()
        self.backbone = CycloneBackboneCNN(feature_dim=feature_dim)
        self.head = nn.Linear(feature_dim, num_patterns)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits for each cyclone cloud pattern."""
        features = self.backbone(x)
        return self.head(features)


@dataclass
class PatternPrediction:
    """Structured output for cloud pattern identification."""

    pattern_label: str
    confidence: float
    probabilities: dict[str, float]


def image_array_to_tensor(image_array: np.ndarray) -> torch.Tensor:
    """Convert an HWC float image array `[0, 1]` into a `(1, C, H, W)` tensor."""
    if image_array.ndim != 3:
        raise ValueError(f"Expected 3D image array (H, W, C), got shape {image_array.shape}")
    chw = np.transpose(image_array, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0).float()


@torch.no_grad()
def predict_pattern(model: CyclonePatternModel, image_array: np.ndarray) -> PatternPrediction:
    """Run inference to identify the dominant cloud pattern in a cyclone image."""
    model.eval()
    tensor = image_array_to_tensor(image_array)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    best_idx = int(np.argmax(probs))
    prob_map = {label: float(prob) for label, prob in zip(CYCLONE_PATTERNS, probs)}
    return PatternPrediction(
        pattern_label=CYCLONE_PATTERNS[best_idx],
        confidence=float(probs[best_idx]),
        probabilities=prob_map,
    )
