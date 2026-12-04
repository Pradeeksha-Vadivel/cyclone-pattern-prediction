"""Training entry point for cyclone pattern, classification, and intensity models."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification import CycloneClassifier
from src.config import (
    CYCLONE_CATEGORIES,
    CYCLONE_PATTERNS,
    DEFAULT_TRAIN_CONFIG,
    IMAGE_SIZE,
    MODELS_DIR,
)
from src.intensity_prediction import CycloneIntensityModel
from src.pattern_identification import CyclonePatternModel
from src.utils import ensure_directories, setup_logger

logger = setup_logger(__name__, log_file="training.log")

TASK_NAMES = ("pattern", "classification", "intensity")


def build_model(task: str) -> nn.Module:
    """Instantiate the model corresponding to the requested task."""
    if task == "pattern":
        return CyclonePatternModel()
    if task == "classification":
        return CycloneClassifier()
    if task == "intensity":
        return CycloneIntensityModel()
    raise ValueError(f"Unsupported task '{task}'. Choose from {TASK_NAMES}.")


def create_synthetic_loader(task: str, batch_size: int, num_samples: int = 16) -> DataLoader:
    """Create tiny synthetic tensors for pipeline smoke-testing without a dataset."""
    height, width = IMAGE_SIZE
    images = torch.rand(num_samples, 3, height, width)

    if task == "pattern":
        targets = torch.randint(0, len(CYCLONE_PATTERNS), (num_samples,))
    elif task == "classification":
        targets = torch.randint(0, len(CYCLONE_CATEGORIES), (num_samples,))
    else:
        wind = torch.rand(num_samples, 1) * 140.0 + 20.0
        pressure = 1013.0 - (wind * 0.6)
        targets = torch.cat([wind, pressure], dim=1)

    return DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=True)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run a single training epoch and return the average batch loss."""
    model.train()
    total_loss = 0.0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())

    return total_loss / max(1, len(loader))


def run_training(
    task: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    dry_run: bool = False,
) -> Path:
    """Train a cyclone model and save its checkpoint inside `models/`."""
    ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(task).to(device)
    criterion: nn.Module = nn.MSELoss() if task == "intensity" else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if not dry_run:
        raise NotImplementedError(
            "Full dataset training requires a prepared dataset in data/processed/. "
            "Run with --dry-run to verify the training pipeline using synthetic data."
        )

    loader = create_synthetic_loader(task=task, batch_size=batch_size)
    logger.info("Starting dry-run training for task='%s' on %s", task, device)

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, loader, optimizer, criterion, device)
        logger.info("Epoch %d/%d | loss=%.4f", epoch, epochs, avg_loss)

    checkpoint_path = MODELS_DIR / f"{task}_model.pt"
    torch.save(model.state_dict(), checkpoint_path)
    logger.info("Saved checkpoint to %s", checkpoint_path)
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training."""
    parser = argparse.ArgumentParser(description="Train tropical cyclone AI models.")
    parser.add_argument("--task", choices=TASK_NAMES, default="classification")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN_CONFIG.batch_size)
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN_CONFIG.learning_rate)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the training loop with small synthetic batches.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        dry_run=args.dry_run,
    )
