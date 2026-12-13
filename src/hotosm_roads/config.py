"""Configuration dataclasses and deterministic seeding utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class VectorizeConfig:
    """Parameters controlling probability-mask to MULTILINESTRING conversion."""

    prob_threshold: float = 0.40
    hysteresis_low: float = 0.25
    min_max_prob: float = 0.0
    min_total_length_m: float = 3.0
    closing_radius_m: float = 0.75
    min_component_area_px: int = 16
    min_spur_length_m: float = 3.0
    bridge_gap_m: float = 3.0
    bridge_max_angle_deg: float = 45.0
    simplify_tolerance_px: float = 1.5
    min_line_length_px: float = 3.0


@dataclass
class TrainConfig:
    """Training and inference hyperparameters."""

    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    train_csv: str = "train.csv"
    test_csv: str = "test.csv"
    images_subdir: str = "images"

    # Model
    arch: str = "unet"
    encoder_name: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    in_channels: int = 3
    use_fallback_unet: bool = False

    # Training
    seed: int = 42
    image_size: int = 512
    batch_size: int = 8
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    n_folds: int = 5
    fold: int = 0
    road_half_width_m: float = 1.0
    use_tta: bool = True

    # Loss weights: BCE + Dice + Soft-clDice
    bce_weight: float = 0.35
    dice_weight: float = 0.45
    cldice_weight: float = 0.20


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for Zindi reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(preferred: str | None = None) -> torch.device:
    """Pick the best available compute device (CUDA -> Apple MPS -> CPU)."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
