"""Shared helpers: seeding and device handling."""

import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """Fix Python, NumPy and torch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """Return the training device. ``prefer`` is "auto", "cuda" or "cpu"."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no GPU is available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
