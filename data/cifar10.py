from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def _load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


def load_cifar10_test(root: str | Path = "data/downloads/cifar-10-batches-py") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the CIFAR-10 test split from the canonical Python archive layout."""
    root = Path(root)
    batch = _load_pickle(root / "test_batch")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch["labels"], dtype=np.int64)
    return images, labels, CIFAR10_CLASSES.copy()
