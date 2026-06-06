from __future__ import annotations

from pathlib import Path

import numpy as np


EUROSAT_CLASSES = [
    ("AnnualCrop", "annual crop"),
    ("Forest", "forest"),
    ("HerbaceousVegetation", "herbaceous vegetation"),
    ("Highway", "highway"),
    ("Industrial", "industrial area"),
    ("Pasture", "pasture"),
    ("PermanentCrop", "permanent crop"),
    ("Residential", "residential area"),
    ("River", "river"),
    ("SeaLake", "sea or lake"),
]


def _find_eurosat_base(root: Path) -> Path:
    candidates = [root, root / "2750", root / "EuroSAT", root / "EuroSAT" / "2750"]
    for candidate in candidates:
        if all((candidate / class_dir).is_dir() for class_dir, _ in EUROSAT_CLASSES):
            return candidate
    raise FileNotFoundError(
        f"Could not find EuroSAT RGB class folders under {root}. "
        "Run scripts/download.sh first."
    )


def load_eurosat(root: str | Path = "data/downloads/eurosat") -> tuple[list[Path], np.ndarray, list[str]]:
    """Load EuroSAT RGB image paths from the canonical extracted archive layout."""
    base = _find_eurosat_base(Path(root))
    paths: list[Path] = []
    labels: list[int] = []
    for class_idx, (class_dir, _) in enumerate(EUROSAT_CLASSES):
        class_paths = sorted((base / class_dir).glob("*.jpg"))
        if not class_paths:
            raise FileNotFoundError(f"No JPG files found in {base / class_dir}")
        paths.extend(class_paths)
        labels.extend([class_idx] * len(class_paths))
    classnames = [label for _, label in EUROSAT_CLASSES]
    return paths, np.asarray(labels, dtype=np.int64), classnames
