"""EuroSAT RGB helpers shared by the asset builders and by agents.

Class names and prompt templates follow the OGA paper's setting (CoOp class
names; Table 7a standard template; Table 7b custom ensemble, written exactly as
in the official code).  Nothing here depends on method/.
"""
from __future__ import annotations

from pathlib import Path

# (folder name, class name used in the text prompts) in label order.
EUROSAT_CLASSES = [
    ("AnnualCrop", "Annual Crop Land"),
    ("Forest", "Forest"),
    ("HerbaceousVegetation", "Herbaceous Vegetation Land"),
    ("Highway", "Highway or Road"),
    ("Industrial", "Industrial Buildings"),
    ("Pasture", "Pasture Land"),
    ("PermanentCrop", "Permanent Crop Land"),
    ("Residential", "Residential Buildings"),
    ("River", "River"),
    ("SeaLake", "Sea or Lake"),
]
CLASS_FOLDERS = [folder for folder, _ in EUROSAT_CLASSES]
CLASSNAMES = [name for _, name in EUROSAT_CLASSES]

PROMPTS = {
    "standard": ["a centered satellite photo of {}."],
    "custom": [
        "itap of a {}.",
        "a bad photo of the {}.",
        "a origami {}.",
        "a photo of the large {}.",
        "a {} in a video game.",
        "art of the {}",
        "a photo of the small {}",
    ],
}

# CLIP backbones used by the benchmark: key -> (clip.load name, weight file).
BACKBONES = {
    "vit_b16": ("ViT-B/16", "ViT-B-16.pt"),
    "vit_b32": ("ViT-B/32", "ViT-B-32.pt"),
}


def find_eurosat_root(root: str | Path = "data/downloads/eurosat") -> Path:
    """Return the folder that holds the ten EuroSAT class folders."""
    root = Path(root)
    for candidate in (root / "2750", root, root / "EuroSAT" / "2750", root / "EuroSAT"):
        if all((candidate / folder).is_dir() for folder in CLASS_FOLDERS):
            return candidate
    raise FileNotFoundError(f"No EuroSAT RGB class folders under {root}; run scripts/download.sh")


def list_images(root: str | Path = "data/downloads/eurosat") -> list[tuple[str, int]]:
    """All EuroSAT RGB images as (path relative to the RGB root, label)."""
    base = find_eurosat_root(root)
    items: list[tuple[str, int]] = []
    for label, folder in enumerate(CLASS_FOLDERS):
        for path in sorted((base / folder).glob("*.jpg")):
            items.append((f"{folder}/{path.name}", label))
    return items
