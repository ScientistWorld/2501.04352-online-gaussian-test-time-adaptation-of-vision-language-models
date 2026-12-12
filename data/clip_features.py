"""Frozen CLIP feature extraction used to build the benchmark's feature files.

Image and text embeddings are L2-normalised.  A prompt ensemble is averaged
over normalised per-prompt embeddings and normalised again (as in the OGA
code).  Only the asset builders call this; methods receive the features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class _ImageFiles(Dataset):
    def __init__(self, paths: list[Path], preprocess) -> None:
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.preprocess(image.convert("RGB"))


def load_clip(arch: str, download_root: str = "data/downloads/clip"):
    import clip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(arch, device=device, download_root=download_root)
    model.eval()
    return model, preprocess, device


@torch.no_grad()
def encode_images(model, preprocess, device, paths: list[Path], batch_size: int = 256, num_workers: int = 2) -> np.ndarray:
    loader = DataLoader(_ImageFiles(paths, preprocess), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = []
    for batch in loader:
        feats = model.encode_image(batch.to(device)).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        out.append(feats.cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def encode_text(model, device, classnames: list[str], templates: list[str]) -> np.ndarray:
    import clip

    per_class = []
    for name in classnames:
        tokens = clip.tokenize([t.format(name) for t in templates]).to(device)
        emb = model.encode_text(tokens).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        mean = emb.mean(dim=0)
        per_class.append(mean / mean.norm())
    return torch.stack(per_class).cpu().numpy().astype(np.float32)
