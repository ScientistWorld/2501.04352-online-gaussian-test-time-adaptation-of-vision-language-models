"""Build the development (train-side) feature files (run once; outputs are committed).

    python -m eval.train.build_assets

Writes eval/train/assets/dev_features_<backbone>.npz with
  image_features  float16 [8100, d]  frozen CLIP image embeddings, in dev_split.json order
  labels          int64   [8100]
  text_standard   float32 [10, d]    zero-shot classifier, standard prompt
  text_custom     float32 [10, d]    zero-shot classifier, custom prompt ensemble
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.clip_features import encode_images, encode_text, load_clip
from data.eurosat import BACKBONES, CLASSNAMES, PROMPTS, find_eurosat_root

ASSETS = Path(__file__).resolve().parent / "assets"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eurosat-root", default="data/downloads/eurosat")
    parser.add_argument("--clip-root", default="data/downloads/clip")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    split = json.loads((ASSETS / "dev_split.json").read_text())
    base = find_eurosat_root(args.eurosat_root)
    paths = [base / rel for rel, _ in split["images"]]
    labels = np.asarray([label for _, label in split["images"]], dtype=np.int64)

    for key, (arch, _) in BACKBONES.items():
        out = ASSETS / f"dev_features_{key}.npz"
        if out.exists() and not args.force:
            print(f"[skip] {out}")
            continue
        model, preprocess, device = load_clip(arch, args.clip_root)
        image_features = encode_images(model, preprocess, device, paths)
        np.savez(
            out,
            image_features=image_features.astype(np.float16),
            labels=labels,
            text_standard=encode_text(model, device, CLASSNAMES, PROMPTS["standard"]),
            text_custom=encode_text(model, device, CLASSNAMES, PROMPTS["custom"]),
        )
        print(f"wrote {out} {image_features.shape}")


if __name__ == "__main__":
    main()
