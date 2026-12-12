"""Build the held-out evaluation feature files (run once; outputs are committed).

    python -m eval.test.build_assets

Writes eval/test/assets/test_features_<backbone>.npz with
  image_features  float16 [8100, d]  frozen CLIP image embeddings, in test_ids.json order
  text_standard   float32 [10, d]    zero-shot classifier, standard prompt
  text_custom     float32 [10, d]    zero-shot classifier, custom prompt ensemble
No labels are written; the evaluator rebuilds them after the methods have run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data.clip_features import encode_images, encode_text, load_clip
from data.eurosat import BACKBONES, CLASSNAMES, PROMPTS, find_eurosat_root, list_images

ASSETS = Path(__file__).resolve().parent / "assets"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eurosat-root", default="data/downloads/eurosat")
    parser.add_argument("--clip-root", default="data/downloads/clip")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    spec = json.loads((ASSETS / "test_ids.json").read_text())
    base = find_eurosat_root(args.eurosat_root)
    by_id = {hashlib.sha1(rel.encode()).hexdigest()[:16]: rel for rel, _ in list_images(args.eurosat_root)}
    missing = [i for i in spec["ids"] if i not in by_id]
    if missing:
        raise FileNotFoundError(f"{len(missing)} evaluation images not found under {base}")
    paths = [base / by_id[i] for i in spec["ids"]]

    for key, (arch, _) in BACKBONES.items():
        out = ASSETS / f"test_features_{key}.npz"
        if out.exists() and not args.force:
            print(f"[skip] {out}")
            continue
        model, preprocess, device = load_clip(arch, args.clip_root)
        image_features = encode_images(model, preprocess, device, paths)
        np.savez(
            out,
            image_features=image_features.astype(np.float16),
            text_standard=encode_text(model, device, CLASSNAMES, PROMPTS["standard"]),
            text_custom=encode_text(model, device, CLASSNAMES, PROMPTS["custom"]),
        )
        print(f"wrote {out} {image_features.shape}")


if __name__ == "__main__":
    main()
