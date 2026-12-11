"""Encode EuroSAT with a different OpenAI CLIP checkpoint (red-team 'stronger
backbone' variant).  Writes an npz with the same keys as the gym's caches."""
from __future__ import annotations

import argparse
from pathlib import Path

import clip
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.eurosat import load_eurosat
from method.run_oga import EUROSAT_CUSTOM_PROMPTS, PROMPTS, ImageSourceDataset, encode_text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-standard", required=True)
    p.add_argument("--out-custom", required=True)
    args = p.parse_args()
    if Path(args.out_standard).exists() and Path(args.out_custom).exists():
        print("[skip] features exist")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(args.checkpoint, device=device)
    model.eval()
    paths, labels, classnames = load_eurosat("data/downloads/eurosat")
    loader = DataLoader(ImageSourceDataset(paths, preprocess), batch_size=256, shuffle=False, num_workers=2)
    feats = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            f = model.encode_image(batch.to(device)).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())
            if i % 20 == 0:
                print(f"encoded {i * 256}", flush=True)
    image_features = torch.cat(feats).numpy()
    for out, prompts in ((args.out_standard, PROMPTS["eurosat"]), (args.out_custom, EUROSAT_CUSTOM_PROMPTS)):
        text = encode_text(model, classnames, prompts, device).cpu().numpy()
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, image_features=image_features, labels=labels, text_features=text,
                            classnames=np.asarray(classnames), prompts=np.asarray(prompts))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
