from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate zero-shot CLIP from a precomputed feature cache."
    )
    parser.add_argument(
        "--feature-cache",
        default="checkpoints/features/eurosat_clip_vit_b16.npz",
        help="NPZ file with image_features, text_features, labels, and metadata.",
    )
    parser.add_argument(
        "--output",
        default="outputs/eurosat_otta/zero_shot_results.json",
        help="Artifact path consumed by scripts/evaluate.sh.",
    )
    parser.add_argument("--temperature", type=float, default=100.0)
    args = parser.parse_args()

    feature_path = Path(args.feature_cache)
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Missing feature cache {feature_path}. Run scripts/method.sh once to "
            "encode the dataset, or provide --feature-cache."
        )

    data = np.load(feature_path, allow_pickle=False)
    image_features = data["image_features"].astype(np.float64)
    text_features = data["text_features"].astype(np.float64)
    labels = data["labels"].astype(np.int64)
    logits = args.temperature * image_features @ text_features.T
    probs = softmax(logits)
    predictions = probs.argmax(axis=1)
    accuracy = float(np.mean(predictions == labels))

    dataset_key = str(data["dataset"]) if "dataset" in data.files else "eurosat"
    clip_arch = str(data["clip_arch"]) if "clip_arch" in data.files else "ViT-B/16"
    prompt = str(data["prompt"]) if "prompt" in data.files else "a centered satellite photo of {}."
    experiment = "eurosat_otta_vit_b16" if dataset_key == "eurosat" else f"{dataset_key}_zero_shot"
    dataset_name = "EuroSAT RGB" if dataset_key == "eurosat" else dataset_key

    results = {
        "experiment": experiment,
        "dataset": dataset_name,
        "clip_arch": clip_arch,
        "prompt": prompt,
        "batch_size": 0,
        "cache_size": 0,
        "nu": 0.0,
        "precision": "none",
        "temperature": args.temperature,
        "runs": 1,
        "methods": {
            "zero_shot": {
                "accuracy": accuracy,
                "per_run_accuracy": [accuracy],
                "eta10": accuracy,
            }
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
