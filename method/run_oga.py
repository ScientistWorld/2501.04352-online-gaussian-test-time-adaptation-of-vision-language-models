from __future__ import annotations

import argparse
import json
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.cifar10 import load_cifar10_test
from data.eurosat import load_eurosat
from method.oga_core import OnlineGaussianAdapter


PROMPTS = {
    "cifar10": ["a photo of a {}."],
    "eurosat": ["a centered satellite photo of {}."],
}

EUROSAT_CUSTOM_PROMPTS = [
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
]


def experiment_slug(dataset: str, clip_arch: str, prompt_mode: str = "standard") -> str:
    arch = clip_arch.lower().replace("/", "").replace("-", "_")
    suffix = "" if prompt_mode == "standard" else f"_{prompt_mode}_prompts"
    return f"{dataset}_otta_{arch}{suffix}"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ImageSourceDataset(Dataset):
    def __init__(self, sources: list[Path] | np.ndarray, preprocess) -> None:
        self.sources = sources
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, index: int) -> torch.Tensor:
        source = self.sources[index]
        if isinstance(source, (str, Path)):
            with Image.open(source) as image:
                return self.preprocess(image.convert("RGB"))
        return self.preprocess(Image.fromarray(source))


def encode_text(model: torch.nn.Module, classnames: list[str], prompts: list[str], device: torch.device) -> torch.Tensor:
    per_prompt_features = []
    with torch.no_grad():
        for prompt in prompts:
            tokens = clip.tokenize([prompt.format(name) for name in classnames]).to(device)
            text_features = model.encode_text(tokens).float()
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            per_prompt_features.append(text_features)
    text_features = torch.stack(per_prompt_features, dim=0).mean(dim=0)
    return text_features / text_features.norm(dim=-1, keepdim=True)


def prompts_for(dataset: str, prompt_mode: str) -> list[str]:
    if dataset == "eurosat" and prompt_mode == "custom":
        return EUROSAT_CUSTOM_PROMPTS
    return PROMPTS[dataset]


def load_dataset(args: argparse.Namespace) -> tuple[list[Path] | np.ndarray, np.ndarray, list[str], str, list[str]]:
    if args.dataset == "eurosat":
        image_sources, labels_np, classnames = load_eurosat(args.data_root)
        return image_sources, labels_np, classnames, "EuroSAT RGB", prompts_for(args.dataset, args.prompt_mode)
    images, labels_np, classnames = load_cifar10_test(args.data_root)
    return images, labels_np, classnames, "CIFAR-10 test", prompts_for(args.dataset, args.prompt_mode)


def compute_or_load_features(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    feature_path = Path(args.feature_cache)
    if feature_path.exists() and not args.refresh_features:
        data = np.load(feature_path)
        return (
            torch.from_numpy(data["image_features"]).float(),
            torch.from_numpy(data["labels"]).long(),
            torch.from_numpy(data["text_features"]).float(),
        )

    image_sources, labels_np, classnames, _, prompts = load_dataset(args)
    model, preprocess = clip.load(args.clip_arch, device=device, download_root=args.clip_download_root)
    model.eval()
    text_features = encode_text(model, classnames, prompts, device)

    if args.reuse_image_feature_cache:
        cached = np.load(args.reuse_image_feature_cache)
        image_features = torch.from_numpy(cached["image_features"]).float()
        labels = torch.from_numpy(cached["labels"]).long()
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            feature_path,
            image_features=image_features.numpy(),
            labels=labels.numpy(),
            text_features=text_features.cpu().numpy(),
            classnames=np.asarray(classnames),
            prompts=np.asarray(prompts),
            clip_arch=args.clip_arch,
            dataset=args.dataset,
            prompt_mode=args.prompt_mode,
        )
        return image_features, labels, text_features.cpu()

    dataset = ImageSourceDataset(image_sources, preprocess)
    loader = DataLoader(dataset, batch_size=args.feature_batch_size, shuffle=False, num_workers=args.num_workers)
    encoded = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Encoding {args.dataset} images"):
            feats = model.encode_image(batch.to(device)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            encoded.append(feats.cpu())
    image_features = torch.cat(encoded, dim=0)
    labels = torch.from_numpy(labels_np).long()
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feature_path,
        image_features=image_features.numpy(),
        labels=labels.numpy(),
        text_features=text_features.cpu().numpy(),
        classnames=np.asarray(classnames),
        prompts=np.asarray(prompts),
        clip_arch=args.clip_arch,
        dataset=args.dataset,
        prompt_mode=args.prompt_mode,
    )
    return image_features, labels, text_features.cpu()


def run_zero_shot(
    image_features: torch.Tensor,
    labels: torch.Tensor,
    text_features: torch.Tensor,
    temperature: float,
) -> dict:
    logits = temperature * image_features @ text_features.T
    probs = logits.softmax(dim=-1)
    predictions = probs.argmax(dim=-1)
    accuracy = (predictions == labels).float().mean().item()
    return {"accuracy": accuracy, "per_run_accuracy": [accuracy], "eta10": accuracy}


def expected_tail_accuracy(per_run: list[float], tail_fraction: float = 0.10) -> float:
    values = sorted(per_run)
    count = max(1, int(np.ceil(len(values) * tail_fraction)))
    return float(np.mean(values[:count]))


def run_oga(
    image_features: torch.Tensor,
    labels: torch.Tensor,
    text_features: torch.Tensor,
    args: argparse.Namespace,
) -> dict:
    logits = args.temperature * image_features @ text_features.T
    zero_shot_probs = logits.softmax(dim=-1)
    zero_shot_labels = zero_shot_probs.argmax(dim=-1)
    master_rng = np.random.default_rng(args.master_seed)
    stream_seeds = master_rng.choice(10_000 * args.runs, size=args.runs, replace=False)
    per_run_accuracy = []

    for run_idx, seed in enumerate(tqdm(stream_seeds, desc="OGA streams")):
        rng = np.random.default_rng(int(seed))
        order = torch.from_numpy(rng.permutation(image_features.shape[0])).long()
        adapter = OnlineGaussianAdapter(
            text_features,
            cache_size=args.cache_size,
            precision=args.precision,
        )
        predictions = []
        run_labels = []
        for start in range(0, image_features.shape[0], args.batch_size):
            idx = order[start : start + args.batch_size]
            batch_features = image_features[idx]
            batch_probs = zero_shot_probs[idx]
            adapter.update_memory(batch_features, batch_probs, zero_shot_labels[idx])
            posterior = adapter.map_probs(batch_probs, adapter.gaussian_log_probs(batch_features), nu=args.nu)
            predictions.append(posterior.argmax(dim=-1))
            run_labels.append(labels[idx])
        pred = torch.cat(predictions)
        lab = torch.cat(run_labels)
        acc = (pred == lab).float().mean().item()
        per_run_accuracy.append(acc)
        print(f"run={run_idx} seed={int(seed)} accuracy={acc:.4f}")

    return {
        "accuracy": float(np.mean(per_run_accuracy)),
        "eta10": expected_tail_accuracy(per_run_accuracy),
        "std": float(np.std(per_run_accuracy, ddof=0)),
        "per_run_accuracy": per_run_accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["eurosat", "cifar10"], default="eurosat")
    parser.add_argument("--method", choices=["zero_shot", "oga", "both"], default="both")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--clip-download-root", default="data/downloads/clip")
    parser.add_argument("--clip-arch", default="ViT-B/16")
    parser.add_argument("--prompt-mode", choices=["standard", "custom"], default="standard")
    parser.add_argument("--feature-cache", default=None)
    parser.add_argument(
        "--reuse-image-feature-cache",
        default=None,
        help="Reuse image_features and labels from an existing cache while recomputing text features.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--refresh-features", action="store_true")
    parser.add_argument("--feature-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-size", type=int, default=8)
    parser.add_argument("--nu", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=100.0)
    parser.add_argument("--precision", choices=["ridge_moore_penrose", "ridge", "moore_penrose"], default="ridge_moore_penrose")
    parser.add_argument("--master-seed", type=int, default=42)
    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = "data/downloads/eurosat" if args.dataset == "eurosat" else "data/downloads/cifar-10-batches-py"
    if args.feature_cache is None:
        suffix = "" if args.prompt_mode == "standard" else f"_{args.prompt_mode}_prompts"
        args.feature_cache = f"checkpoints/features/{args.dataset}_clip_{args.clip_arch.lower().replace('/', '').replace('-', '_')}{suffix}.npz"
    if args.output is None:
        args.output = f"outputs/{experiment_slug(args.dataset, args.clip_arch, args.prompt_mode)}/results.json"

    device = _device()
    _, _, _, dataset_name, prompts = load_dataset(args)
    image_features, labels, text_features = compute_or_load_features(args, device)
    image_features = image_features.to(device)
    labels = labels.to(device)
    text_features = text_features.to(device)
    results = {
        "experiment": experiment_slug(args.dataset, args.clip_arch, args.prompt_mode),
        "dataset": dataset_name,
        "clip_arch": args.clip_arch,
        "prompt_mode": args.prompt_mode,
        "prompts": prompts,
        "batch_size": args.batch_size,
        "cache_size": args.cache_size,
        "nu": args.nu,
        "precision": args.precision,
        "temperature": args.temperature,
        "runs": args.runs,
        "methods": {},
    }
    if args.method in {"zero_shot", "both"}:
        results["methods"]["zero_shot"] = run_zero_shot(image_features, labels, text_features, args.temperature)
    if args.method in {"oga", "both"}:
        results["methods"]["oga"] = run_oga(image_features, labels, text_features, args)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
