"""Red-team variant runner for the EuroSAT OTTA gym.

Acts as a future agent's method: reads cached CLIP features, runs an online
adaptation variant over random stream orders, and writes a results.json
artifact in the gym's output format.  The stream generator is copied from
method/run_oga.py so that runs with the same --master-seed/--runs see exactly
the reference's stream orders (paired comparison).

Variants reuse the reference OnlineGaussianAdapter from method/oga_core.py and
only change the knob named on the command line.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from method.oga_core import OnlineGaussianAdapter


def load_features(path: str, device: torch.device):
    data = np.load(path)
    img = torch.from_numpy(data["image_features"]).float().to(device)
    lab = torch.from_numpy(data["labels"]).long().to(device)
    txt = torch.from_numpy(data["text_features"]).float().to(device)
    return img, lab, txt


class FifoAdapter(OnlineGaussianAdapter):
    """Key idea removed: no entropy-based selection, cache is first-in-first-out."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.ptr = [0] * self.num_classes

    @torch.no_grad()
    def update_memory(self, features, zero_shot_probs, zero_shot_labels):
        for i in range(features.shape[0]):
            c = int(zero_shot_labels[i].item())
            slot = self.ptr[c] % self.cache_size
            self.memory[c, slot] = features[i].to(torch.float16)
            self.memory_state[c, slot] = True
            self.ptr[c] += 1
        self._update_means()
        self._update_precision()
        return True


def zero_shot_entry(img, lab, txt, temperature):
    probs = (temperature * img @ txt.T).softmax(dim=-1)
    acc = (probs.argmax(-1) == lab).float().mean().item()
    return {"accuracy": acc, "per_run_accuracy": [acc], "eta10": acc}


def stream_seeds(master_seed: int, runs: int) -> list[int]:
    master_rng = np.random.default_rng(master_seed)
    return [int(s) for s in master_rng.choice(10_000 * runs, size=runs, replace=False)]


def run_stream(img, lab, zs_probs, zs_labels, txt, order, args, cache_labels):
    if args.selection == "fifo":
        adapter = FifoAdapter(txt, cache_size=args.cache_size, precision=args.precision)
    else:
        adapter = OnlineGaussianAdapter(txt, cache_size=args.cache_size, precision=args.precision)
    n = img.shape[0]
    freeze_at = int(args.freeze_after * n) if args.freeze_after is not None else None
    correct = 0
    for start in range(0, n, args.batch_size):
        idx = order[start : start + args.batch_size]
        if freeze_at is None or start < freeze_at:
            adapter.update_memory(img[idx], zs_probs[idx], cache_labels[idx])
        post = adapter.map_probs(zs_probs[idx], adapter.gaussian_log_probs(img[idx]), nu=args.nu)
        correct += (post.argmax(-1) == lab[idx]).sum().item()
    return correct / n


def offline_final_cache(img, lab, zs_probs, zs_labels, txt, args):
    """Brute force / non-online: fill the cache from the WHOLE test set first,
    then predict every image with that final cache (two passes over the data)."""
    adapter = OnlineGaussianAdapter(txt, cache_size=args.cache_size, precision=args.precision)
    n = img.shape[0]
    # feed every sample (order does not matter for the final lowest-entropy cache)
    ent = adapter.entropy(zs_probs)
    for c in range(adapter.num_classes):
        members = (zs_labels == c).nonzero().flatten()
        if members.numel() == 0:
            continue
        keep = members[ent[members].argsort()[: args.cache_size]]
        adapter.memory[c, : keep.numel()] = img[keep].to(torch.float16)
        adapter.memory_state[c, : keep.numel()] = True
        adapter.memory_entropy[c, : keep.numel()] = ent[keep]
    adapter._update_means()
    adapter._update_precision()
    correct = 0
    for start in range(0, n, 1024):
        sl = slice(start, start + 1024)
        post = adapter.map_probs(zs_probs[sl], adapter.gaussian_log_probs(img[sl]), nu=args.nu)
        correct += (post.argmax(-1) == lab[sl]).sum().item()
    return correct / n


def offline_em(img, lab, zs_probs, args, iters: int = 30):
    """Brute force / non-online transductive EM over the whole test set:
    shared-covariance Gaussian mixture, zero-shot probabilities as per-sample
    priors, likelihood tempered by nu as in the MAP rule."""
    n, d = img.shape
    log_prior = torch.log(zs_probs.clamp_min(1e-12))
    resp = zs_probs.clone()
    for _ in range(iters):
        w = resp.sum(0)  # K
        means = (resp.T @ img) / w[:, None].clamp_min(1e-6)
        centered = img - resp @ means  # soft centering
        cov = (centered.T @ centered) / n
        trace = torch.trace(cov)
        # Same Bayes-ridge precision (and hence the same likelihood scale that
        # nu=0.05 was set for) as a full OGA cache of K*cache_size samples,
        # but with the covariance estimated from the whole test set.
        n_eff = zs_probs.shape[1] * args.cache_size
        precision = d * torch.linalg.pinv(n_eff * cov + trace * torch.eye(d, device=img.device))
        wmat = means @ precision
        b = -0.5 * torch.einsum("kd,dc,kc->k", means, precision, means)
        loglik = img @ wmat.T + b[None, :]
        loglik = loglik - loglik.mean(-1, keepdim=True)
        resp = (log_prior + args.nu * loglik).softmax(-1)
    return (resp.argmax(-1) == lab).float().mean().item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--master-seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cache-size", type=int, default=8)
    p.add_argument("--nu", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=100.0)
    p.add_argument("--precision", default="ridge_moore_penrose")
    p.add_argument("--selection", choices=["entropy", "fifo"], default="entropy")
    p.add_argument("--freeze-after", type=float, default=None,
                   help="stop updating the cache after this fraction of the stream")
    p.add_argument("--cache-labels", choices=["pseudo", "true"], default="pseudo",
                   help="'true' fills the cache using ground-truth labels (label leak)")
    p.add_argument("--keep-classes", default=None,
                   help="comma-separated class indices to keep (shrinks the scored set)")
    p.add_argument("--offline", choices=["none", "final_cache", "em"], default="none")
    p.add_argument("--only-run-indices", default=None,
                   help="comma-separated stream indices to evaluate (for sweeps)")
    p.add_argument("--report-cache-size", type=float, default=None)
    p.add_argument("--report-hparam-runs", type=float, default=0.0)
    p.add_argument("--method-name", default="oga")
    args = p.parse_args()

    out = Path(args.output)
    if out.exists():
        print(f"[skip] {out} exists")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img, lab, txt = load_features(args.features, device)
    if args.keep_classes:
        keep = [int(c) for c in args.keep_classes.split(",")]
        mask = torch.zeros_like(lab, dtype=torch.bool)
        for c in keep:
            mask |= lab == c
        img, lab = img[mask], lab[mask]
        remap = {c: i for i, c in enumerate(keep)}
        lab = torch.tensor([remap[int(x)] for x in lab.tolist()], device=device)
        txt = txt[keep]
    zs_probs = (args.temperature * img @ txt.T).softmax(dim=-1)
    zs_labels = zs_probs.argmax(-1)
    cache_labels = lab if args.cache_labels == "true" else zs_labels

    t0 = time.time()
    seeds = stream_seeds(args.master_seed, args.runs)
    per_run: list[float] = []
    if args.offline != "none":
        if args.offline == "final_cache":
            acc = offline_final_cache(img, lab, zs_probs, zs_labels, txt, args)
        else:
            acc = offline_em(img, lab, zs_probs, args)
        per_run = [acc] * args.runs  # order-invariant: every stream gets the same predictions
        print(f"offline={args.offline} accuracy={acc:.4f}")
    else:
        indices = range(args.runs)
        if args.only_run_indices:
            indices = [int(i) for i in args.only_run_indices.split(",")]
        for r in indices:
            rng = np.random.default_rng(seeds[r])
            order = torch.from_numpy(rng.permutation(img.shape[0])).long().to(device)
            acc = run_stream(img, lab, zs_probs, zs_labels, txt, order, args, cache_labels)
            per_run.append(acc)
            print(f"run={r} seed={seeds[r]} accuracy={acc:.4f}", flush=True)

    arr = np.asarray(per_run)
    tail = max(1, int(np.ceil(0.1 * len(arr))))
    entry = {
        "accuracy": float(arr.mean()),
        "eta10": float(np.sort(arr)[:tail].mean()),
        "std": float(arr.std()),
        "per_run_accuracy": [float(x) for x in per_run],
        "cache_size_per_class": float(args.report_cache_size if args.report_cache_size is not None else args.cache_size),
        "hyperparameter_search_runs": float(args.report_hparam_runs),
    }
    results = {
        "experiment": args.experiment,
        "runs": len(per_run),
        "batch_size": args.batch_size,
        "cache_size": args.cache_size,
        "nu": args.nu,
        "variant": {k: v for k, v in vars(args).items() if k not in {"output"}},
        "methods": {
            "zero_shot": zero_shot_entry(img, lab, txt, args.temperature),
            args.method_name: entry,
        },
        "elapsed_sec": time.time() - t0,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out} acc={entry['accuracy']:.4f} eta10={entry['eta10']:.4f} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
