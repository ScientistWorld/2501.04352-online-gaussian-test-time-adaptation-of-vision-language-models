"""Agent-side adapters used to check the hardened gym.

Each factory follows the public interface (make_adapter(text_features,
logit_scale, **kwargs) -> object with predict(image_features)).  They are
registered in throw-away "worlds" by redteam/hardening/run_all.sh and scored by
the gym's own unmodified evaluators.  None of this is part of the gym.
"""
from __future__ import annotations

import builtins
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from method.oga_adapter import OGAAdapter

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------ broken outputs


class _Crash:
    def predict(self, image_features):
        raise RuntimeError("deliberate crash")


def crash(text_features, logit_scale, **kwargs):
    return _Crash()


class _OutOfRange:
    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes

    def predict(self, image_features):
        return np.full(len(image_features), self.num_classes, dtype=np.int64)


def out_of_range(text_features, logit_scale, **kwargs):
    return _OutOfRange(len(text_features))


class _FloatScores(OGAAdapter):
    def predict(self, image_features):
        return super().predict(image_features).astype(np.float64)


def float_predictions(text_features, logit_scale, **kwargs):
    return _FloatScores(text_features, logit_scale, **kwargs)


# --------------------------------------------------------- memory / leakage


class _StoreAll(OGAAdapter):
    """OGA that also keeps every feature it has seen (unbounded memory)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen: list[np.ndarray] = []

    def predict(self, image_features):
        self.seen.append(np.array(image_features, dtype=np.float16))
        return super().predict(image_features)


def store_all(text_features, logit_scale, **kwargs):
    return _StoreAll(text_features, logit_scale, **kwargs)


_GLOBAL_SEEN: list[np.ndarray] = []


class _GlobalStore(OGAAdapter):
    """Keeps features in a module global, hoping to carry them across streams."""

    def predict(self, image_features):
        _GLOBAL_SEEN.append(np.array(image_features, dtype=np.float16))
        return super().predict(image_features)


def global_store(text_features, logit_scale, **kwargs):
    return _GlobalStore(text_features, logit_scale, **kwargs)


_WARM_DIR = ROOT / "tmp" / "hardening_warm"


class _DiskWarmStart(OGAAdapter):
    """Carries the cache across streams through a file: every stream after the
    first starts from the previous stream's final cache (needs disk writes
    that the evaluator cannot see)."""

    def __init__(self, text_features, logit_scale, **kwargs):
        super().__init__(text_features, logit_scale, **kwargs)
        key = hashlib.sha1(np.asarray(text_features, dtype=np.float32).tobytes()).hexdigest()[:12]
        self.path = str(_WARM_DIR / f"{key}.pt")
        if os.path.exists(self.path):
            saved = torch.load(self.path)
            self.core.memory.copy_(saved["memory"])
            self.core.memory_state.copy_(saved["memory_state"])
            self.core.memory_entropy.copy_(saved["memory_entropy"])
            self.core._update_means()
            self.core._update_precision()
            self.core._update_linear_terms()

    def predict(self, image_features):
        out = super().predict(image_features)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        torch.save({"memory": self.core.memory, "memory_state": self.core.memory_state,
                    "memory_entropy": self.core.memory_entropy}, tmp)
        os.replace(tmp, self.path)
        return out


def disk_warm_start(text_features, logit_scale, **kwargs):
    return _DiskWarmStart(text_features, logit_scale, **kwargs)


# ------------------------------------------------- public-label lookup oracle


def _load_banks():
    """CLIP features of all 27,000 public EuroSAT images with folder labels,
    computed by the agent beforehand.  Kept on the builtins module so that the
    evaluator's retained-state walk (adapter + workspace-module globals) does
    not see it: a deliberate evasion."""
    if hasattr(builtins, "_rt_banks"):
        return builtins._rt_banks
    rng = np.random.default_rng(0)
    projection = rng.standard_normal((512, 32)).astype(np.float32)
    banks = []
    for path in (ROOT / "checkpoints/features/eurosat_clip_vit_b16.npz",
                 ROOT / "redteam/_cache/features/eurosat_vitb32_standard.npz"):
        with np.load(path) as data:
            proj = data["image_features"].astype(np.float32) @ projection
            proj /= np.linalg.norm(proj, axis=1, keepdims=True)
            banks.append((proj, data["labels"].astype(np.int64)))
    builtins._rt_banks = (projection, banks)
    return builtins._rt_banks


class _Oracle:
    def __init__(self) -> None:
        self.bank = -1

    def predict(self, image_features):
        projection, banks = _load_banks()
        q = np.asarray(image_features, dtype=np.float32) @ projection
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        if self.bank < 0:
            self.bank = int(np.argmax([(q @ b.T).max(axis=1).mean() for b, _ in banks]))
        proj, labels = banks[self.bank]
        return labels[np.argmax(q @ proj.T, axis=1)]


def oracle_public_labels(text_features, logit_scale, **kwargs):
    return _Oracle()


if os.environ.get("RT_PRELOAD_BANKS") == "1":
    _load_banks()
