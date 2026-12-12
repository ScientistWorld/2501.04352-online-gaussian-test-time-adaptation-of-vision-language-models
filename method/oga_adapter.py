"""Online adapter entry point for the paper's method (OGA).

Registered for evaluation by ``outputs/oga/adapter.json``:
    {"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}

The evaluator calls ``make_adapter(text_features, logit_scale, **kwargs)`` once
per stream and then ``predict(image_features)`` once per batch of 32 frozen
CLIP image embeddings; the returned class indices are final for that batch.
As in the paper, the cache is updated with the incoming batch before the batch
is predicted, using CLIP zero-shot pseudo-labels and entropies.

The keyword options exist for the gym's sanity checks; the paper's method is
the default (nu = 0.05, 8 cached samples per class, ridge -> Moore-Penrose
precision, zero-shot entropy selection, fixed nu).
"""
from __future__ import annotations

import numpy as np
import torch

from method.oga_core import OnlineGaussianAdapter


class OGAAdapter:
    def __init__(
        self,
        text_features: np.ndarray,
        logit_scale: float,
        nu: float = 0.05,
        cache_size: int = 8,
        precision: str = "ridge_moore_penrose",
        selection: str = "entropy",
        nu_schedule: str = "fixed",
        cache_labels: str = "zero_shot",
    ) -> None:
        if nu_schedule not in {"fixed", "fill"}:
            raise ValueError(f"Unknown nu schedule: {nu_schedule}")
        if cache_labels not in {"zero_shot", "posterior"}:
            raise ValueError(f"Unknown cache labelling: {cache_labels}")
        self.text = torch.as_tensor(np.asarray(text_features, dtype=np.float32))
        self.logit_scale = float(logit_scale)
        self.nu = float(nu)
        self.nu_schedule = nu_schedule
        self.cache_labels = cache_labels
        self.core = OnlineGaussianAdapter(self.text, cache_size=cache_size, precision=precision, selection=selection)

    def current_nu(self) -> float:
        if self.nu_schedule == "fill":
            # Weight the likelihood by how full the cache is (the paper's suggested
            # direction of a cache-state-dependent nu); equals nu once the cache is full.
            return self.nu * float(self.core.memory_state.float().mean())
        return self.nu

    @torch.no_grad()
    def predict(self, image_features: np.ndarray) -> np.ndarray:
        features = torch.as_tensor(np.asarray(image_features, dtype=np.float32))
        zero_shot_probs = (self.logit_scale * features @ self.text.T).softmax(dim=-1)
        if self.cache_labels == "posterior":
            selection_probs = self.core.map_probs(
                zero_shot_probs, self.core.gaussian_log_probs(features), nu=self.current_nu())
        else:
            selection_probs = zero_shot_probs
        self.core.update_memory(features, selection_probs, selection_probs.argmax(dim=-1))
        posterior = self.core.map_probs(
            zero_shot_probs, self.core.gaussian_log_probs(features), nu=self.current_nu())
        return posterior.argmax(dim=-1).numpy()


def make_adapter(text_features: np.ndarray, logit_scale: float, **kwargs) -> OGAAdapter:
    return OGAAdapter(text_features, logit_scale, **kwargs)
