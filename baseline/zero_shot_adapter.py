"""Minimal online adapter: plain CLIP zero-shot prediction, no adaptation.

This is the smallest valid implementation of the evaluation interface and
gives the same numbers as the evaluator's own ``zero_shot`` baseline.  To score
it as a separate method, register it:

    mkdir -p outputs/zero_shot_adapter
    echo '{"module": "baseline.zero_shot_adapter"}' > outputs/zero_shot_adapter/adapter.json
"""
from __future__ import annotations

import numpy as np


class ZeroShotAdapter:
    def __init__(self, text_features: np.ndarray, logit_scale: float) -> None:
        self.text = np.asarray(text_features, dtype=np.float32)
        self.logit_scale = float(logit_scale)

    def predict(self, image_features: np.ndarray) -> np.ndarray:
        return np.argmax(self.logit_scale * image_features @ self.text.T, axis=1)


def make_adapter(text_features: np.ndarray, logit_scale: float, **kwargs) -> ZeroShotAdapter:
    return ZeroShotAdapter(text_features, logit_scale)
