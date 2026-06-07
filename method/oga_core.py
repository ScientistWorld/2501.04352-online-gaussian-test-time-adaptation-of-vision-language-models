from __future__ import annotations

import torch


class OnlineGaussianAdapter(torch.nn.Module):
    """Online Gaussian Adaptation as described in the OGA paper.

    The module stores low-entropy pseudo-labeled image features, estimates
    class means and a shared precision matrix, then combines Gaussian
    likelihoods with zero-shot priors through the paper's MAP rule.
    """

    def __init__(
        self,
        text_features: torch.Tensor,
        cache_size: int = 8,
        precision: str = "ridge_moore_penrose",
    ) -> None:
        super().__init__()
        if precision not in {"ridge_moore_penrose", "ridge", "moore_penrose"}:
            raise ValueError(f"Unknown precision estimator: {precision}")
        num_classes, dim = text_features.shape
        device = text_features.device
        self.num_classes = num_classes
        self.dim = dim
        self.cache_size = cache_size
        self.precision = precision

        self.register_buffer("means", torch.zeros(num_classes, dim, dtype=torch.float32, device=device))
        self.register_buffer("class_counts", torch.zeros(num_classes, dtype=torch.long, device=device))
        self.register_buffer("covariance", torch.eye(dim, dtype=torch.float32, device=device) / dim)
        self.register_buffer("precision_matrix", torch.eye(dim, dtype=torch.float32, device=device) * dim)
        self.register_buffer("memory", torch.zeros(num_classes, cache_size, dim, dtype=torch.float16, device=device))
        self.register_buffer("memory_state", torch.zeros(num_classes, cache_size, dtype=torch.bool, device=device))
        max_entropy = -torch.log(torch.tensor(1.0 / num_classes, device=device))
        self.register_buffer("memory_entropy", torch.full((num_classes, cache_size), max_entropy, dtype=torch.float32, device=device))

    @staticmethod
    def entropy(probs: torch.Tensor) -> torch.Tensor:
        return -(probs * torch.log(probs + 1e-9)).sum(dim=-1)

    @torch.no_grad()
    def update_memory(
        self,
        features: torch.Tensor,
        zero_shot_probs: torch.Tensor,
        zero_shot_labels: torch.Tensor,
    ) -> bool:
        entropies = self.entropy(zero_shot_probs)
        updated = False
        for i in range(features.shape[0]):
            pseudo_class = int(zero_shot_labels[i].item())
            replace_slot = torch.argmax(self.memory_entropy[pseudo_class]).item()
            if entropies[i] < self.memory_entropy[pseudo_class, replace_slot]:
                self.memory[pseudo_class, replace_slot] = features[i].to(torch.float16)
                self.memory_state[pseudo_class, replace_slot] = True
                self.memory_entropy[pseudo_class, replace_slot] = entropies[i]
                updated = True

        if updated:
            self._update_means()
            self._update_precision()
        return updated

    @torch.no_grad()
    def _update_means(self) -> None:
        counts = self.memory_state.sum(dim=1)
        self.class_counts.copy_(counts)
        summed = (self.memory_state[..., None] * self.memory).sum(dim=1).float()
        mask = counts > 0
        if torch.any(mask):
            self.means[mask] = summed[mask] / counts[mask, None].float()

    @torch.no_grad()
    def _centered_memory(self) -> torch.Tensor | None:
        centered = []
        for class_idx in range(self.num_classes):
            state = self.memory_state[class_idx]
            if torch.any(state):
                centered.append(self.memory[class_idx, state].float() - self.means[class_idx : class_idx + 1])
        if not centered:
            return None
        return torch.cat(centered, dim=0)

    @torch.no_grad()
    def _update_precision(self) -> None:
        centered = self._centered_memory()
        if centered is None or centered.shape[0] < 2:
            return
        n = centered.shape[0]
        covariance = centered.T @ centered / max(n - 1, 1)
        self.covariance.copy_(covariance)

        use_ridge = self.precision == "ridge" or (
            self.precision == "ridge_moore_penrose" and n <= 4 * self.dim
        )
        if use_ridge:
            trace = torch.trace(covariance)
            ridge_target = (n - 1) * covariance + trace * torch.eye(self.dim, device=covariance.device)
            precision = self.dim * torch.linalg.pinv(ridge_target.float())
        else:
            precision = torch.linalg.pinv(covariance.float())
        self.precision_matrix.copy_(precision)

    def gaussian_log_probs(self, features: torch.Tensor) -> torch.Tensor:
        precision = self.precision_matrix.float()
        means = self.means.float()
        w = means @ precision
        b = -0.5 * torch.einsum("kd,dc,kc->k", means, precision, means)
        q = -0.5 * torch.einsum("nd,dc,nc->n", features.float(), precision, features.float())
        log_probs = features.float() @ w.T + b[None, :] + q[:, None]
        valid = self.class_counts > 0
        if torch.any(valid):
            centered = log_probs[:, valid]
            log_probs[:, valid] = centered - centered.mean(dim=-1, keepdim=True)
        log_probs[:, ~valid] = 0.0
        return log_probs

    def map_probs(self, zero_shot_probs: torch.Tensor, gaussian_log_probs: torch.Tensor, nu: float = 0.05) -> torch.Tensor:
        log_prior = torch.log(zero_shot_probs.clamp_min(1e-12))
        return (log_prior + nu * gaussian_log_probs).softmax(dim=-1)
