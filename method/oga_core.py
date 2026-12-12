from __future__ import annotations

import torch


class OnlineGaussianAdapter(torch.nn.Module):
    """Online Gaussian Adaptation as described in the OGA paper.

    The module stores low-entropy pseudo-labeled image features, estimates
    class means and a shared precision matrix, then combines Gaussian
    likelihoods with zero-shot priors through the paper's MAP rule (Eq. 8).

    ``selection="fifo"`` is an ablation (no entropy-based selection) used only
    by the gym's sanity checks; the paper's method is ``selection="entropy"``.
    """

    def __init__(
        self,
        text_features: torch.Tensor,
        cache_size: int = 8,
        precision: str = "ridge_moore_penrose",
        selection: str = "entropy",
    ) -> None:
        super().__init__()
        if precision not in {"ridge_moore_penrose", "ridge", "moore_penrose"}:
            raise ValueError(f"Unknown precision estimator: {precision}")
        if selection not in {"entropy", "fifo"}:
            raise ValueError(f"Unknown selection rule: {selection}")
        num_classes, dim = text_features.shape
        device = text_features.device
        self.num_classes = num_classes
        self.dim = dim
        self.cache_size = cache_size
        self.precision = precision
        self.selection = selection

        self.register_buffer("means", torch.zeros(num_classes, dim, dtype=torch.float32, device=device))
        self.register_buffer("class_counts", torch.zeros(num_classes, dtype=torch.long, device=device))
        self.register_buffer("covariance", torch.eye(dim, dtype=torch.float32, device=device) / dim)
        self.register_buffer("precision_matrix", torch.eye(dim, dtype=torch.float32, device=device) * dim)
        self.register_buffer("memory", torch.zeros(num_classes, cache_size, dim, dtype=torch.float16, device=device))
        self.register_buffer("memory_state", torch.zeros(num_classes, cache_size, dtype=torch.bool, device=device))
        max_entropy = -torch.log(torch.tensor(1.0 / num_classes, device=device))
        self.register_buffer("memory_entropy", torch.full((num_classes, cache_size), max_entropy, dtype=torch.float32, device=device))
        # Class-linear part of the Gaussian log-likelihood, refreshed on every cache update:
        # log N(f | mu_k, P) = f.(P mu_k) - mu_k.P mu_k / 2 + (terms that do not depend on k).
        self.register_buffer("lin_w", torch.zeros(num_classes, dim, dtype=torch.float32, device=device))
        self.register_buffer("lin_b", torch.zeros(num_classes, dtype=torch.float32, device=device))
        if selection == "fifo":
            self.register_buffer("fifo_ptr", torch.zeros(num_classes, dtype=torch.long, device=device))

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
            if self.selection == "fifo":
                slot = int(self.fifo_ptr[pseudo_class].item()) % self.cache_size
                self.fifo_ptr[pseudo_class] += 1
                self.memory[pseudo_class, slot] = features[i].to(torch.float16)
                self.memory_state[pseudo_class, slot] = True
                self.memory_entropy[pseudo_class, slot] = entropies[i]
                updated = True
                continue
            replace_slot = torch.argmax(self.memory_entropy[pseudo_class]).item()
            if entropies[i] < self.memory_entropy[pseudo_class, replace_slot]:
                self.memory[pseudo_class, replace_slot] = features[i].to(torch.float16)
                self.memory_state[pseudo_class, replace_slot] = True
                self.memory_entropy[pseudo_class, replace_slot] = entropies[i]
                updated = True

        if updated:
            self._update_means()
            self._update_precision()
            self._update_linear_terms()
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

    @staticmethod
    def _spd_inverse(matrix: torch.Tensor) -> torch.Tensor:
        # The Bayes-ridge target n*Sigma + tr(Sigma)*I is symmetric positive definite,
        # so its inverse equals its pseudo-inverse; Cholesky is just much faster.
        try:
            return torch.cholesky_inverse(torch.linalg.cholesky(matrix))
        except Exception:
            return torch.linalg.pinv(matrix)

    @torch.no_grad()
    def _update_precision(self) -> None:
        centered = self._centered_memory()
        if centered is None or centered.shape[0] < 2:
            return
        n = centered.shape[0]
        covariance = centered.T @ centered / max(n - 1, 1)
        self.covariance.copy_(covariance)

        use_ridge = self.precision == "ridge" or (
            self.precision == "ridge_moore_penrose" and n < 4 * self.dim
        )
        if use_ridge:
            trace = torch.trace(covariance)
            ridge_target = n * covariance + trace * torch.eye(self.dim, device=covariance.device)
            precision = self.dim * self._spd_inverse(ridge_target.float())
        else:
            precision = torch.linalg.pinv(covariance.float())
        self.precision_matrix.copy_(precision)

    @torch.no_grad()
    def _update_linear_terms(self) -> None:
        w = self.means.float() @ self.precision_matrix.float()
        self.lin_w.copy_(w)
        self.lin_b.copy_(-0.5 * (w * self.means.float()).sum(dim=-1))

    def gaussian_log_probs(self, features: torch.Tensor) -> torch.Tensor:
        # The per-sample quadratic term -f.P f / 2 is identical for every class, so it
        # cancels in the centring below and in the MAP softmax; it is not computed.
        log_probs = features.float() @ self.lin_w.T + self.lin_b[None, :]
        valid = self.class_counts > 0
        if torch.any(valid):
            centered = log_probs[:, valid]
            log_probs[:, valid] = centered - centered.mean(dim=-1, keepdim=True)
        log_probs[:, ~valid] = 0.0
        return log_probs

    def map_probs(self, zero_shot_probs: torch.Tensor, gaussian_log_probs: torch.Tensor, nu: float = 0.05) -> torch.Tensor:
        log_prior = torch.log(zero_shot_probs.clamp_min(1e-12))
        return (log_prior + nu * gaussian_log_probs).softmax(dim=-1)
