import torch
from torch import Tensor
from torch.nn import functional as F

from .topk_sae import TopKSAE


class MatryoshkaSAE(TopKSAE):
    """Nested dictionaries sharing a single BatchTopK code."""

    def __init__(
        self, input_dim: int, hidden_dim: int, k: int, group_sizes: list[int], *, activation: str = "batchtopk"
    ) -> None:
        """Define consecutive groups of features.

        Args:
            input_dim: Token dimension.
            hidden_dim: Full dictionary size.
            k: Target average number of active features per token across all groups.
            group_sizes: Positive group widths adding up to hidden_dim.
            activation: BatchTopK, or per-token TopK for older checkpoints.
        """
        super().__init__(input_dim, hidden_dim, k)
        if sum(group_sizes) != hidden_dim or min(group_sizes, default=0) <= 0:
            raise ValueError("Positive group sizes must sum to hidden_dim")
        if activation not in ("batchtopk", "topk"):
            raise ValueError(f"Unknown Matryoshka activation: {activation}")
        self.group_sizes = group_sizes
        self.register_buffer("threshold", torch.tensor(0.0) if activation == "batchtopk" else None)

    def sparsify(self, activations: Tensor) -> Tensor:
        """Apply ReLU, then select across the training batch or use a fixed threshold."""
        if self.threshold is None:
            return super().sparsify(activations)

        positive = torch.relu(activations)
        if self.k == self.hidden_dim or positive.numel() == 0:
            return positive
        if not self.training:
            return torch.where(positive > self.threshold, positive, 0.0)

        flat = positive.flatten()
        values, indices = flat.topk(len(positive) * self.k, sorted=False)
        self._update_threshold(values)
        return torch.zeros_like(flat).scatter_(-1, indices, values).reshape_as(positive)

    @torch.no_grad()
    def _update_threshold(self, selected: Tensor) -> None:
        """Track an exponential moving average of the smallest selected positive value."""
        cutoff = selected.masked_fill(selected == 0, torch.inf).amin().to(self.threshold.dtype)
        cutoff = torch.where(cutoff.isfinite(), cutoff, self.threshold)
        smoothed = self.threshold.lerp(cutoff, 0.01)
        self.threshold.copy_(torch.where(self.threshold > 0, smoothed, cutoff))

    def reconstruction_loss(self, target: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        """Accumulate each group once, supervising every prefix of the dictionary.

        Args:
            target: Scaled input tokens [batch, input_dim].
            z: Per-token sparse codes [batch, hidden_dim].
        Returns:
            Mean prefix loss and the full reconstruction.
        """
        prediction = self.decoder.bias
        losses = []
        groups = z.split(self.group_sizes, dim=1)
        weights = self.decoder.weight.split(self.group_sizes, dim=1)
        for group, weight in zip(groups, weights):
            prediction = prediction + F.linear(group, weight)
            losses.append((prediction - target).square().sum(dim=-1).mean())
        return torch.stack(losses).mean(), prediction
