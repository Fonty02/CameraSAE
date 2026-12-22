import torch
from torch import Tensor
from torch.nn import functional as F

from .topk_sae import TopKSAE


class MatryoshkaSAE(TopKSAE):
    """Nested dictionaries sharing a single TopK selection per token."""

    def __init__(self, input_dim: int, hidden_dim: int, k: int, group_sizes: list[int]) -> None:
        """Define consecutive groups of features.

        Args:
            input_dim: Token dimension.
            hidden_dim: Full dictionary size.
            k: Maximum active features per token across all groups.
            group_sizes: Positive group widths adding up to hidden_dim.
        """
        super().__init__(input_dim, hidden_dim, k)
        if sum(group_sizes) != hidden_dim or min(group_sizes) <= 0:
            raise ValueError("Positive group sizes must sum to hidden_dim")
        self.group_sizes = group_sizes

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
