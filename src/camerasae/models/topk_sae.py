import torch
from torch import Tensor

from .sae import SAE


class TopKSAE(SAE):
    def sparsify(self, activations: Tensor) -> Tensor:
        """Select the k largest values per token, then apply ReLU to them.

        Args:
            activations: Encoder outputs [batch, hidden_dim].
        Returns:
            Sparse codes of the same shape.
        """
        values, indices = activations.topk(self.k, dim=-1, sorted=False)
        values = torch.relu(values)
        return torch.zeros_like(activations).scatter_(-1, indices, values)
