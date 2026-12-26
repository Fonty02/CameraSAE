import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SAE(nn.Module):
    """Sparse autoencoder with a shared centering bias and unit decoder directions."""

    def __init__(self, input_dim: int, hidden_dim: int, k: int) -> None:
        """Initialize independent encoder and decoder weights as transposes.

        Args:
            input_dim: Width of each input token.
            hidden_dim: Number of dictionary features.
            k: Sparsity budget in active features per token.
        """
        super().__init__()
        if not 0 < k <= hidden_dim:
            raise ValueError("k must be between 1 and hidden_dim")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.k = k
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("inactive", torch.zeros(hidden_dim, dtype=torch.long), persistent=False)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0))
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()
            self.decoder.bias.zero_()

    def process_input(self, x: Tensor) -> Tensor:
        """Scale and center camera tokens.

        Args:
            x: Raw tokens [batch, input_dim].
        Returns:
            Centered tokens of the same shape.
        """
        return x * self.scale - self.decoder.bias

    def sparsify(self, activations: Tensor) -> Tensor:
        """Select sparse features.

        Args:
            activations: Encoder outputs [batch, hidden_dim].
        Returns:
            Sparse codes of the same shape.
        """
        raise NotImplementedError

    def encode(self, x: Tensor) -> Tensor:
        """Encode raw camera tokens.

        Args:
            x: Tokens [batch, input_dim].
        Returns:
            Sparse activations [batch, hidden_dim].
        """
        return self.sparsify(self.encoder(self.process_input(x)))

    def decode(self, z: Tensor) -> Tensor:
        """Reconstruct tokens in their original units.

        Args:
            z: Sparse activations [batch, hidden_dim].
        Returns:
            Reconstructed tokens [batch, input_dim].
        """
        return self.decoder(z) / self.scale

    def forward(self, x: Tensor) -> Tensor:
        """Reconstruct a batch of camera tokens.

        Args:
            x: Tokens [batch, input_dim].
        Returns:
            Reconstructed tokens of the same shape.
        """
        return self.decode(self.encode(x))

    def reconstruction_loss(self, target: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        """Measure squared reconstruction error in normalized units.

        Args:
            target: Scaled input tokens.
            z: Sparse features.
        Returns:
            Mean squared L2 error and full reconstruction.
        """
        prediction = self.decoder(z)
        return (prediction - target).square().sum(dim=-1).mean(), prediction

    def loss(self, x: Tensor, dead_tokens: int = 10_000_000, aux_alpha: float = 1 / 32) -> Tensor:
        """Compute reconstruction loss and, during training, the AuxK loss.

        Args:
            x: Raw tokens [batch, input_dim].
            dead_tokens: Inactive token count before a feature participates in AuxK.
            aux_alpha: Weight of the normalized residual objective.
        Returns:
            Scalar loss.
        """
        dense = self.encoder(self.process_input(x))
        z = self.sparsify(dense)
        loss, prediction = self.reconstruction_loss(x * self.scale, z)
        if not self.training or not aux_alpha:
            return loss

        self.inactive.add_(len(x)).masked_fill_(z.detach().any(dim=0), 0)
        dead = self.inactive >= dead_tokens
        if not dead.any():
            return loss

        # Dead features learn the detached residual, without a second decoder bias.
        residual = (x * self.scale - prediction).detach()
        k = min(self.input_dim // 2, int(dead.sum()))
        values, indices = dense.masked_fill(~dead, -torch.inf).topk(k, dim=-1)
        aux = torch.zeros_like(dense).scatter_(1, indices, values.relu())
        error = F.linear(aux, self.decoder.weight) - residual
        variance = (residual - residual.mean(dim=0)).square().sum()
        aux_loss = error.square().sum() / variance.clamp_min(1e-8)
        return loss + aux_alpha * torch.where(variance > 0, aux_loss, 0.0)

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """Project decoder gradients and restore unit norms after the update.

        Args:
            optimizer: Optimizer holding the SAE parameters and their gradients.
        """
        weight = self.decoder.weight
        weight.grad.sub_(weight * (weight.grad * weight).sum(dim=0))
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        weight.copy_(F.normalize(weight, dim=0))
