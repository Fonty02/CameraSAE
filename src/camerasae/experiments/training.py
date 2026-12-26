import csv
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import trange

from ..data.dataset import SAEDataset
from ..models.matryoshka_sae import MatryoshkaSAE
from ..models.sae import SAE
from ..models.topk_sae import TopKSAE


def build_sae(config: dict, input_dim: int) -> SAE:
    """Build the dictionary for one layer.

    Args:
        config: Single-run SAE parameters.
        input_dim: Width inferred from the cached tokens.
    Returns:
        An untrained SAE.
    """
    args = (input_dim, config["hidden_dim"], config["k"])
    if config["sae_type"] == "matryoshka":
        return MatryoshkaSAE(*args, config["group_sizes"], activation=config.get("matryoshka_activation", "batchtopk"))
    if config["sae_type"] == "topk":
        return TopKSAE(*args)
    raise ValueError(f"Unknown SAE type: {config['sae_type']}")


@torch.no_grad()
def initialize(model: SAE, data: SAEDataset, batch_size: int) -> None:
    """Set the scale and geometric median bias using training tokens only.

    Args:
        model: Freshly initialized SAE on CPU.
        data: Training split.
        batch_size: Number of random samples used to estimate the geometric median.
    """
    mean_norm = data.tokens.norm(dim=1).mean().clamp_min(1e-8)
    model.scale.copy_(math.sqrt(model.input_dim) / mean_norm)
    sample = data.tokens[torch.randperm(len(data))[:batch_size]] * model.scale
    median = sample.mean(dim=0)
    for _ in range(100):
        weights = (sample - median).norm(dim=1).clamp_min(1e-8).reciprocal()
        updated = weights @ sample / weights.sum()
        if (median - updated).norm() < 1e-5:
            break
        median = updated
    model.decoder.bias.copy_(updated)


def run_epoch(model: SAE, loader: DataLoader, config: dict, optimizer: torch.optim.Optimizer | None = None) -> float:
    """Train or validate once, weighting each frame equally.

    Args:
        model: SAE for the selected layer.
        loader: Training or validation batches.
        config: Device and AuxK parameters.
        optimizer: Omit to evaluate without updates or gradients.
    Returns:
        Mean loss over all frames in the split.
    """
    model.train(optimizer is not None)
    total = torch.zeros((), device=config["device"])
    with torch.set_grad_enabled(model.training):
        for batch in loader:
            x = batch.to(config["device"])
            loss = model.loss(x, config["dead_tokens"], config["aux_alpha"])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                model.step(optimizer)
            total += loss.detach() * len(x)
    return total.item() / len(loader.dataset)


def train(config: dict, output: Path, splits: dict[str, list[str]]) -> None:
    """Train one SAE, selecting the best checkpoint by validation loss.

    Args:
        config: Resolved parameters for a single architecture and layer.
        output: Directory for the split manifest, learning curves and best weights.
        splits: Shared scene assignments. Test files are never opened.
    """
    torch.manual_seed(config["seed"])
    (output / "splits.json").write_text(json.dumps(splits, indent=2))
    training = SAEDataset(config, splits["train"])
    validation = SAEDataset(config, splits["validation"])
    batch_size = config["batch_size"]
    train_loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=batch_size)

    model = build_sae(config, training.tokens.shape[1])
    initialize(model, training, batch_size)
    model.to(config["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    best = math.inf
    stale = 0
    warmup = config["warmup"]
    label = f"{config['sae_type']} L{config['layer']} {output.name}"
    with (output / "history.csv").open("w", newline="") as file:
        history = csv.writer(file)
        history.writerow(["epoch", "learning_rate", "train_loss", "validation_loss"])
        epochs = trange(1, config["epochs"] + 1, desc=label, unit="epoch")
        for epoch in epochs:
            lr = config["learning_rate"] * min(1.0, epoch / max(1, warmup))
            optimizer.param_groups[0]["lr"] = lr
            train_loss = run_epoch(model, train_loader, config, optimizer)
            val_loss = run_epoch(model, val_loader, config)
            if not math.isfinite(train_loss + val_loss):
                raise FloatingPointError(f"Non-finite loss for {label} at epoch {epoch}")
            history.writerow([epoch, lr, train_loss, val_loss])
            file.flush()
            epochs.set_postfix(train=train_loss, val=val_loss)

            if val_loss < best:
                best, stale = val_loss, 0
                metadata = {"epoch": str(epoch), "validation_loss": str(best), "input_dim": str(model.input_dim)}
                save_file(model.state_dict(), output / "best.safetensors", metadata=metadata)
            elif epoch > warmup:
                stale += 1
                if stale >= config["early_stopping"]:
                    break
