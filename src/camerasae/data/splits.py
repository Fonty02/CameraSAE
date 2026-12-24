import math
import random
from pathlib import Path


def collection_folder(config: dict) -> str:
    """Identify the cache containing all requested layers.

    Args:
        config: Resolved extraction or training parameters.
    Returns:
        Collection folder name, shared across datasets.
    """
    layers = "_".join(map(str, config["layers_number"]))
    return f"{config['token_type']}_{config['layers_type']}_layers_{layers}"


def training_cache_folder(config: dict) -> str:
    """Return the concatenated-token cache folder for a training configuration."""
    return collection_folder(config | {"layers_type": "global"})


def split_scenes(config: dict) -> dict[str, list[str]]:
    """Shuffle whole scenes separately per dataset before merging the splits.

    Args:
        config: Training parameters including the collection, seed and split ratios.
    Returns:
        Train, validation and test paths relative to the cache root.
    """
    ratios = config["split"]
    if not math.isclose(sum(ratios.values()), 1.0) or min(ratios.values()) <= 0:
        raise ValueError("Split ratios must be positive and sum to one")
    root = Path(config["cache_dir"])
    splits = {"train": [], "validation": [], "test": []}
    for dataset in config["datasets"]:
        folder = root / config["model"] / dataset / training_cache_folder(config)
        files = sorted(str(path.relative_to(root)) for path in folder.rglob("*.safetensors"))
        n = len(files)
        if n < 3:
            raise ValueError(f"Need at least three cached scenes in {folder}, found {n}")
        random.Random(config["seed"]).shuffle(files)
        # Keep each split nonempty even for small collections.
        train_end = max(1, min(round(n * ratios["train"]), n - 2))
        val_end = max(train_end + 1, min(round(n * (1 - ratios["test"])), n - 1))
        splits["train"].extend(files[:train_end])
        splits["validation"].extend(files[train_end:val_end])
        splits["test"].extend(files[val_end:])
    return splits
