from pathlib import Path

import click
import yaml

from .experiments.run import ParallelRun

PARAMETERS = Path(__file__).resolve().parents[1] / "parameters"
DEFAULT_CONFIG = PARAMETERS / "collection/collect.yaml"
TRAIN_CONFIG = PARAMETERS / "train/train.yaml"
ATLAS_CONFIG = PARAMETERS / "atlas/atlas.yaml"
YAML_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def main() -> None:
    """Run CameraSAE experiments."""


@main.command()
@click.option("--parameters", type=YAML_FILE, default=DEFAULT_CONFIG, show_default=True)
def extract(parameters: Path) -> None:
    """Collect camera tokens for every combination in the grid.

    \f
    Args:
        parameters: Path to the collection configuration.
    """
    ParallelRun(yaml.safe_load(parameters.read_text())).launch()


@main.command()
@click.option("--parameters", type=YAML_FILE, default=TRAIN_CONFIG, show_default=True)
def train(parameters: Path) -> None:
    """Train one SAE per architecture and layer using cached camera tokens.

    \f
    Args:
        parameters: Path to the SAE training configuration.
    """
    ParallelRun(yaml.safe_load(parameters.read_text())).launch()


@main.group()
def atlas() -> None:
    """Build and explore camera SAE atlases."""


@atlas.command()
@click.option("--parameters", type=YAML_FILE, default=ATLAS_CONFIG, show_default=True)
@click.option("--checkpoint", type=click.Path(exists=True, file_okay=False, path_type=Path))
def build(parameters: Path, checkpoint: Path | None) -> None:
    """Index all completed SAEs or one checkpoint directory."""
    from .atlas import build_atlas

    build_atlas(yaml.safe_load(parameters.read_text()), checkpoint)


@atlas.command()
@click.option("--parameters", type=YAML_FILE, default=ATLAS_CONFIG, show_default=True)
@click.option("--port", type=int, default=8080, show_default=True)
def serve(parameters: Path, port: int) -> None:
    """Explore the local atlas in a browser."""
    from .viewer import serve as serve_atlas

    serve_atlas(yaml.safe_load(parameters.read_text()), port)


@atlas.command()
@click.option("--parameters", type=YAML_FILE, default=ATLAS_CONFIG, show_default=True)
def analyze(parameters: Path) -> None:
    """Test selectivity across all indexed SAEs using train and validation."""
    import torch

    from .selectivity import analyze as analyze_atlas

    config = yaml.safe_load(parameters.read_text())
    torch.set_num_threads(2)
    analyze_atlas(Path(config["out_dir"]), **config.get("selectivity", {}))
