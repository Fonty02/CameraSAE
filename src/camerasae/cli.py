from pathlib import Path

import click
import yaml

from .experiments.run import ParallelRun

PARAMETERS = Path(__file__).resolve().parents[1] / "parameters"
DEFAULT_CONFIG = PARAMETERS / "collection/collect.yaml"
TRAIN_CONFIG = PARAMETERS / "train/train.yaml"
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
