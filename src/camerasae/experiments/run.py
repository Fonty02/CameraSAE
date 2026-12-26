import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from itertools import count, product
from pathlib import Path

import yaml
from safetensors import SafetensorError, safe_open

from camerasae.data.splits import collection_folder, split_scenes, training_cache_folder


def training_finished(output: Path, config: dict) -> bool:
    """Check whether an attempt reached its stopping criterion and saved its best weights.

    Args:
        output: Directory of the training attempt.
        config: Training parameters saved for that attempt.
    Returns:
        True when the history and checkpoint show a completed training run.
    """
    try:
        with (output / "history.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            return False
        best = min(rows, key=lambda row: float(row["validation_loss"]))
        last_epoch = int(rows[-1]["epoch"])
        early_stop = max(config["warmup"], int(best["epoch"])) + config["early_stopping"]
        if last_epoch not in (config["epochs"], early_stop):
            return False

        # A checkpoint can exist even if a run was interrupted before its last save.
        with safe_open(output / "best.safetensors", framework="np") as checkpoint:
            metadata = checkpoint.metadata() or {}
        return metadata.get("epoch") == best["epoch"] and metadata.get("validation_loss") == best["validation_loss"]
    except (OSError, KeyError, TypeError, ValueError, csv.Error, SafetensorError):
        return False


@dataclass
class Run:
    """One resolved extraction or training configuration."""

    config: dict

    def __post_init__(self) -> None:
        if self.config["run_type"] == "collect" and self.config["layers_type"] != "global":
            raise ValueError("Extraction requires layers_type: global")
        if self.config["run_type"] == "train" and self.config["layers_type"] not in ("local", "global"):
            raise ValueError("Training requires layers_type: local or global")
        if self.config["run_type"] == "train" and self.config["sae_type"] == "matryoshka":
            # Saved configurations identify the activation used by the training attempt.
            self.config = {"matryoshka_activation": "batchtopk", **self.config}

    @property
    def output_dir(self) -> Path:
        """Return the canonical directory for this collection or SAE configuration."""
        config = self.config
        output = Path(config["out_dir"]) / config["model"]
        folder = collection_folder(config)
        if config["run_type"] == "collect":
            return output / config["datasets"] / folder
        if config["run_type"] == "train":
            name = f"hidden_{config['hidden_dim']}_k_{config['k']}_seed_{config['seed']}"
            name += config.get("grid_suffix", "")
            return output / folder / config["sae_type"] / f"layer_{config['layer']}" / name
        raise ValueError(f"Unknown run type: {config['run_type']}")

    def completed_output(self) -> Path | None:
        """Return a finished attempt for this training configuration, if one exists."""
        base = self.output_dir
        # Look across retries and names from previous grids with different axes.
        name = base.name.removesuffix(self.config.get("grid_suffix", ""))
        ignored = {"parallel", "max_parallel_runs", "environment", "device", "out_dir", "grid_suffix", "scenes"}
        if self.config["sae_type"] == "topk":
            ignored.add("group_sizes")
        expected = {key: value for key, value in self.config.items() if key not in ignored}
        for output in (base.with_name(name), *base.parent.glob(f"{name}_*")):
            try:
                saved = yaml.safe_load((output / "config.yaml").read_text())
            except (OSError, yaml.YAMLError):
                continue
            if not isinstance(saved, dict):
                continue
            actual = {key: value for key, value in saved.items() if key not in ignored}
            if actual == expected and training_finished(output, saved):
                return output
        return None

    def execute(self) -> None:
        """Reserve an output directory, save the configuration and run the experiment."""
        config = self.config.copy()
        scenes = config.pop("scenes", None)
        base = output = self.output_dir
        if config["run_type"] == "train":
            if completed := self.completed_output():
                print(f"Skipped completed run: {completed}")
                return
            # Atomic creation also protects simultaneous launches of the same grid.
            for attempt in count(2):
                try:
                    output.mkdir(parents=True)
                    break
                except FileExistsError:
                    output = base.with_name(f"{base.name}_run_{attempt}")
        else:
            output.mkdir(parents=True, exist_ok=True)

        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        if config["run_type"] == "collect":
            from camerasae.extraction import extract

            extract(config, output)
        else:
            from camerasae.experiments.training import train

            train(config, output, scenes or split_scenes(config))


class ParallelRun:
    """Expand an experiment grid and launch local workers with uv."""

    def __init__(self, parameters: dict) -> None:
        """Share collection layers or training datasets across runs.

        Args:
            parameters: Experiment YAML loaded as a mapping.
        """
        self.parallel = parameters["parallel"]
        self.max_parallel_runs = parameters.get("max_parallel_runs", 0)
        environment = parameters["environment"].lower()
        if environment in ("slurm", "condor"):
            # TODO: Implement SLURM and Condor submission.
            raise NotImplementedError(environment)
        if environment != "local":
            raise ValueError(f"Unknown environment: {environment}")

        self.training = parameters["run_type"] == "train"
        shared = {"layers_number"}
        if self.training:
            shared.update({"datasets", "group_sizes"})
            # Keep the full layer list to locate the collection on disk.
            parameters = parameters | {"layer": parameters["layers_number"]}
        else:
            parameters = {"dataset_root": "dataset", "num_workers": 4, **parameters}

        axes = {k: v for k, v in parameters.items() if isinstance(v, list) and k not in shared}
        extra = axes.keys() - {"datasets", "model", "token_type", "layers_type", "out_dir", "sae_type", "layer"}
        if self.training:
            extra -= {"hidden_dim", "k", "seed"}
        self.runs = []
        for i, values in enumerate(product(*axes.values())):
            config = parameters | dict(zip(axes, values))
            if config["model"] != "VGGT" or config["token_type"] != "camera":
                raise ValueError("Only VGGT camera tokens are supported")
            if not config["layers_number"]:
                raise ValueError("Select at least one layer")
            if self.training and config["sae_type"] == "matryoshka":
                # Resolve the shared group list before comparing with past runs.
                hidden_dim = config["hidden_dim"]
                groups = [size for size in config["group_sizes"] if size < hidden_dim]
                if sum(groups) != hidden_dim or min(groups, default=0) <= 0:
                    raise ValueError(f"Matryoshka needs positive groups summing to hidden_dim={hidden_dim}, got {groups}")
                config["group_sizes"] = groups
            if self.training and extra:
                # Stable names even when the YAML keys or grid values are reordered.
                suffix = "".join(f"_{key}_{config[key]}" for key in sorted(extra))
                config["grid_suffix"] = suffix.replace("/", "-")
            elif extra:
                config["out_dir"] = str(Path(config["out_dir"]) / f"run_{i}")
            self.runs.append(Run(config))

    def launch(self) -> None:
        """Launch workers in batches bounded by max_parallel_runs."""
        failed = []
        runs = self.runs
        # Freeze each split before starting any worker, including sequential grids.
        if self.training:
            runs = [run for run in runs if run.completed_output() is None]
            print(f"Skipped {len(self.runs) - len(runs)} completed training runs", flush=True)
            splits = {}
            for run in runs:
                config = run.config
                key = (config["cache_dir"], training_cache_folder(config), config["seed"])
                if key not in splits:
                    splits[key] = split_scenes(config)
                config["scenes"] = splits[key]
        if not runs:
            return
        limit = (self.max_parallel_runs or len(runs)) if self.parallel else 1
        for start in range(0, len(runs), limit):
            processes = []
            for index, run in enumerate(runs[start:start + limit], start):
                config = run.config
                label = str(run.output_dir) if self.training else f"{config['datasets']}/{config['layers_type']}"
                command = ["uv", "run", "--extra", "vggt", "python", "-m",
                           "camerasae.experiments.run", json.dumps(config)]
                env = os.environ.copy()
                if limit > 1 and sys.stderr.isatty():
                    env["TQDM_POSITION"] = str(index)
                processes.append((label, subprocess.Popen(command, env=env)))
            failed.extend(label for label, process in processes if process.wait())
        print(f"Completed {len(runs) - len(failed)}/{len(runs)} launched runs")
        if failed:
            raise RuntimeError(f"Failed runs: {', '.join(failed)}")


if __name__ == "__main__":
    Run(json.loads(sys.argv[1])).execute()
