import json
import os
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import yaml

from camerasae.data.splits import collection_folder, split_scenes


@dataclass
class Run:
    """One resolved extraction or training configuration."""

    config: dict

    def execute(self) -> None:
        """Save the resolved configuration and dispatch the requested operation."""
        config = self.config.copy()
        scenes = config.pop("scenes", None)
        output = Path(config["out_dir"]) / config["model"]
        folder = collection_folder(config)
        if config["run_type"] == "collect":
            output = output / config["datasets"] / folder
        elif config["run_type"] == "train":
            output = output / folder / config["sae_type"] / f"layer_{config['layer']}"
        else:
            raise ValueError(f"Unknown run type: {config['run_type']}")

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
        self.runs = []
        for i, values in enumerate(product(*axes.values())):
            config = parameters | dict(zip(axes, values))
            if config["model"] != "VGGT" or config["token_type"] != "camera":
                raise ValueError("Only VGGT camera tokens are supported")
            if config["layers_type"] not in ("local", "global") or not config["layers_number"]:
                raise ValueError("Select local or global and at least one layer")
            if extra:
                config["out_dir"] = str(Path(config["out_dir"]) / f"run_{i}")
            self.runs.append(Run(config))

    def launch(self) -> None:
        """Launch all workers together or wait for each one in sequential mode."""
        processes = []
        failed = []
        # Freeze scene assignments before starting any worker, even if extraction is still running.
        scenes = split_scenes(self.runs[0].config) if self.training else None
        for index, run in enumerate(self.runs):
            config = run.config.copy()
            if self.training:
                config["scenes"] = scenes
                label = f"{config['sae_type']}/layer_{config['layer']}"
            else:
                label = f"{config['datasets']}/{config['layers_type']}"
            command = ["uv", "run", "--extra", "vggt", "python", "-m",
                       "camerasae.experiments.run", json.dumps(config)]
            # Give each concurrent worker its own terminal row.
            env = os.environ.copy()
            if self.parallel and sys.stderr.isatty():
                env["TQDM_POSITION"] = str(index)
            process = subprocess.Popen(command, env=env)
            if self.parallel:
                processes.append((label, process))
            elif process.wait():
                failed.append(label)
        failed.extend(label for label, process in processes if process.wait())
        print(f"Completed {len(self.runs) - len(failed)}/{len(self.runs)} runs")
        if failed:
            raise RuntimeError(f"Failed runs: {', '.join(failed)}")


if __name__ == "__main__":
    Run(json.loads(sys.argv[1])).execute()
