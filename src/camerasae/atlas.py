"""Sparse camera SAE atlases. Pair IDs are local to a split and shared by all SAEs."""

import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from tqdm import tqdm

from .data.dataset import SAEDataset
from .experiments.run import training_finished
from .experiments.training import build_sae
from .geometry import geometry
from .models.sae import SAE


def _save(path: Path, tensors: dict[str, Tensor]) -> None:
    """Only publish complete files so interrupted builds can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp)
    tmp.replace(path)


def _same_weights(first: Path, second: Path) -> bool:
    """Compare retry weights independently of SafeTensors metadata ordering."""
    a, b = load_file(first), load_file(second)
    return a.keys() == b.keys() and all(torch.equal(value, b[key]) for key, value in a.items())


def _checkpoints(root: Path, checkpoint: Path | None):
    """Yield distinct completed attempts, including runs from older grids."""
    seen = defaultdict(list)
    candidates = root.rglob("best.safetensors")
    if checkpoint is not None:
        # A requested retry may alias an earlier completed checkpoint.
        checkpoint = root / checkpoint.resolve().relative_to(root.resolve())
        name = checkpoint.name.split("_run_")[0]
        candidates = checkpoint.parent.glob(f"{name}*/best.safetensors")
    for weights in sorted(candidates):
        folder = weights.parent
        config = yaml.safe_load((folder / "config.yaml").read_text())
        if not training_finished(folder, config):
            continue
        key = (folder.parent, folder.name.split("_run_")[0])
        original = next((p for p in seen[key] if _same_weights(p, weights)), None)
        if original is None:
            seen[key].append(weights)
        if checkpoint == folder:
            yield (original or weights).parent, config
            return
        if checkpoint is None and original is None:
            yield folder, config


def _pairs(cache: Path, paths: list[str]) -> tuple[list[dict], dict[str, Tensor]]:
    """Keep the same scene and frame order as SAEDataset, excluding A from pair IDs."""
    scenes, columns = [], defaultdict(list)
    for i, path in enumerate(paths):
        with safe_open(cache / path, framework="pt") as file:
            meta = file.metadata()
            ids = file.get_tensor("frame_id")
            scenes.append(dict(path=path, dataset=meta["dataset"], scene=meta["scene"],
                               reference=int(ids[0]), paths=json.loads(meta["paths"])))
            columns["scene_id"].append(torch.full((len(ids) - 1,), i))
            columns["frame_id"].append(ids[1:])
            columns["frame_index"].append(torch.arange(1, len(ids)))
            for source, pose in [("gt", "gt.extrinsic_relative"), ("pred", "pred.extrinsic")]:
                values = geometry(file.get_tensor(pose), file.get_tensor(f"{source}.intrinsic"))
                for key, value in values.items():
                    columns[f"{source}.{key}"].append(value)
    return scenes, {key: torch.cat(parts) for key, parts in columns.items()}


def _index(values: Tensor, latents: Tensor, rows: Tensor, width: int) -> tuple[Tensor, Tensor, Tensor]:
    """Group positive entries by latent, strongest first, breaking ties by input order."""
    order = values.argsort(descending=True, stable=True)
    order = order[latents[order].argsort(stable=True)]
    offsets = torch.zeros(width + 1, dtype=torch.long)
    offsets[1:] = latents.bincount(minlength=width).cumsum(0)
    return offsets, rows[order].int(), values[order]


@torch.inference_mode()
def encode_split(model: SAE, tokens: Tensor, references: Tensor, batch_size: int) -> dict[str, Tensor]:
    """Encode each frame once. Keep only the positive entries of each batch."""
    chunks = []
    for start in range(0, len(tokens), batch_size):
        z = model.encode(tokens[start:start + batch_size])
        # ReLU makes nonzero entries precisely the positives.
        row, feature = z.nonzero(as_tuple=True)
        chunks.append((row + start, feature, z[row, feature]))
    rows, latents, values = (torch.cat(parts).cpu() for parts in zip(*chunks))

    # Each preceding scene contributes one extra token (its reference) to the input.
    scene = torch.searchsorted(references, rows, right=True) - 1
    ref = rows == references[scene]
    width = model.hidden_dim
    ref_offsets, ref_ids, ref_values = _index(values[ref], latents[ref], scene[ref], width)
    pair_ids = (rows - scene - 1)[~ref]
    latents, values = latents[~ref], values[~ref]
    offsets, pairs, activations = _index(values, latents, pair_ids, width)

    counts = offsets.diff()
    sums = torch.zeros(width).scatter_add_(0, latents, values)
    active = counts > 0
    maxima = torch.zeros(width)
    maxima[active] = activations[offsets[:-1][active]]
    # Count distinct (latent, scene) combinations without a dense pair x latent matrix.
    unique = (latents * len(references) + scene[~ref]).unique()
    n_pairs = len(tokens) - len(references)
    return {
        "offsets": offsets, "pair_ids": pairs, "activations": activations,
        "reference_offsets": ref_offsets, "reference_ids": ref_ids, "reference_activations": ref_values,
        "frequency": counts / n_pairs, "mean": sums / counts.clamp_min(1), "max": maxima,
        "scene_count": (unique // len(references)).bincount(minlength=width),
    }


def build_atlas(config: dict, checkpoint: Path | None = None) -> None:
    """Share pair geometry across the grid, and load each token representation once per split."""
    root, out = Path(config["checkpoint_dir"]), Path(config["out_dir"])
    device = config["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    splits = config["splits"]
    if not set(splits) <= {"train", "validation"}:
        raise ValueError("Atlas splits must be train or validation")
    pending = {split: defaultdict(list) for split in splits}
    paths = {}
    for folder, run in _checkpoints(root, checkpoint):
        manifest = json.loads((folder / "splits.json").read_text())
        for split in splits:
            if paths.setdefault(split, manifest[split]) != manifest[split]:
                raise ValueError("Use separate atlas directories for different scene splits")
            output = out / folder.relative_to(root) / f"{split}.safetensors"
            if not output.exists():
                pending[split][run["layer"], run["layers_type"]].append((folder, run, output))
    if not paths:
        raise ValueError("No matching completed SAE checkpoint")

    index = out / "pairs" / "scenes.json"
    scenes = json.loads(index.read_text()) if index.exists() else {}
    for split, files in paths.items():
        pair_file = index.parent / f"{split}.safetensors"
        if split in scenes and pair_file.exists():
            if [s["path"] for s in scenes[split]] != files:
                raise ValueError(f"{index} does not match the checkpoint split")
        else:
            scenes[split], pairs = _pairs(Path(config["cache_dir"]), files)
            _save(pair_file, pairs)
            index.with_suffix(".tmp").write_text(json.dumps(scenes))
            index.with_suffix(".tmp").replace(index)
            scene_index.cache_clear()
        sizes = torch.tensor([len(s["paths"]) for s in scenes[split]])
        references = sizes.cumsum(0) - sizes
        n_pairs = int(sizes.sum()) - len(sizes)
        print(f"{split}: {n_pairs} pairs, {sum(map(len, pending[split].values()))} SAEs to build")
        for (layer, kind), runs in pending[split].items():
            params = runs[0][1] | {"cache_dir": config["cache_dir"]}
            tokens = SAEDataset(params, files).tokens.to(device)
            for folder, run, output in tqdm(runs, desc=f"{split} L{layer} {kind} ({device})", unit="SAE"):
                # The checkpoint already contains all parameters and the training scale.
                weights = load_file(folder / "best.safetensors", device=device)
                if run["sae_type"] == "matryoshka" and "matryoshka_activation" not in run:
                    activation = "batchtopk" if "threshold" in weights else "topk"
                    run = run | {"matryoshka_activation": activation}
                with torch.device("meta"):
                    model = build_sae(run, tokens.shape[1])
                model.load_state_dict(weights, assign=True)
                _save(output, encode_split(model.eval(), tokens, references, config["batch_size"]))


@lru_cache(maxsize=2)
def scene_index(root: Path) -> dict:
    """Share the image manifest across SAE selections and thumbnail requests."""
    return json.loads((root / "pairs/scenes.json").read_text())


class Atlas:
    """Read one SAE by checkpoint path relative to the checkpoint root."""

    def __init__(self, checkpoint: str | Path, split: str = "train", root: str | Path = "atlas"):
        """Open the sparse codes and the matching shared pair table."""
        root = Path(root)
        self.scenes = scene_index(root)[split]
        self.pairs = load_file(root / "pairs" / f"{split}.safetensors")
        self.data = load_file(root / checkpoint / f"{split}.safetensors")
        # Selectivity always compares the two splits, regardless of the current gallery.
        path = root / checkpoint / "selectivity.safetensors"
        self.analysis = None
        if path.exists():
            with safe_open(path, framework="pt") as file:
                self.analysis = json.loads(file.metadata()["analysis"])
                self.scores = {key: file.get_tensor(key) for key in file.keys()}

    def selectivity(self, latent: int) -> dict | None:
        """Return all tested and descriptive effects, strongest replicated ones first."""
        if self.analysis is None:
            return None
        scores = self.scores
        status = self.analysis["statuses"][int(scores["status"][latent])]
        effects = []
        if status != "inactive":
            i = int(torch.searchsorted(scores["latent"], latent))
            for j, name in enumerate(self.analysis["properties"]):
                row = {"property": name}
                for key in ("train_auc", "validation_auc", "train_support", "validation_support", "q", "passed"):
                    value = scores[key][i, j].item()
                    row[key] = value if math.isfinite(value) else None
                effects.append(row)
            effects.sort(key=lambda r: (r["passed"], r["train_auc"] or 0), reverse=True)
        return {"status": status, "effects": effects}

    def statistics(self, latent: int) -> dict:
        """Return response statistics over B, with reference frequency kept separate."""
        data = self.data
        stats = {k: data[k][latent].item() for k in ("frequency", "mean", "max", "scene_count")}
        stats["count"] = int(data["offsets"][latent + 1] - data["offsets"][latent])
        refs = data["reference_offsets"]
        stats["reference_frequency"] = int(refs[latent + 1] - refs[latent]) / len(self.scenes)
        return stats

    def _active(self, latent: int) -> tuple[Tensor, Tensor]:
        """Slice one latent without scanning other activations."""
        start, stop = self.data["offsets"][latent:latent + 2]
        return self.data["pair_ids"][start:stop], self.data["activations"][start:stop]

    def pair(self, pair_id: int) -> dict:
        """Resolve a split-local pair ID to dataset identifiers and source files."""
        scene_id = int(self.pairs["scene_id"][pair_id])
        scene = self.scenes[scene_id]
        frame = int(self.pairs["frame_index"][pair_id])
        return {"pair_id": pair_id, "dataset": scene["dataset"], "scene": scene["scene"],
                "scene_id": scene_id, "frame_index": frame, "reference": scene["reference"],
                "frame_id": int(self.pairs["frame_id"][pair_id]), "paths": [scene["paths"][0], scene["paths"][frame]]}

    def top_pairs(self, latent: int, n: int = 20, distinct_scenes: bool = False) -> list[dict]:
        """Return up to n strongest positive examples, optionally one per scene."""
        ids, values = self._active(latent)
        seen, result = set(), []
        for i, pair_id in enumerate(ids):
            if len(result) >= n:
                break
            scene = int(self.pairs["scene_id"][pair_id])
            if distinct_scenes and scene in seen:
                continue
            seen.add(scene)
            result.append(self.pair(int(pair_id)) | {"activation": float(values[i])})
        return result

    def geometry(self, latent: int) -> dict[str, Tensor]:
        """Return aligned GT and prediction columns in descending activation order."""
        ids, values = self._active(latent)
        return {"pair_ids": ids, "activations": values, **{k: v[ids] for k, v in self.pairs.items()}}

    def profile(self, latent: int, metric: str, edges: Tensor) -> dict[str, Tensor]:
        """Bin all pairs, including silent examples. Ignore undefined geometry."""
        if ".direction." in metric:
            key, axis = metric.rsplit(".", 1)
            x = self.pairs[key][:, "xyz".index(axis)]
        else:
            x = self.pairs[metric]
        valid = x.isfinite()
        bins = torch.bucketize(x[valid], edges, right=True)
        ids, values = self._active(latent)
        response = torch.zeros_like(x)
        response[ids] = values
        response = response[valid]
        count = bins.bincount(minlength=len(edges) + 1)
        active = bins[response > 0].bincount(minlength=len(count))
        # Count independent scenes in each bin, even when a scene has many views.
        keys = bins * len(self.scenes) + self.pairs["scene_id"][valid]
        scenes = (keys.unique() // len(self.scenes)).bincount(minlength=len(count))
        return {"count": count, "scenes": scenes, "frequency": active / count.clamp_min(1),
                "mean": torch.zeros(len(count)).scatter_add_(0, bins, response) / count.clamp_min(1)}
