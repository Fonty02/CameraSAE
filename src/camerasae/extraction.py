import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import tqdm
from vggt.utils.pose_enc import extri_intri_to_pose_encoding

from .data.dataset import ExtractionDataset, load_scene
from .data.scene import Frame
from .models.vggt import VGGTModel


def relative_poses(extrinsic: torch.Tensor) -> torch.Tensor:
    """Express all world-to-camera poses in the first camera's coordinates.

    Args:
        extrinsic: Dataset poses [S, 3, 4].
    Returns:
        Relative poses [S, 3, 4] in the original dataset scale.
    """
    poses = torch.eye(4, dtype=torch.float64).repeat(len(extrinsic), 1, 1)
    poses[:, :3] = extrinsic
    return (poses @ torch.linalg.inv(poses[0]))[:, :3].float()


def extract_scene(model: VGGTModel, frames: list[Frame], config: dict, output: Path, scene: str) -> None:
    """Run one full scene and publish its SafeTensors file atomically.

    Args:
        model: VGGT with hooks for all requested layers.
        frames: Valid frames in reference-first order.
        config: Resolved run parameters.
        output: Run directory.
        scene: Dataset-specific scene ID.
    """
    images, world, k = load_scene(frames)
    relative = relative_poses(world)
    pose = extri_intri_to_pose_encoding(relative[None], k[None], images.shape[-2:])
    tensors = {
        "gt.extrinsic": world,
        "gt.extrinsic_relative": relative,
        "gt.intrinsic": k,
        "gt.pose_enc": pose[0],
        "frame_id": torch.tensor([f.id for f in frames]),
    }

    predictions = model(images)
    tensors.update({f"pred.{key}": value[0].cpu() for key, value in predictions.items()})
    captured = model.camera_tokens()
    kind = config["layers_type"]
    for layer in config["layers_number"]:
        token = captured[f"aggregator.frame_blocks.{layer}"][0]
        if kind == "global":
            # Match the concatenation order of VGGT's camera head input.
            token = torch.cat((token, captured[f"aggregator.global_blocks.{layer}"][0]), dim=-1)
        tensors[f"tokens.{kind}.{layer}"] = token

    metadata = {
        "dataset": config["datasets"],
        "scene": scene,
        "reference_frame": str(frames[0].id),
        "config": json.dumps(config),
        "paths": json.dumps([str(f.path.relative_to(config["dataset_root"])) for f in frames]),
    }
    if frames[0].timestamp is not None:
        metadata["timestamps"] = json.dumps([f.timestamp for f in frames])

    path = output / f"{scene}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.close()
        save_file({key: value.contiguous() for key, value in tensors.items()}, tmp.name, metadata=metadata)
        Path(tmp.name).replace(path)


def extract(config: dict, output: Path) -> None:
    """Collect all layers in one forward per scene, skipping only GPU OOMs.

    Args:
        config: Resolved parameters for a single dataset and layer type.
        output: Run directory for tensors and the failure log.
    """
    dataset = ExtractionDataset(config["datasets"], config["dataset_root"])
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], num_workers=config["num_workers"], collate_fn=dataset.collate
    )
    model = VGGTModel(config["device"])
    for layer in config["layers_number"]:
        model.register_hook(f"aggregator.frame_blocks.{layer}")
        if config["layers_type"] == "global":
            model.register_hook(f"aggregator.global_blocks.{layer}")

    # Flatten the batches so progress counts scenes, including skipped ones.
    scenes = (
        (scene, row[mask].tolist())
        for names, padded, masks in loader
        for scene, row, mask in zip(names, padded, masks)
    )
    label = f"{config['datasets']}/{config['layers_type']}"
    saved = 0
    try:
        with (output / "failed_scenes.jsonl").open("w") as log:
            for scene, frames in tqdm(scenes, total=len(dataset), desc=label, unit="scene", dynamic_ncols=True):
                try:
                    extract_scene(model, frames, config, output, scene)
                    saved += 1
                    continue
                except torch.cuda.OutOfMemoryError:
                    failure = {"dataset": config["datasets"], "scene": scene, "frames": len(frames)}
                    print(json.dumps(failure), file=log, flush=True)
                    tqdm.write(f"{label}: CUDA out of memory, skipping {scene} ({len(frames)} frames)")
                # Release the exception traceback before clearing cached GPU allocations.
                torch.cuda.empty_cache()
    finally:
        model.remove_hooks()
    print(f"{output}: saved {saved}/{len(dataset)} scenes", flush=True)
