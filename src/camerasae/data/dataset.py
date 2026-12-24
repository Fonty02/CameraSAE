from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .blendedmvs import BlendedMVSDataset
from .co3d import CO3DDataset
from .eth3d import ETH3DDataset
from .scene import Frame
from .uco3d import UCO3DDataset

DATASETS = {
    "blendedmvs": BlendedMVSDataset,
    "co3d": CO3DDataset,
    "eth3d": ETH3DDataset,
    "uco3d": UCO3DDataset,
}


class ExtractionDataset(Dataset):
    """Batch scene annotations and decode only the scene being processed."""

    def __init__(self, dataset: str, root: str | Path = "dataset") -> None:
        """Select a dataset.

        Args:
            dataset: Name from the collection configuration.
            root: Parent directory of all datasets.
        """
        self.data = DATASETS[dataset](Path(root) / dataset)
        if not len(self.data):
            raise FileNotFoundError(f"No scenes found in {Path(root) / dataset}")

    def __len__(self) -> int:
        """Return the number of scenes."""
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[str, list[Frame]]:
        """Look up one scene.

        Args:
            idx: Scene index.
        Returns:
            Scene ID and ordered frame annotations.
        """
        return self.data[idx]

    @staticmethod
    def collate(batch: list[tuple[str, list[Frame]]]) -> tuple:
        """Pad frame references without allocating dummy RGB images.

        Args:
            batch: Scenes returned by the dataset.
        Returns:
            Scene IDs, padded annotations [B, S] and a valid-frame mask [B, S].
        """
        names, scenes = zip(*batch)
        frames = np.full((len(batch), max(map(len, scenes))), None, dtype=object)
        for i, scene in enumerate(scenes):
            frames[i, :len(scene)] = scene
        return names, frames, frames.astype(bool)


def video_images(frames: list[Frame]) -> Iterator[Image.Image]:
    """Decode uCO3D frames in a single pass, using presentation times.

    Args:
        frames: Chronologically ordered annotations for one RGB video.
    Yields:
        The closest RGB image to each annotated timestamp.
    """
    video = cv2.VideoCapture(str(frames[0].path))
    try:
        # Annotation timestamps may differ from the final video PTS by a few ms.
        tolerance = 0.5 / video.get(cv2.CAP_PROP_FPS) if video.isOpened() else 0
        time, image = -1.0, None
        previous_time, previous = -1.0, None
        for frame in frames:
            while time < frame.timestamp:
                ok, rgb = video.read()
                if not ok:
                    if frame.timestamp - time <= tolerance:
                        break
                    raise OSError(f"Missing video frame at {frame.timestamp}s in {frame.path}")
                previous_time, previous = time, image
                time, image = video.get(cv2.CAP_PROP_POS_MSEC) / 1000, rgb
            closest = previous if frame.timestamp - previous_time < time - frame.timestamp else image
            yield Image.fromarray(cv2.cvtColor(closest, cv2.COLOR_BGR2RGB))
    finally:
        video.release()


def load_scene(frames: list[Frame]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply VGGT's 518-pixel pad preprocessing to a complete scene.

    Args:
        frames: Valid frame annotations in reference-first order.
    Returns:
        RGB [S, 3, 518, 518], extrinsics [S, 3, 4] and adjusted intrinsics [S, 3, 3].
    """
    images = np.ones((len(frames), 518, 518, 3), dtype=np.float32)
    intrinsics = np.stack([f.intrinsic for f in frames]).astype(np.float32)
    extrinsics = np.stack([f.extrinsic for f in frames]).astype(np.float32)
    source = video_images(frames) if frames[0].timestamp is not None else (Image.open(f.path) for f in frames)
    for i, image in enumerate(source):
        with image:
            w, h = image.size
            scale = 518 / max(w, h)
            width, height = (max(14, round(d * scale / 14) * 14) for d in (w, h))
            rgb = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC))
        # Apply the actual rounded resize and the centered white padding to K.
        k = intrinsics[i]
        k[0] *= width / w
        k[1] *= height / h
        if frames[i].distortion is not None:
            rgb = cv2.undistort(rgb, k, frames[i].distortion)
        x, y = (518 - width) // 2, (518 - height) // 2
        k[:2, 2] += (x, y)
        images[i, y:y + height, x:x + width] = rgb / np.float32(255)

    return torch.from_numpy(images).permute(0, 3, 1, 2), torch.from_numpy(extrinsics), torch.from_numpy(intrinsics)


class SAEDataset(Dataset):
    """Combine the camera tokens of one layer from all scenes in one split."""

    def __init__(self, config: dict, scenes: list[str]) -> None:
        """Read only the selected layer, keeping one sample per frame.

        Args:
            config: Resolved training run with the cache root, layer type and index.
            scenes: Scene files in this split, relative to the cache root.
        """
        from safetensors import safe_open

        key = f"tokens.global.{config['layer']}"
        tokens = []
        for scene in scenes:
            with safe_open(Path(config["cache_dir"]) / scene, framework="pt") as file:
                token = file.get_tensor(key)
                # The global cache stores the frame block first and the global block second.
                if config["layers_type"] == "local":
                    token = token[..., token.shape[-1] // 2:]
                tokens.append(token)
        self.tokens = torch.cat(tokens).float()

    def __len__(self) -> int:
        """Return the number of frame tokens."""
        return len(self.tokens)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Look up one camera token.

        Args:
            idx: Frame index in the merged split.
        Returns:
            A single token [input_dim].
        """
        return self.tokens[idx]
