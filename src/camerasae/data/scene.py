from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


@dataclass
class Frame:
    """One RGB source and its OpenCV world-to-camera calibration in pixels."""

    id: int
    path: Path
    extrinsic: np.ndarray
    intrinsic: np.ndarray
    timestamp: float | None = None
    distortion: np.ndarray | None = None


class SceneDataset(Dataset):
    """Index scenes without decoding their images."""

    def __len__(self) -> int:
        """Return the number of indexed scenes."""
        return len(self.scenes)


def opencv_camera(size, rotation, translation, focal, principal) -> tuple[np.ndarray, np.ndarray]:
    """Convert PyTorch3D cameras to OpenCV.

    Args:
        size: Image height and width.
        rotation: PyTorch3D row-vector rotation [3, 3].
        translation: Translation [3].
        focal: Isotropic NDC focal lengths [2].
        principal: Isotropic NDC principal point [2].
    Returns:
        World-to-camera matrix [3, 4] and pixel intrinsics [3, 3].
    """
    extrinsic = np.column_stack((np.asarray(rotation).T, translation))
    extrinsic[:2] *= -1  # OpenCV axes point right and down.
    scale = min(size) / 2
    fx, fy = np.asarray(focal) * scale
    cx, cy = np.asarray(size[::-1]) / 2 - np.asarray(principal) * scale
    return extrinsic, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
