from pathlib import Path

import numpy as np
import torch
from vggt.utils.rotation import quat_to_mat

from .archives import unpack
from .scene import Frame, SceneDataset


class ETH3DDataset(SceneDataset):
    def __init__(self, root: Path) -> None:
        """Index undistorted DSLR scenes.

        Args:
            root: Directory containing the ETH3D archive or extracted scenes.
        """
        pattern = "*/dslr_calibration_undistorted"
        if not any(root.glob(pattern)):
            root = unpack(root / "multi_view_training_dslr_undistorted.7z")
        self.scenes = sorted(root.glob(pattern))

    def __getitem__(self, idx: int) -> tuple[str, list[Frame]]:
        """Read COLMAP pinhole cameras and registered images.

        Args:
            idx: Scene index.
        Returns:
            Scene ID and frames ordered by filename.
        """
        calibration = self.scenes[idx]
        cameras = {}
        for line in (calibration / "cameras.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                key, model, _, _, *params = line.split()
                if model != "PINHOLE":
                    raise ValueError(f"Expected undistorted PINHOLE cameras, got {model}")
                fx, fy, cx, cy = map(float, params)
                cameras[key] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        frames = []
        with (calibration / "images.txt").open() as images:
            for line in images:
                if line.startswith("#") or not line.strip():
                    continue
                number, qw, qx, qy, qz, tx, ty, tz, key, name = line.split(maxsplit=9)
                next(images, None)  # COLMAP stores 2D observations on the next line.
                rotation = quat_to_mat(torch.tensor([float(x) for x in (qx, qy, qz, qw)]))
                pose = np.column_stack((rotation.numpy(), np.array([tx, ty, tz], dtype=float)))
                path = calibration.parent / "images" / name.strip()
                frames.append(Frame(int(number), path, pose, cameras[key]))
        return calibration.parent.name, sorted(frames, key=lambda frame: frame.path)
