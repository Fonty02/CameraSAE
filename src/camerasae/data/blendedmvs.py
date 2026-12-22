from pathlib import Path

import numpy as np

from .archives import unpack
from .scene import Frame, SceneDataset


class BlendedMVSDataset(SceneDataset):
    def __init__(self, root: Path) -> None:
        """Index BlendedMVS scenes, extracting RGB images and cameras on first use.

        Args:
            root: Directory containing the split ZIP or extracted scenes.
        """
        directory = root / "BlendedMVS" if (root / "BlendedMVS").is_dir() else root
        if not any(directory.glob("*/cams")):
            directory = unpack(root / "BlendedMVS.zip", "-ir!*.jpg", "-xr!*_masked.jpg", "-ir!*_cam.txt") / "BlendedMVS"
        self.scenes = sorted(directory.glob("*/cams"))

    def __getitem__(self, idx: int) -> tuple[str, list[Frame]]:
        """Read a scene's calibration files.

        Args:
            idx: Scene index.
        Returns:
            Scene ID and frames ordered by view number.
        """
        scene = self.scenes[idx].parent
        frames = []
        for camera in sorted(self.scenes[idx].glob("*_cam.txt")):
            name = camera.name.removesuffix("_cam.txt")
            lines = camera.read_text().splitlines()
            extrinsic = np.loadtxt(lines[1:4])
            intrinsic = np.loadtxt(lines[7:10])
            frames.append(Frame(int(name), scene / "blended_images" / f"{name}.jpg", extrinsic, intrinsic))
        return scene.name, frames
