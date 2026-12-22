import gzip
import json
from collections import defaultdict
from pathlib import Path

from .scene import Frame, SceneDataset, opencv_camera


class CO3DDataset(SceneDataset):
    def __init__(self, root: Path) -> None:
        """Group CO3D annotations by category and sequence.

        Args:
            root: CO3D directory containing one folder per category.
        """
        self.root = root
        sequences = defaultdict(list)
        for path in root.glob("*/frame_annotations.jgz"):
            with gzip.open(path) as file:
                for row in json.load(file):
                    sequences[f"{path.parent.name}/{row['sequence_name']}"].append(row)
        self.scenes = sorted(sequences.items())

    def __getitem__(self, idx: int) -> tuple[str, list[Frame]]:
        """Convert a sequence from isotropic NDC to pixel coordinates.

        Args:
            idx: Scene index.
        Returns:
            Category/sequence ID and frames in annotation order by frame number.
        """
        name, rows = self.scenes[idx]
        frames = []
        for row in sorted(rows, key=lambda r: r["frame_number"]):
            image, view = row["image"], row["viewpoint"]
            pose, k = opencv_camera(image["size"], view["R"], view["T"],
                                    view["focal_length"], view["principal_point"])
            frames.append(Frame(row["frame_number"], self.root / image["path"], pose, k))
        return name, frames
