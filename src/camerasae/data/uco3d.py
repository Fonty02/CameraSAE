import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from .scene import Frame, SceneDataset, opencv_camera


class UCO3DDataset(SceneDataset):
    def __init__(self, root: Path) -> None:
        """Index RGB videos without sharing a database connection across workers.

        Args:
            root: uCO3D directory containing metadata.sqlite and videos.
        """
        self.root = root
        self.db = f"{(root / 'metadata.sqlite').resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(self.db, uri=True)) as db:
            self.scenes = db.execute(
                "SELECT sequence_name, _video_path FROM sequence_annots ORDER BY sequence_name"
            ).fetchall()

    def __getitem__(self, idx: int) -> tuple[str, list[Frame]]:
        """Read the annotated timestamps and camera parameters of a video.

        Args:
            idx: Scene index.
        Returns:
            Sequence ID and frames ordered by frame number.
        """
        name, path = self.scenes[idx]
        query = """
            SELECT frame_number, frame_timestamp, _image_size, _viewpoint_R, _viewpoint_T,
                   _viewpoint_focal_length, _viewpoint_principal_point, _viewpoint_colmap_distortion_coeffs
            FROM frame_annots WHERE sequence_name = ? ORDER BY frame_number
        """
        frames = []
        with closing(sqlite3.connect(self.db, uri=True)) as db:
            for number, time, size, *blobs in db.execute(query, (name,)):
                r, t, focal, principal, distortion = (np.frombuffer(b, np.float32) for b in blobs)
                pose, k = opencv_camera(np.frombuffer(size, np.int32), r.reshape(3, 3), t, focal, principal)
                frames.append(Frame(number, self.root / path, pose, k, time, distortion))
        return name, frames
