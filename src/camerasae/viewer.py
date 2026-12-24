"""Read-only local browser for the camera SAE archives."""

import csv
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import torch
from PIL import Image

from .atlas import Atlas, scene_index
from .data.dataset import load_scene
from .data.scene import Frame
from .data.uco3d import UCO3DDataset

# Fixed bins make train/validation and GT/prediction plots comparable.
BINS = {
    "rotation_deg": [5, 15, 30, 60, 90, 120, 150],
    "baseline": [0.25, 0.5, 0.75, 1, 1.5, 2, 3],
    "epipolar_deg": list(range(15, 180, 15)),
    "dispersion": [0.2, 0.4, 0.6, 0.8],
    "direction": [-0.9, -0.5, -0.1, 0.1, 0.5, 0.9],
}


@lru_cache(maxsize=64)
def _video_frames(root: Path, scene: str) -> list[Frame]:
    """Recover the annotated timestamps and distortion used during extraction."""
    videos = UCO3DDataset(root / "uco3d")
    index = next(i for i, (name, _) in enumerate(videos.scenes) if name == scene)
    return videos[index][1]


@lru_cache(maxsize=256)
def thumbnail(root: Path, out: Path, split: str, scene_id: int, index: int) -> bytes:
    """Reuse VGGT preprocessing and cache each image across all SAE selections."""
    scene = scene_index(out)[split][scene_id]
    if scene["dataset"] == "uco3d":
        frame = _video_frames(root, scene["scene"])[index]
    else:
        # Still images are already undistorted. Only the RGB output is needed.
        frame = Frame(index, root / scene["paths"][index], np.eye(3, 4), np.eye(3))
    rgb, _, _ = load_scene([frame])
    image = Image.fromarray((rgb[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def _detail(atlas: Atlas, args: dict) -> dict:
    """Join top examples to geometry and find a silent B from the same scene."""
    latent = int(args["latent"])
    source, metric = args["source"], args["metric"]
    edges = BINS[metric.split(".")[0]]
    profile = atlas.profile(latent, f"{source}.{metric}", torch.tensor(edges))
    examples = atlas.top_pairs(latent, int(args["n"]), args["distinct"] == "1")
    ids, _ = atlas._active(latent)
    silent = torch.ones(len(atlas.pairs["scene_id"]), dtype=torch.bool)
    silent[ids] = False
    for pair in examples:
        i = pair["pair_id"]
        for key in ("rotation_deg", "direction", "baseline", "fov_deg", "epipolar_deg", "F"):
            value = atlas.pairs[f"{source}.{key}"][i]
            pair[key] = value.tolist() if value.isfinite().all() else None
        start = i - pair["frame_index"] + 1
        stop = start + len(atlas.scenes[pair["scene_id"]]["paths"]) - 1
        controls = silent[start:stop].nonzero().flatten() + start
        if len(controls):
            pair["control"] = atlas.pair(int(controls[(controls - i).abs().argmin()]))
    return {"stats": atlas.statistics(latent), "examples": examples, "edges": edges,
            "selectivity": atlas.selectivity(latent),
            "profile": {k: v.tolist() for k, v in profile.items()}}


def serve(config: dict, port: int) -> None:
    """Serve only indexed runs and images on loopback."""
    root = Path(config["out_dir"])
    runs = {split: sorted(str(p.parent.relative_to(root)) for p in root.glob(f"VGGT/**/{split}.safetensors"))
            for split in config["splits"]}
    torch.set_num_threads(1)

    @lru_cache(maxsize=2)
    def archive(split: str, run: int) -> Atlas:
        return Atlas(runs[split][run], split, root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            args = dict(parse_qsl(url.query))
            try:
                if url.path == "/":
                    self.reply("text/html", Path(__file__).with_name("viewer.html").read_bytes())
                    return
                if url.path == "/runs":
                    result = runs
                elif url.path == "/matches":
                    # The report only contains associations passing the validation criteria.
                    with (root / "selectivity.csv").open(newline="") as file:
                        result = [row for row in csv.DictReader(file) if row["property"] == args["property"]]
                    result.sort(key=lambda row: float(row["train_auc"]), reverse=True)
                elif url.path == "/image":
                    jpeg = thumbnail(Path(config["dataset_root"]), root, args["split"],
                                     int(args["scene"]), int(args["frame"]))
                    self.reply("image/jpeg", jpeg)
                    return
                elif url.path in ("/summary", "/detail"):
                    atlas = archive(args["split"], int(args["run"]))
                    if url.path == "/summary":
                        result = {k: atlas.data[k].tolist() for k in ("frequency", "mean", "max", "scene_count")}
                        result["references"] = atlas.data["reference_offsets"].diff().tolist()
                        if atlas.analysis:
                            result.update(analysis=atlas.analysis, status=atlas.scores["status"].tolist())
                    else:
                        result = _detail(atlas, args)
                else:
                    self.send_error(404)
                    return
                self.reply("application/json", json.dumps(result, allow_nan=False).encode())
            except (KeyError, IndexError, ValueError, OSError) as exc:
                self.send_error(400, str(exc))

        def reply(self, mime: str, content: bytes):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"CameraSAE Atlas — http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
