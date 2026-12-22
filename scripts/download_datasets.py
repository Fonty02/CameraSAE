#!/usr/bin/env python3
"""Download image sequences and per-frame camera annotations for VGGT work.

Examples:
    uv run scripts/download_datasets.py
    uv run scripts/download_datasets.py --dataset co3d
    uv run scripts/download_datasets.py --dataset uco3d

CO3D and uCO3D always use their small official subsets.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = REPO_ROOT / "dataset"

ETH3D_IMAGE_URL = "https://www.eth3d.net/data/multi_view_training_dslr_undistorted.7z"
BLENDED_MVS_BASE_URL = "https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0"
CO3D_REPO = "https://github.com/facebookresearch/co3d.git"
UCO3D_REPO = "https://github.com/facebookresearch/uco3d.git"


def run(command: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"Già presente, salto: {destination}")
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    curl = shutil.which("curl")
    if curl:
        try:
            run([curl, "--fail", "--location", "--continue-at", "-", "--retry", "5", "--output", str(partial), url])
        except subprocess.CalledProcessError:
            if partial.exists() and partial.stat().st_size == 0:
                partial.unlink()
            raise
        partial.replace(destination)
        return

    try:
        with urllib.request.urlopen(url) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def clone_repo(url: str, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(
            f"La directory {destination} esiste già. Rimuovila o scegli un'altra --root."
        )
    run(["git", "clone", "--depth", "1", url, str(destination)])


def download_eth3d(root: Path) -> None:
    destination = root / "eth3d"
    download_file(ETH3D_IMAGE_URL, destination / Path(ETH3D_IMAGE_URL).name)
    print(
        "ETH3D: l'archivio include immagini undistorted e cameras.txt/images.txt per scena. "
        "Le pose sono annotazioni COLMAP, non pose fisiche misurate."
    )


def download_blendedmvs(root: Path) -> None:
    destination = root / "blendedmvs"
    for part in range(1, 16):
        filename = f"BlendedMVS.z{part:02d}"
        download_file(f"{BLENDED_MVS_BASE_URL}/{filename}", destination / filename)
    download_file(
        f"{BLENDED_MVS_BASE_URL}/BlendedMVS.zip",
        destination / "BlendedMVS.zip",
    )


def download_co3d(root: Path) -> None:
    destination = root / "co3d"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="camerasae-co3d-") as temporary:
        checkout = Path(temporary) / "co3d"
        clone_repo(CO3D_REPO, checkout)
        run(
            python_command(
                checkout / "co3d" / "download_dataset.py",
                ("requests", "tqdm"),
            )
            + ["--download_folder", str(destination), "--single_sequence_subset"],
            cwd=checkout,
        )


def download_uco3d(root: Path) -> None:
    destination = root / "uco3d"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="camerasae-uco3d-") as temporary:
        checkout = Path(temporary) / "uco3d"
        clone_repo(UCO3D_REPO, checkout)
        run(
            python_command(
                checkout / "dataset_download" / "download_dataset.py",
                ("requests", "tqdm"),
            )
            + [
                "--download_folder",
                str(destination),
                "--download_small_subset",
                "--use_huggingface",
            ],
            cwd=checkout,
        )


def python_command(script: Path, packages: tuple[str, ...]) -> list[str]:
    uv = shutil.which("uv")
    if not uv:
        return [sys.executable, str(script)]
    command = [uv, "run", "--no-project"]
    for package in packages:
        command.extend(("--with", package))
    return command + [str(script)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("all", "eth3d", "co3d", "blendedmvs", "uco3d"),
        default="all",
        help="Dataset da scaricare (default: all; sempre con immagini e annotazioni camera).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Directory di destinazione (default: {DEFAULT_DATASET_ROOT}).",
    )
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected = ("eth3d", "co3d", "blendedmvs", "uco3d") if args.dataset == "all" else (args.dataset,)

    print(f"Dataset selezionati: {', '.join(selected)}; destinazione: {root}")
    if "co3d" in selected:
        print("CO3D: sottoinsieme single-sequence (~8.9 GB).")
    if "uco3d" in selected:
        print("uCO3D: subset ufficiale di 52 video (~9.6 GB).")

    actions = {
        "eth3d": lambda: download_eth3d(root),
        "co3d": lambda: download_co3d(root),
        "blendedmvs": lambda: download_blendedmvs(root),
        "uco3d": lambda: download_uco3d(root),
    }
    for name in selected:
        actions[name]()


if __name__ == "__main__":
    main()
