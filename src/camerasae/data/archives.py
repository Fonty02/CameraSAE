import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock


def unpack(archive: Path, *patterns: str) -> Path:
    """Extract an archive once, even when multiple runs start together.

    Args:
        archive: The .7z or final .zip file of a split archive.
        patterns: Optional 7-Zip filters for the files needed by the loader.
    Returns:
        The directory containing the extracted dataset.
    """
    target = archive.parent / "unpacked"
    with FileLock(str(archive) + ".lock"):
        if not target.exists():
            executable = shutil.which("7zz") or shutil.which("7z")
            if not executable:
                raise RuntimeError(f"Install 7-Zip (7zz or 7z) to extract {archive}")
            # Only publish the directory after 7-Zip verifies all extracted files.
            with TemporaryDirectory(dir=archive.parent) as tmp:
                subprocess.run([executable, "x", str(archive), f"-o{tmp}", *patterns], check=True)
                Path(tmp).rename(target)
    return target
