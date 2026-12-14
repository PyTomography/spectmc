"""Where the library keeps what it computes once: compiled kernels, camera tables, back projectors."""
from __future__ import annotations

import os
from pathlib import Path


def cache_dir() -> Path:
    """The cache folder: the environment variable ``SPECTMC_CACHE``, or ``~/.cache/spectmc``."""
    folder = Path(os.environ.get("SPECTMC_CACHE") or Path.home() / ".cache" / "spectmc")
    folder.mkdir(parents=True, exist_ok=True)
    return folder
