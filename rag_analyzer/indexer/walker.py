"""
File system walker — discovers source files in a project directory.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from rag_analyzer.config import get_config


def iter_source_files(root: str | Path) -> Iterator[tuple[Path, str]]:
    """
    Yield (file_path, language) for every recognized source file under *root*.
    Skips ignored directories.
    """
    cfg = get_config()
    root = Path(root).resolve()

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in-place
        dirnames[:] = [
            d for d in dirnames if d not in cfg.IGNORE_DIRS and not d.startswith(".")
        ]
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            lang = cfg.LANG_MAP.get(ext)
            if lang:
                yield Path(dirpath) / fname, lang
