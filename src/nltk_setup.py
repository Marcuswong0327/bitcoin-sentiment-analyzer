"""Ensure NLTK stopwords, WordNet and OMW data are available.

NLTK 3.10 refuses data directories that are group- or world-writable, and its
built-in downloader can fail behind some network filters. This module downloads
the official zip packages with urllib when needed, extracts them into a private
directory, and points NLTK at that directory.
"""

from __future__ import annotations

import os
import stat
import zipfile
from pathlib import Path
from urllib.request import urlopen

import nltk

from src.paths import NLTK_DIR

PACKAGES = {
    "stopwords": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip",
    "wordnet": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
    "omw-1.4": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/omw-1.4.zip",
}

_READY = False


def _make_private(path: Path) -> None:
    if not path.exists():
        return
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            target = Path(root) / name
            mode = target.stat().st_mode
            target.chmod(mode & ~(stat.S_IWGRP | stat.S_IWOTH))
        root_path = Path(root)
        root_path.chmod(root_path.stat().st_mode & ~(stat.S_IWGRP | stat.S_IWOTH))


def _resource_present(name: str) -> bool:
    try:
        nltk.data.find(f"corpora/{name}")
        return True
    except LookupError:
        return False


def _download_package(name: str, url: str, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{name}.zip"
    with urlopen(url, timeout=120) as response, open(zip_path, "wb") as handle:
        handle.write(response.read())
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest_dir)
    zip_path.unlink(missing_ok=True)


def ensure_nltk_data() -> Path:
    """Make stopwords, wordnet and omw-1.4 importable. Safe to call repeatedly."""
    global _READY
    corpora_dir = NLTK_DIR / "corpora"
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    _make_private(NLTK_DIR)

    nltk_path = str(NLTK_DIR)
    if nltk_path not in nltk.data.path:
        nltk.data.path.insert(0, nltk_path)
    os.environ["NLTK_DATA"] = nltk_path

    if _READY and all(_resource_present(name) for name in PACKAGES):
        return NLTK_DIR

    missing = [name for name in PACKAGES if not _resource_present(name)]
    if missing:
        # Prefer a normal NLTK download; fall back to the official zip files.
        try:
            for name in missing:
                nltk.download(name, download_dir=str(NLTK_DIR), quiet=True)
        except Exception:
            pass
        _make_private(NLTK_DIR)
        still_missing = [name for name in PACKAGES if not _resource_present(name)]
        for name in still_missing:
            _download_package(name, PACKAGES[name], corpora_dir)
        _make_private(NLTK_DIR)

    missing = [name for name in PACKAGES if not _resource_present(name)]
    if missing:
        raise RuntimeError(
            "NLTK data could not be loaded: "
            + ", ".join(missing)
            + ". Check the network connection and try again."
        )
    _READY = True
    return NLTK_DIR
