"""Reassemble the seed-42 Keras model from committed zip chunks."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from src.paths import (
    CHUNK_MEMBERS,
    CHUNK_ZIPS,
    CHUNKS_DIR,
    MODEL_PATH,
    MODEL_SHA256,
    MODEL_SIZE_BYTES,
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def model_is_valid(path: Path = MODEL_PATH) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == MODEL_SIZE_BYTES
        and sha256_file(path) == MODEL_SHA256
    )


def _extract_chunk(zip_path: Path, member: str, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        chosen = member if member in names else names[0]
        with archive.open(chosen) as source, open(dest, "wb") as target:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                target.write(block)


def assemble_model(force: bool = False) -> Path:
    """Return a verified path to the Keras model, rebuilding it from chunks if needed."""
    if not force and model_is_valid(MODEL_PATH):
        return MODEL_PATH

    missing = [name for name in CHUNK_ZIPS if not (CHUNKS_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Model chunks are missing: "
            + ", ".join(missing)
            + f". Expected zip files in {CHUNKS_DIR}."
        )

    tmp_dir = MODEL_PATH.parent / "_assemble_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []
    try:
        for zip_name, member in zip(CHUNK_ZIPS, CHUNK_MEMBERS, strict=True):
            part_path = tmp_dir / member
            _extract_chunk(CHUNKS_DIR / zip_name, member, part_path)
            part_paths.append(part_path)

        tmp_model = tmp_dir / "hybrid_w2v_s42_full.keras"
        with open(tmp_model, "wb") as out:
            for part_path in part_paths:
                with open(part_path, "rb") as handle:
                    while True:
                        block = handle.read(1024 * 1024)
                        if not block:
                            break
                        out.write(block)

        size = tmp_model.stat().st_size
        digest = sha256_file(tmp_model)
        if size != MODEL_SIZE_BYTES or digest != MODEL_SHA256:
            raise ValueError(
                "Reassembled model failed verification. "
                f"size={size} (expected {MODEL_SIZE_BYTES}), "
                f"sha256={digest} (expected {MODEL_SHA256})."
            )
        tmp_model.replace(MODEL_PATH)
    finally:
        if tmp_dir.exists():
            for child in tmp_dir.iterdir():
                child.unlink(missing_ok=True)
            tmp_dir.rmdir()

    return MODEL_PATH
