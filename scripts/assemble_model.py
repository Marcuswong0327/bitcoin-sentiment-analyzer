"""Rebuild and verify the seed-42 Keras model from the committed chunks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_store import assemble_model, sha256_file

if __name__ == "__main__":
    path = assemble_model()
    print(f"Model ready: {path}")
    print(f"SHA-256: {sha256_file(path)}")
