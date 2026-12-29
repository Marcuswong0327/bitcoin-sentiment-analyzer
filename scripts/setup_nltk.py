"""Download the NLTK resources required by the cleaner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.nltk_setup import ensure_nltk_data

if __name__ == "__main__":
    path = ensure_nltk_data()
    print(f"NLTK data ready in {path}")
