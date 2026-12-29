"""Exact training-time cleaning, encoding and metadata scaling.

These functions follow PREPROCESSING_NOTES.md and the production pipeline.
Do not import fyp_full_pipeline.py: importing that file starts training.
"""

from __future__ import annotations

import json
import pickle
import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.nltk_setup import ensure_nltk_data
from src.paths import CONFIG_PATH, SCALER_PATH, VOCAB_PATH

HASHTAG_RE = re.compile(r"#\w+")
META_COLS = [
    "user_followers",
    "user_friends",
    "user_favourites",
    "user_verified",
    "n_hashtags",
]
LOG_COLS = ["user_followers", "user_friends", "user_favourites", "n_hashtags"]
KEEP_STOPWORDS = {"no", "not", "nor", "against"}


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_vocab() -> dict[str, int]:
    with open(VOCAB_PATH, "rb") as handle:
        vocab = pickle.load(handle)
    if not isinstance(vocab, dict):
        raise TypeError("vocab_full.pkl must contain a dict of word to id.")
    return vocab


@lru_cache(maxsize=1)
def load_scaler():
    with open(SCALER_PATH, "rb") as handle:
        return pickle.load(handle)


@lru_cache(maxsize=1)
def _cleaning_tools():
    ensure_nltk_data()
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    stop = set(stopwords.words("english")) - KEEP_STOPWORDS
    return stop, WordNetLemmatizer()


def clean_one(text: Any) -> str:
    """Clean one tweet exactly as in training."""
    stop, lemmatiser = _cleaning_tools()
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(
        lemmatiser.lemmatize(w) for w in t.split() if len(w) > 1 and w not in stop
    )


def encode_tokens(tokens_list: list[list[str]]) -> np.ndarray:
    """Map tokens to ids, keep the last 27 tokens and pad on the left."""
    vocab = load_vocab()
    maxlen = int(load_config()["MAXLEN"])
    encoded = np.zeros((len(tokens_list), maxlen), dtype="int32")
    for row, tokens in enumerate(tokens_list):
        ids = [vocab.get(word, 1) for word in tokens][-maxlen:]
        if ids:
            encoded[row, -len(ids) :] = ids
    return encoded


def count_hashtags_from_text(text: Any) -> int:
    return len(HASHTAG_RE.findall(str(text)))


def count_hashtags_from_column(value: Any) -> int:
    """Count hashtags the way the training CSV column was counted."""
    text = "[]" if pd.isna(value) else str(value)
    stripped = text.strip()
    return text.count(",") + int(stripped != "[]")


def parse_verified(value: Any) -> int:
    """Training mapped verified to 1 only when the upper-cased string equals TRUE."""
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return int(value)
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return int(value)
    return int(str(value).strip().upper() == "TRUE")


def default_raw_metadata() -> dict[str, float]:
    """Raw values whose scaled features equal the training mean (zeros)."""
    scaler = load_scaler()
    values = {}
    for index, column in enumerate(META_COLS):
        mean = float(scaler.mean_[index])
        values[column] = float(np.expm1(mean)) if column in LOG_COLS else mean
    values["user_verified"] = 0.0
    return values


def prepare_metadata_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a float metadata frame in the training column order."""
    missing = [column for column in META_COLS if column not in frame.columns]
    if missing:
        raise ValueError(f"Metadata is missing columns: {missing}")
    meta = frame[META_COLS].copy()
    for column in ("user_followers", "user_friends", "user_favourites", "n_hashtags"):
        meta[column] = pd.to_numeric(meta[column], errors="coerce")
    meta["user_favourites"] = meta["user_favourites"].fillna(0)
    meta["n_hashtags"] = meta["n_hashtags"].fillna(0)
    meta["user_verified"] = meta["user_verified"].map(parse_verified)
    defaults = default_raw_metadata()
    meta["user_followers"] = meta["user_followers"].fillna(defaults["user_followers"])
    meta["user_friends"] = meta["user_friends"].fillna(defaults["user_friends"])
    if (meta[["user_followers", "user_friends", "user_favourites", "n_hashtags"]] < 0).any().any():
        raise ValueError("Metadata counts must be finite and non-negative.")
    if not np.isfinite(meta[META_COLS].astype(float).to_numpy()).all():
        raise ValueError("Metadata counts must be finite and non-negative.")
    return meta.astype(float)


def scale_metadata(frame: pd.DataFrame) -> np.ndarray:
    """Apply log1p to count features, then the training StandardScaler."""
    meta = prepare_metadata_frame(frame)
    transformed = meta.copy()
    for column in LOG_COLS:
        transformed[column] = np.log1p(transformed[column])
    scaler = load_scaler()
    return scaler.transform(transformed[META_COLS]).astype("float32")


def mean_metadata_matrix(n_rows: int) -> np.ndarray:
    """Scaled training-mean metadata: a zero vector for each row."""
    return np.zeros((n_rows, len(META_COLS)), dtype="float32")


def vocabulary_coverage(tokens: list[str]) -> dict[str, Any]:
    vocab = load_vocab()
    known = [token for token in tokens if token in vocab]
    unknown = [token for token in tokens if token not in vocab]
    total = len(tokens)
    unknown_share = (len(unknown) / total) if total else 1.0
    return {
        "n_tokens": total,
        "n_known": len(known),
        "n_unknown": len(unknown),
        "unknown_share": unknown_share,
        "unknown_tokens": unknown,
        "mostly_unknown": total > 0 and unknown_share >= 0.5,
    }
