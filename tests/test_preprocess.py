"""Preprocessing must match the verified smoke-test encoding."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.paths import SMOKE_RESULT_PATH
from src.preprocess import (
    clean_one,
    count_hashtags_from_text,
    encode_tokens,
    scale_metadata,
)


def _smoke_samples():
    payload = json.loads(SMOKE_RESULT_PATH.read_text(encoding="utf-8"))
    return payload["samples"]


def test_clean_and_encode_match_smoke_test():
    for sample in _smoke_samples():
        cleaned = clean_one(sample["text"])
        assert cleaned == sample["clean"]
        encoded = encode_tokens([cleaned.split()])[0].tolist()
        assert encoded == sample["tokens"]


def test_positive_example_metadata_scaling():
    sample = _smoke_samples()[0]
    frame = pd.DataFrame([sample["metadata_raw"]])
    scaled = scale_metadata(frame)[0]
    np.testing.assert_allclose(scaled, sample["metadata_scaled"], atol=1e-6)


def test_hashtag_count_from_text():
    text = "@user This is an exciting chance to buy #Bitcoin! Prices look nice"
    assert count_hashtags_from_text(text) == 1
