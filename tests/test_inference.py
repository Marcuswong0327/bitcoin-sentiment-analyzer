"""Inference must reproduce the verified smoke-test probabilities."""

from __future__ import annotations

import json

import numpy as np

from src.inference import analyse_tweet, load_model
from src.model_store import assemble_model
from src.paths import SMOKE_RESULT_PATH


def setup_module():
    assemble_model()
    load_model()


def _samples():
    return json.loads(SMOKE_RESULT_PATH.read_text(encoding="utf-8"))["samples"]


def test_smoke_test_tweets_match_expected_probabilities():
    for sample in _samples():
        use_mean = sample["metadata_raw"] is None
        result = analyse_tweet(
            sample["text"],
            metadata=sample["metadata_raw"],
            use_mean_metadata=use_mean,
            explain=True,
        )
        assert result["clean"] == sample["clean"]
        assert result["token_ids"] == sample["tokens"]
        assert result["prediction"] == sample["prediction"]
        for label, expected in sample["probabilities"].items():
            assert abs(result["probabilities"][label] - expected) < 5e-4
        np.testing.assert_allclose(
            result["metadata_scaled"],
            sample["metadata_scaled"],
            atol=1e-6,
        )
        expected_drops = {item["token"]: item["drop"] for item in sample["occlusion"]}
        actual_drops = {item["token"]: item["drop"] for item in result["occlusion"]}
        assert actual_drops.keys() == expected_drops.keys()
        for token, expected in expected_drops.items():
            assert abs(actual_drops[token] - expected) < 5e-4


def test_positive_example_is_about_0_9993():
    sample = _samples()[0]
    result = analyse_tweet(
        sample["text"],
        metadata=sample["metadata_raw"],
        explain=False,
    )
    assert result["prediction"] == "Positive"
    assert abs(result["probabilities"]["Positive"] - 0.9993) < 5e-5
