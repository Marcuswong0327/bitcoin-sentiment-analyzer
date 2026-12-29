"""Model loading, batched prediction and token occlusion."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

from src.model_store import assemble_model
from src.preprocess import (
    META_COLS,
    clean_one,
    encode_tokens,
    load_config,
    load_vocab,
    mean_metadata_matrix,
    scale_metadata,
    vocabulary_coverage,
)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

CLASSES = ["Negative", "Neutral", "Positive"]
_MODEL = None


def load_model():
    """Load the Keras model once per process."""
    global _MODEL
    if _MODEL is None:
        import tensorflow as tf

        model_path = assemble_model()
        _MODEL = tf.keras.models.load_model(model_path)
    return _MODEL


def _as_probability_dict(row: np.ndarray) -> dict[str, float]:
    return {label: float(row[index]) for index, label in enumerate(CLASSES)}


def predict_arrays(token_ids: np.ndarray, metadata: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model = load_model()
    token_ids = np.asarray(token_ids, dtype="int32")
    metadata = np.asarray(metadata, dtype="float32")
    return np.asarray(
        model.predict([token_ids, metadata], batch_size=batch_size, verbose=0),
        dtype="float32",
    )


def analyse_tweet(
    text: str,
    metadata: dict[str, Any] | None = None,
    use_mean_metadata: bool = False,
    explain: bool = True,
) -> dict[str, Any]:
    """Clean, predict and optionally explain one tweet."""
    cleaned = clean_one(text)
    tokens = cleaned.split()
    token_ids = encode_tokens([tokens])
    if use_mean_metadata or metadata is None:
        scaled = mean_metadata_matrix(1)
        raw_meta = None
    else:
        frame = pd.DataFrame([metadata], columns=META_COLS)
        scaled = scale_metadata(frame)
        raw_meta = {column: metadata[column] for column in META_COLS}

    probabilities = predict_arrays(token_ids, scaled, batch_size=32)[0]
    class_index = int(probabilities.argmax())
    coverage = vocabulary_coverage(tokens)
    result: dict[str, Any] = {
        "text": text,
        "clean": cleaned,
        "tokens": tokens,
        "token_ids": token_ids[0].tolist(),
        "metadata_raw": raw_meta,
        "metadata_scaled": scaled[0].tolist(),
        "probabilities": _as_probability_dict(probabilities),
        "prediction": CLASSES[class_index],
        "confidence": float(probabilities[class_index]),
        "coverage": coverage,
        "occlusion": [],
        "explanation": "",
    }
    if explain and tokens:
        result["occlusion"] = token_occlusion(token_ids, scaled, class_index)
        result["explanation"] = explain_prediction(result)
    elif not tokens:
        result["explanation"] = (
            "After cleaning, no usable words remained, so the model cannot analyse this text."
        )
    return result


def token_occlusion(
    token_ids: np.ndarray,
    metadata: np.ndarray,
    class_index: int,
) -> list[dict[str, Any]]:
    """Leave-one-token-out scores for known tokens (id > 1)."""
    sequence = np.asarray(token_ids[0], dtype="int32")
    positions = np.where(sequence > 1)[0]
    if len(positions) == 0:
        return []

    variants = np.repeat(token_ids, len(positions) + 1, axis=0)
    for row, position in enumerate(positions, start=1):
        variants[row, position] = 0
    meta = np.repeat(metadata, len(variants), axis=0)
    probabilities = predict_arrays(variants, meta, batch_size=1024)
    inverse_vocab = {index: word for word, index in load_vocab().items()}
    baseline = float(probabilities[0, class_index])
    rows = []
    for row, position in enumerate(positions, start=1):
        token_id = int(sequence[position])
        rows.append(
            {
                "token": inverse_vocab.get(token_id, "?"),
                "position": int(position),
                "drop": float(baseline - probabilities[row, class_index]),
            }
        )
    return rows


def explain_prediction(result: dict[str, Any]) -> str:
    prediction = result["prediction"]
    confidence = result["confidence"]
    occlusion = result.get("occlusion") or []
    if not result["tokens"]:
        return "After cleaning, no usable words remained, so the model cannot analyse this text."
    if not occlusion:
        return (
            f"The model predicts {prediction} with {confidence:.1%} confidence. "
            "None of the remaining words are in the training vocabulary, so a word-level "
            "explanation is not available."
        )

    supporters = sorted(
        [item for item in occlusion if item["drop"] > 0],
        key=lambda item: item["drop"],
        reverse=True,
    )
    opposers = sorted(
        [item for item in occlusion if item["drop"] < 0],
        key=lambda item: item["drop"],
    )
    parts = [
        f"The model predicts {prediction} with {confidence:.1%} confidence."
    ]
    if supporters:
        names = ", ".join(f"“{item['token']}”" for item in supporters[:3])
        parts.append(
            f"The words that most support this prediction are {names}: "
            "masking them lowers the predicted-class probability."
        )
    if opposers:
        names = ", ".join(f"“{item['token']}”" for item in opposers[:2])
        parts.append(
            f"By contrast, {names} pull against the prediction: "
            "masking them raises the predicted-class probability."
        )
    if result["coverage"]["mostly_unknown"]:
        parts.append(
            "Most cleaned words are unknown to the vocabulary, so treat this result with caution."
        )
    return " ".join(parts)


def predict_texts(
    texts: list[str],
    metadata_frame: pd.DataFrame | None = None,
    use_mean_metadata: bool = False,
    batch_size: int = 512,
    progress_callback=None,
) -> pd.DataFrame:
    """Predict a list of tweets. Returns labels, probabilities and cleaned text."""
    cleaned = [clean_one(text) for text in texts]
    tokens = [item.split() for item in cleaned]
    token_ids = encode_tokens(tokens)
    if use_mean_metadata or metadata_frame is None:
        scaled = mean_metadata_matrix(len(texts))
    else:
        scaled = scale_metadata(metadata_frame)

    outputs = []
    n_rows = len(texts)
    for start in range(0, n_rows, batch_size):
        stop = min(start + batch_size, n_rows)
        outputs.append(
            predict_arrays(token_ids[start:stop], scaled[start:stop], batch_size=batch_size)
        )
        if progress_callback is not None:
            progress_callback(stop / n_rows if n_rows else 1.0)
    probabilities = np.vstack(outputs) if outputs else np.zeros((0, 3), dtype="float32")
    labels = [CLASSES[int(index)] for index in probabilities.argmax(axis=1)] if n_rows else []
    coverage = [vocabulary_coverage(item) for item in tokens]
    return pd.DataFrame(
        {
            "cleaned_text": cleaned,
            "predicted_label": labels,
            "prob_negative": probabilities[:, 0] if n_rows else [],
            "prob_neutral": probabilities[:, 1] if n_rows else [],
            "prob_positive": probabilities[:, 2] if n_rows else [],
            "confidence": probabilities.max(axis=1) if n_rows else [],
            "n_cleaned_tokens": [item["n_tokens"] for item in coverage],
            "unknown_token_share": [item["unknown_share"] for item in coverage],
        }
    )


def load_config_classes() -> list[str]:
    return list(load_config()["CLASSES"])
