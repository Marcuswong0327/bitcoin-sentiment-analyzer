"""Load verified result tables and figures. Numbers are never invented here."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.paths import FIGURES_DIR, TABLES_DIR

# Headline figures copied from the verified write-up and the source tables.
HEADLINE = {
    "macro_f1_mean": 0.8872,
    "macro_f1_sd": 0.0017,
    "accuracy_mean": 0.9039,
    "accuracy_sd": 0.0016,
    "roc_auc_mean": 0.9691,
    "roc_auc_sd": 0.0004,
    "test_tweets": 134_261,
    "modelled_tweets": 671_304,
    "raw_rows": 1_000_025,
    "kappa": 0.4250,
    "positive_pct": 53.0,
    "neutral_pct": 29.9,
    "negative_pct": 17.1,
    "ablation_metadata_only": 0.3655,
    "ablation_text_only": 0.8882,
    "ablation_full": 0.8872,
    "perm_text_drop": 0.5533,
    "perm_metadata_max": 0.00015,
}

# Confusion-matrix row percentages from the verified write-up (seed-averaged).
CONFUSION_HYBRID_PCT = {
    "Negative": {"Negative": 89.3, "Neutral": 4.7, "Positive": 6.0},
    "Neutral": {"Negative": 4.3, "Neutral": 92.6, "Positive": 3.1},
    "Positive": {"Negative": 6.4, "Neutral": 3.3, "Positive": 90.3},
}


@lru_cache(maxsize=None)
def load_table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Result table not found: {path}")
    return pd.read_csv(path)


def figure_path(name: str) -> Path:
    path = FIGURES_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Result figure not found: {path}")
    return path


def benchmark_table() -> pd.DataFrame:
    """Five-seed benchmark. Drops the stale 4-seed Text-Only row."""
    frame = load_table("tbl_model_benchmark_mean_sd.csv").copy()
    frame = frame[frame["n_seeds"] == 5].reset_index(drop=True)
    return frame.sort_values("Macro-F1 mean", ascending=False).reset_index(drop=True)


def pretty_benchmark_table() -> pd.DataFrame:
    frame = load_table("tbl_model_benchmark_pretty.csv").copy()
    return frame[frame["n_seeds"] == 5].reset_index(drop=True)
