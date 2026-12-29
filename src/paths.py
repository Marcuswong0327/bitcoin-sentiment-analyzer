"""Project paths used by the app, tests and setup scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CHUNKS_DIR = MODELS_DIR / "chunks"
MODEL_PATH = MODELS_DIR / "hybrid_w2v_s42_full.keras"
VOCAB_PATH = MODELS_DIR / "vocab_full.pkl"
SCALER_PATH = MODELS_DIR / "scaler_full.pkl"
CONFIG_PATH = MODELS_DIR / "config_full.json"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
DATA_DIR = ROOT / "data"
NLTK_DIR = ROOT / ".nltk_data"
REFERENCE_DIR = ROOT / "reference"
SMOKE_RESULT_PATH = REFERENCE_DIR / "smoke_test_result.json"

MODEL_SHA256 = "7d0cc922a3cabde5f5a188cad2bbd1b162361aebd6b08b2d0b49181f6ea0dc25"
MODEL_SIZE_BYTES = 63_006_979
CHUNK_ZIPS = ("part00.zip", "part01.zip", "part02.zip")
CHUNK_MEMBERS = (
    "hybrid_w2v_s42_full.keras.part00",
    "hybrid_w2v_s42_full.keras.part01",
    "hybrid_w2v_s42_full.keras.part02",
)
