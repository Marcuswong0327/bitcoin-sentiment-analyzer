"""The committed chunks must rebuild the verified Keras file."""

from src.model_store import assemble_model, model_is_valid, sha256_file
from src.paths import MODEL_PATH, MODEL_SHA256, MODEL_SIZE_BYTES


def test_assemble_model_matches_expected_hash():
    path = assemble_model()
    assert path == MODEL_PATH
    assert path.stat().st_size == MODEL_SIZE_BYTES
    assert sha256_file(path) == MODEL_SHA256
    assert model_is_valid(path)
