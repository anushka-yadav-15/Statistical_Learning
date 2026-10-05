import pytest
from src import config

def test_config_paths():
    assert config.BASE_DIR.exists()
    assert config.DATA_DIR.name == "data"
    assert config.ESM_EMBEDDING_DIM == 320

def test_standard_amino_acids():
    assert len(config.STANDARD_AMINO_ACIDS) == 20
    assert "A" in config.STANDARD_AMINO_ACIDS
    assert "Z" not in config.STANDARD_AMINO_ACIDS
