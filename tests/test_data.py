import pytest
import pandas as pd
from src.data_loader import normalize_sequence, is_valid_sequence, load_dataset_file
from src.validation import validate_split, validate_dataset

def test_sequence_normalization():
    assert normalize_sequence(" acdEf ") == "ACDEF"
    assert normalize_sequence("") == ""
    assert normalize_sequence(123) == ""

def test_amino_acid_validation():
    assert is_valid_sequence("ACDEFGHIKLMNPQRSTVWY") == True
    assert is_valid_sequence("ACDEFZ") == False
    assert is_valid_sequence("ACDEF123") == False
    assert is_valid_sequence("") == False

def test_dataset_validation_logic():
    train_df = pd.DataFrame({
        "sequence": ["ACDEF", "GHIKL", "ACDEF", "MNPQR"],
        "label": [1, 0, 1, 0]
    })
    test_df = pd.DataFrame({
        "sequence": ["ACDEF", "STVWY", "ACDEFZ"],
        "label": [1, 0, 1]
    })
    
    report = validate_dataset(train_df, test_df, "test_ds")
    assert report["train_rows"] == 4
    assert report["train_pos"] == 2
    assert report["train_neg"] == 2
    assert report["train_duplicates"] == 1
    assert report["test_rows"] == 3
    assert report["train_test_overlap"] == 1
    assert report["test_invalid"] == 1
