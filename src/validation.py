"""
Validation module for sequence datasets.
"""

from typing import Dict, Any
import pandas as pd
from src.data_loader import is_valid_sequence


def validate_split(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze single dataset split (train or test)."""
    total_rows = len(df)
    positives = (df["label"] == 1).sum()
    negatives = (df["label"] == 0).sum()
    duplicates = df.duplicated(subset=["sequence"]).sum()
    invalid_seqs = (~df["sequence"].apply(is_valid_sequence)).sum()
    
    return {
        "total_rows": total_rows,
        "positives": int(positives),
        "negatives": int(negatives),
        "duplicates": int(duplicates),
        "invalid_sequences": int(invalid_seqs),
    }


def validate_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
    """
    Perform full validation across train and test partitions for a dataset.
    """
    train_stats = validate_split(train_df)
    test_stats = validate_split(test_df)
    
    train_seqs = set(train_df["sequence"])
    test_seqs = set(test_df["sequence"])
    overlap_count = len(train_seqs.intersection(test_seqs))
    
    report = {
        "dataset_name": dataset_name,
        "train_rows": train_stats["total_rows"],
        "train_pos": train_stats["positives"],
        "train_neg": train_stats["negatives"],
        "train_duplicates": train_stats["duplicates"],
        "train_invalid": train_stats["invalid_sequences"],
        "test_rows": test_stats["total_rows"],
        "test_pos": test_stats["positives"],
        "test_neg": test_stats["negatives"],
        "test_duplicates": test_stats["duplicates"],
        "test_invalid": test_stats["invalid_sequences"],
        "train_test_overlap": overlap_count,
        "total_invalid": train_stats["invalid_sequences"] + test_stats["invalid_sequences"],
    }
    return report
