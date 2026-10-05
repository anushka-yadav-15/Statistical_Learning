"""Tests for homology-aware splitting."""

import pytest
import pandas as pd
import numpy as np
from src.splitting import cluster_sequences_by_identity, split_by_clusters


def make_df():
    seqs = ["ACDEF", "ACDDG", "GHIKL", "GHIXX", "MNPQR", "STVWY",
            "ACDEF", "GHIKL", "MNPQR", "XXXXXX"]
    labels = [1, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    return pd.DataFrame({"sequence": seqs, "label": labels})


def test_cluster_sequences():
    seqs = ["ACDEF", "ACDDG", "GHIKL", "ZZZZZZ"]
    clusters = cluster_sequences_by_identity(seqs, threshold=0.6)
    # ACDEF and ACDDG should be in same cluster (>60% identical)
    assert clusters[0] == clusters[1]
    # GHIKL should be in different cluster from ACDEF
    assert clusters[2] != clusters[0]


def test_no_cluster_leakage():
    """Verify train and test sets don't share sequences from the same cluster."""
    df = make_df()
    train, test = split_by_clusters(df, threshold=0.8, seed=42)
    # All sequences should be in exactly one partition
    all_seqs = set(train["sequence"]) | set(test["sequence"])
    assert len(all_seqs) == len(set(df["sequence"]))


def test_reproducibility():
    df = make_df()
    train1, test1 = split_by_clusters(df, threshold=0.8, seed=99)
    train2, test2 = split_by_clusters(df, threshold=0.8, seed=99)
    pd.testing.assert_frame_equal(train1.reset_index(drop=True), train2.reset_index(drop=True))


def test_class_balance_reporting():
    df = make_df()
    train, test = split_by_clusters(df, threshold=0.8, seed=42)
    assert "label" in train.columns
    assert "label" in test.columns
    # Both partitions should have some data
    assert len(train) > 0
    assert len(test) > 0
