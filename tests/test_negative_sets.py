"""Tests for negative set generation."""

import pytest
import pandas as pd
import numpy as np
from src.negative_sets import (
    shuffle_sequence_preserve_composition,
    generate_shuffled_negatives,
    build_negative_set_df,
    get_mock_swissprot_seqs,
)


def test_length_preservation():
    rng = np.random.default_rng(42)
    original = "ACDEFGHIKL"
    shuffled = shuffle_sequence_preserve_composition(original, rng)
    assert len(shuffled) == len(original)


def test_composition_preservation():
    rng = np.random.default_rng(42)
    original = "ACDEFGHIKL"
    shuffled = shuffle_sequence_preserve_composition(original, rng)
    assert sorted(shuffled) == sorted(original)


def test_shuffled_negatives_length():
    pos_seqs = ["ACDEF", "GHIKL", "MNPQR"]
    negs = generate_shuffled_negatives(pos_seqs, n=3, seed=42)
    assert len(negs) == 3
    for orig, shuf in zip(pos_seqs, negs):
        assert len(shuf) == len(orig)


def test_build_scheme_a():
    df = pd.DataFrame({
        "sequence": ["ACDEF", "GHIKL", "MNPQR"],
        "label": [1, 0, 0]
    })
    result = build_negative_set_df(df, scheme="A")
    assert len(result) == len(df)


def test_build_scheme_b():
    df = pd.DataFrame({
        "sequence": ["ACDEF", "GHIKL", "MNPQR"],
        "label": [1, 0, 0]
    })
    result = build_negative_set_df(df, scheme="B", seed=42)
    pos = result[result["label"] == 1]
    neg = result[result["label"] == 0]
    assert len(pos) >= 1
    assert len(neg) >= 1


def test_build_scheme_c():
    df = pd.DataFrame({
        "sequence": ["ACDEF", "GHIKL", "MNPQR"],
        "label": [1, 0, 0]
    })
    mock_swissprot = get_mock_swissprot_seqs(n=50, seed=42)
    result = build_negative_set_df(df, scheme="C", swissprot_seqs=mock_swissprot, seed=42)
    assert len(result) > 0
