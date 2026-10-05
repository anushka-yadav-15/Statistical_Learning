"""Tests for sequence identity computation."""

import pytest
from src.identity import pairwise_identity, max_identity_to_training, compute_all_test_identities


def test_identical_sequences():
    assert pairwise_identity("ACDEF", "ACDEF") == 1.0


def test_completely_different():
    id_ = pairwise_identity("AAAAA", "CCCCC")
    assert id_ == 0.0


def test_partial_match():
    id_ = pairwise_identity("ACDEF", "ACDXX")
    assert 0.0 < id_ < 1.0


def test_length_mismatch():
    id_ = pairwise_identity("ACDEF", "ACD")
    # 3 matches out of max_len=5
    assert abs(id_ - 0.6) < 1e-9


def test_max_identity_to_training():
    train_seqs = ["ACDEF", "GHIKL", "MNPQR"]
    max_id, nn = max_identity_to_training("ACDEF", train_seqs)
    assert max_id == 1.0
    assert nn == "ACDEF"


def test_compute_all_test_identities():
    train = ["ACDEF", "GHIKL"]
    test = ["ACDEF", "ZZZZZ"]
    results = compute_all_test_identities(test, train)
    assert results[0][0] == 1.0
    assert results[1][0] == 0.0
