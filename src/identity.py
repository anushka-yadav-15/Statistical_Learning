"""
Sequence identity calculation module.
"""

import numpy as np
from typing import Tuple, List


def pairwise_identity(seq1: str, seq2: str) -> float:
    """
    Compute pairwise sequence identity as fraction of identical positions
    over aligned length (ungapped, simple exact-match approach).
    Uses global alignment length = max(len(seq1), len(seq2)) for conservation.
    For short peptides: uses the shorter sequence length as alignment.
    """
    if seq1 == seq2:
        return 1.0
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(seq1, seq2))
    # Denominator = length of longest sequence (penalises length mismatches)
    denom = max(len(seq1), len(seq2))
    return matches / denom


def max_identity_to_training(
    test_seq: str, train_seqs: List[str]
) -> Tuple[float, str]:
    """
    For a test sequence, find max identity against all training sequences.
    Returns (max_identity, nearest_train_sequence).
    """
    best_id = 0.0
    best_seq = ""
    for train_seq in train_seqs:
        ident = pairwise_identity(test_seq, train_seq)
        if ident > best_id:
            best_id = ident
            best_seq = train_seq
    return best_id, best_seq


def compute_all_test_identities(
    test_seqs: List[str], train_seqs: List[str]
) -> List[Tuple[float, str]]:
    """
    Compute nearest-neighbour identity for each test sequence against training set.
    Returns list of (max_identity, nearest_train_seq) for each test seq.
    """
    results = []
    train_list = list(train_seqs)
    for test_seq in test_seqs:
        max_id, nn = max_identity_to_training(test_seq, train_list)
        results.append((max_id, nn))
    return results
