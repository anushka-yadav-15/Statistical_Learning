"""
Negative-set generation module. Implements three negative-set schemes:
  A: Original published negatives (already in dataset)
  B: Length- and composition-matched shuffled peptides
  C: Random SwissProt fragments (requires download)
"""

import numpy as np
import pandas as pd
import random
from typing import List, Optional


def shuffle_sequence_preserve_composition(seq: str, rng: np.random.Generator) -> str:
    """Shuffle amino acids of a sequence preserving composition."""
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def generate_shuffled_negatives(
    positive_seqs: List[str],
    n: Optional[int] = None,
    seed: int = 42,
) -> List[str]:
    """
    Scheme B: Generate shuffled negative sequences.
    For each positive, create a shuffled version with same length and AA composition.
    Returns list of shuffled peptides.
    """
    rng = np.random.default_rng(seed)
    if n is None:
        n = len(positive_seqs)

    shuffled = []
    pool = positive_seqs * ((n // len(positive_seqs)) + 2)  # repeat to get enough
    for i in range(n):
        seq = pool[i % len(pool)]
        shuffled.append(shuffle_sequence_preserve_composition(seq, rng))
    return shuffled[:n]


def generate_swissprot_negatives(
    positive_seqs: List[str],
    swissprot_seqs: List[str],
    seed: int = 42,
) -> List[str]:
    """
    Scheme C: Random SwissProt fragments matched to positive sequence lengths.
    For each positive, sample a random fragment of same length from SwissProt.
    """
    rng = np.random.default_rng(seed)
    lengths = [len(s) for s in positive_seqs]
    negatives = []
    # Pool all SwissProt sequences into one big string for fast fragment sampling
    big_pool = "".join(swissprot_seqs)
    max_start = len(big_pool) - max(lengths) - 1

    for length in lengths:
        start = rng.integers(0, max(1, len(big_pool) - length))
        frag = big_pool[start:start + length]
        negatives.append(frag)
    return negatives


def build_negative_set_df(
    original_df: pd.DataFrame,
    scheme: str,
    swissprot_seqs: Optional[List[str]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Build a dataset with alternative negative sequences.
    
    Schemes:
      'A' - original negatives from dataset
      'B' - shuffled composition-matched negatives
      'C' - random SwissProt fragments
    
    Returns DataFrame with positives from original + new negatives.
    """
    pos_df = original_df[original_df["label"] == 1].copy().reset_index(drop=True)
    neg_df = original_df[original_df["label"] == 0].copy().reset_index(drop=True)

    if scheme == "A":
        return original_df.copy()

    n_neg = len(neg_df)
    pos_seqs = pos_df["sequence"].tolist()

    if scheme == "B":
        new_neg_seqs = generate_shuffled_negatives(pos_seqs, n=n_neg, seed=seed)
    elif scheme == "C":
        if swissprot_seqs is None:
            raise ValueError("swissprot_seqs required for scheme C")
        new_neg_seqs = generate_swissprot_negatives(pos_seqs, swissprot_seqs, seed=seed)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    new_neg_df = pd.DataFrame({"sequence": new_neg_seqs, "label": [0] * len(new_neg_seqs)})
    result = pd.concat([pos_df[["sequence", "label"]], new_neg_df], ignore_index=True)
    return result


def get_mock_swissprot_seqs(n: int = 100, seed: int = 42) -> List[str]:
    """
    Generate mock SwissProt-like sequences for unit testing only.
    DO NOT use for actual experiments.
    """
    STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n):
        length = rng.integers(20, 200)
        seq = "".join(rng.choice(list(STANDARD_AA), size=length))
        seqs.append(seq)
    return seqs
