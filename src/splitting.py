"""
Homology-aware splitting module using greedy cluster-based splitting.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

from src.identity import pairwise_identity
from src.config import DEFAULT_SEED


def cluster_sequences_by_identity(seqs: List[str], threshold: float) -> List[int]:
    """
    Greedy single-linkage clustering: assign each sequence to first cluster
    where it has identity >= threshold with any member; otherwise new cluster.

    Returns list of cluster IDs, one per sequence.
    """
    clusters = []
    centroids: List[List[str]] = []

    for seq in seqs:
        assigned = False
        for cid, members in enumerate(centroids):
            for member in members:
                if pairwise_identity(seq, member) >= threshold:
                    clusters.append(cid)
                    members.append(seq)
                    assigned = True
                    break
            if assigned:
                break
        if not assigned:
            clusters.append(len(centroids))
            centroids.append([seq])

    return clusters


def split_by_clusters(
    df: pd.DataFrame,
    threshold: float,
    test_frac: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a dataset into train/test such that sequences in the same cluster
    are never split across train and test.

    Args:
        df: DataFrame with 'sequence' and 'label' columns
        threshold: Identity threshold for clustering (e.g. 0.70)
        test_frac: Fraction of data to place in test
        seed: Random seed for reproducibility

    Returns:
        train_df, test_df
    """
    seqs = df["sequence"].tolist()
    print(f"    Clustering {len(seqs)} sequences at {threshold*100:.0f}% identity threshold...")
    cluster_ids = cluster_sequences_by_identity(seqs, threshold)

    df = df.copy().reset_index(drop=True)
    df["_cluster"] = cluster_ids

    unique_clusters = list(set(cluster_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_clusters)

    n_test_target = int(len(df) * test_frac)
    test_clusters = []
    test_count = 0

    for cid in unique_clusters:
        cluster_size = sum(1 for c in cluster_ids if c == cid)
        if test_count < n_test_target:
            test_clusters.append(cid)
            test_count += cluster_size

    test_mask = df["_cluster"].isin(test_clusters)
    train_df = df[~test_mask].drop(columns=["_cluster"]).reset_index(drop=True)
    test_df = df[test_mask].drop(columns=["_cluster"]).reset_index(drop=True)

    return train_df, test_df


def generate_all_splits(
    df: pd.DataFrame,
    thresholds: List[float] = [0.90, 0.70, 0.50, 0.40],
    test_frac: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Generate homology-aware splits at multiple identity thresholds.
    Also returns 'random' split as baseline.
    """
    splits = {}

    # Random split (baseline)
    idx = np.arange(len(df))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    split_pt = int(len(df) * (1 - test_frac))
    train_idx, test_idx = idx[:split_pt], idx[split_pt:]
    splits["random"] = (df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True))

    for threshold in thresholds:
        key = f"homology_{int(threshold*100)}"
        train_df, test_df = split_by_clusters(df, threshold=threshold, test_frac=test_frac, seed=seed)
        splits[key] = (train_df, test_df)

    return splits
