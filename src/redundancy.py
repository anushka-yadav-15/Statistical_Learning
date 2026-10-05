"""
Redundancy analysis module: analyzes sequence similarity between train/test splits.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from src.identity import compute_all_test_identities


IDENTITY_THRESHOLDS = [0.40, 0.50, 0.70, 0.90]


def analyze_redundancy(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_name: str,
) -> Dict:
    """
    For each test sequence, compute max identity to training set.
    Returns redundancy report dict and per-sequence results DataFrame.
    """
    train_seqs = train_df["sequence"].tolist()
    test_seqs = test_df["sequence"].tolist()

    print(f"  Computing identity for {len(test_seqs)} test sequences vs {len(train_seqs)} train sequences...")
    results = compute_all_test_identities(test_seqs, train_seqs)

    identities = [r[0] for r in results]
    nearest_seqs = [r[1] for r in results]

    per_seq_df = pd.DataFrame({
        "test_sequence": test_seqs,
        "max_train_identity": identities,
        "nearest_train_sequence": nearest_seqs,
        "label": test_df["label"].tolist(),
    })

    report = {
        "dataset": dataset_name,
        "n_test": len(test_seqs),
        "n_train": len(train_seqs),
        "mean_max_identity": float(np.mean(identities)),
        "median_max_identity": float(np.median(identities)),
        "min_max_identity": float(np.min(identities)),
        "max_max_identity": float(np.max(identities)),
    }

    for threshold in IDENTITY_THRESHOLDS:
        frac = np.mean(np.array(identities) >= threshold)
        report[f"frac_above_{int(threshold*100)}pct"] = float(frac)

    return report, per_seq_df
