"""
Metrics module: all evaluation metrics for binary classification.
Optimized for high-throughput bootstrap confidence interval computation.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    average_precision_score, matthews_corrcoef, confusion_matrix
)
from typing import Dict, Optional


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute all required classification metrics.

    Args:
        y_true: Ground-truth labels (0/1)
        y_pred: Predicted binary labels (0/1)
        y_prob: Predicted probabilities for the positive class

    Returns:
        Dict with keys: accuracy, balanced_accuracy, sensitivity, specificity, mcc, roc_auc, pr_auc
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "mcc": mcc,
    }

    if y_prob is not None:
        try:
            # Check if there is more than 1 class present
            if len(np.unique(y_true)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
                metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
            else:
                metrics["roc_auc"] = float("nan")
                metrics["pr_auc"] = float("nan")
        except Exception:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    return metrics


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    n_resamples: int = 1000,
    seed: int = 42,
    metric: str = "mcc",
) -> Dict[str, float]:
    """
    Bootstrap 95% confidence interval for a given metric.
    Vectorized and highly optimized for speed.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)

    # Pre-generate bootstrap index matrix (n_resamples, n)
    indices = rng.integers(0, n, size=(n_resamples, n))
    values = []

    if metric == "mcc":
        sample_yt = y_true[indices]  # (n_resamples, n)
        sample_yp = y_pred[indices]

        tp = np.sum((sample_yt == 1) & (sample_yp == 1), axis=1)
        tn = np.sum((sample_yt == 0) & (sample_yp == 0), axis=1)
        fp = np.sum((sample_yt == 0) & (sample_yp == 1), axis=1)
        fn = np.sum((sample_yt == 1) & (sample_yp == 0), axis=1)

        denom = np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))
        denom[denom == 0] = 1.0  # avoid division by zero
        values = ((tp * tn - fp * fn) / denom).tolist()

    elif metric == "accuracy":
        sample_yt = y_true[indices]
        sample_yp = y_pred[indices]
        values = (np.mean(sample_yt == sample_yp, axis=1)).tolist()

    else:
        # Fallback to general loop
        for idx in indices:
            yt = y_true[idx]
            yp = y_pred[idx]
            yprob = y_prob[idx] if y_prob is not None else None
            try:
                m = compute_metrics(yt, yp, yprob)
                values.append(m[metric])
            except Exception:
                pass

    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "ci_lower": float(np.percentile(arr, 2.5)),
        "ci_upper": float(np.percentile(arr, 97.5)),
    }
