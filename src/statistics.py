"""
Statistical testing module: bootstrap CIs, Wilcoxon, McNemar, Holm-Bonferroni.
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional


def wilcoxon_paired_test(scores_a: List[float], scores_b: List[float]) -> Dict:
    """
    Paired Wilcoxon signed-rank test.
    H0: no difference in paired metric values.
    """
    try:
        stat, p = stats.wilcoxon(scores_a, scores_b)
        return {"statistic": float(stat), "p_value": float(p)}
    except Exception as e:
        return {"statistic": float("nan"), "p_value": float("nan"), "error": str(e)}


def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> Dict:
    """
    McNemar test comparing two classifiers on same test set.
    Only valid for paired predictions on same samples.
    """
    b = int(np.sum((y_pred_a == y_true) & (y_pred_b != y_true)))  # A correct, B wrong
    c = int(np.sum((y_pred_a != y_true) & (y_pred_b == y_true)))  # A wrong, B correct

    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}

    # chi-square with continuity correction
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1 - stats.chi2.cdf(chi2, df=1)
    return {"b": b, "c": c, "statistic": float(chi2), "p_value": float(p)}


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """
    Holm-Bonferroni correction for multiple comparisons.
    Returns adjusted p-values (reject if p_adj <= alpha).
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    running_max = 0.0

    for rank, (orig_idx, p) in enumerate(indexed):
        adj = p * (n - rank)
        adj = min(adj, 1.0)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max

    return adjusted


def compare_models_across_datasets(
    results: Dict,  # {model_name: {dataset_name: mcc_value}}
    alpha: float = 0.05,
) -> Dict:
    """
    Run pairwise Wilcoxon tests between all model pairs across datasets,
    then apply Holm-Bonferroni correction.
    """
    model_names = list(results.keys())
    dataset_names = list(next(iter(results.values())).keys())

    model_scores = {}
    for m in model_names:
        model_scores[m] = [results[m].get(d, float("nan")) for d in dataset_names]

    p_values = []
    comparisons = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a = model_names[i]
            b = model_names[j]
            sa = [v for v in model_scores[a] if not np.isnan(v)]
            sb = [v for v in model_scores[b] if not np.isnan(v)]
            if len(sa) < 2:
                result = {"p_value": float("nan")}
            else:
                result = wilcoxon_paired_test(sa, sb)
            comparisons.append((a, b))
            p_values.append(result["p_value"])

    adjusted = holm_bonferroni(p_values)

    output = {}
    for (a, b), p_raw, p_adj in zip(comparisons, p_values, adjusted):
        key = f"{a}_vs_{b}"
        output[key] = {
            "p_raw": p_raw,
            "p_adjusted": p_adj,
            "significant": p_adj <= alpha,
        }

    return output
