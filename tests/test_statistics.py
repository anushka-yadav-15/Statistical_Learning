"""
Tests for src/statistics.py: Wilcoxon, McNemar, Holm-Bonferroni.
"""

import numpy as np
import pytest
from src.statistics import (
    wilcoxon_paired_test,
    mcnemar_test,
    holm_bonferroni,
    compare_models_across_datasets,
)


def test_wilcoxon_paired_test():
    # Clearly different paired scores
    scores_a = [0.85, 0.88, 0.92, 0.89, 0.95, 0.90]
    scores_b = [0.60, 0.65, 0.62, 0.58, 0.63, 0.61]
    res = wilcoxon_paired_test(scores_a, scores_b)
    assert res["p_value"] < 0.05
    assert not np.isnan(res["statistic"])


def test_mcnemar_test():
    y_true = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0])
    y_pred_a = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0])  # perfect
    y_pred_b = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])  # inverted

    res = mcnemar_test(y_true, y_pred_a, y_pred_b)
    assert res["b"] == 10  # A correct, B wrong
    assert res["c"] == 0
    assert res["p_value"] < 0.01

    # Identical predictions
    res_same = mcnemar_test(y_true, y_pred_a, y_pred_a)
    assert res_same["p_value"] == 1.0


def test_holm_bonferroni():
    p_vals = [0.001, 0.02, 0.04, 0.15]
    adj = holm_bonferroni(p_vals)
    assert len(adj) == len(p_vals)
    # Monotonicity: adjusted p-value should never decrease for larger raw p
    assert adj[0] <= adj[1] <= adj[2] <= adj[3]
    # Smallest p gets multiplied by N=4
    assert adj[0] == pytest.approx(0.004)


def test_compare_models_across_datasets():
    results = {
        "model_a": {"ds1": 0.85, "ds2": 0.90, "ds3": 0.88},
        "model_b": {"ds1": 0.60, "ds2": 0.65, "ds3": 0.62},
    }
    comp = compare_models_across_datasets(results)
    assert "model_a_vs_model_b" in comp
    assert "p_raw" in comp["model_a_vs_model_b"]
    assert "significant" in comp["model_a_vs_model_b"]
