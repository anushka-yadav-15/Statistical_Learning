"""Tests for evaluation metrics."""

import pytest
import numpy as np
from src.metrics import compute_metrics, bootstrap_ci


def test_mcc_perfect():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    m = compute_metrics(y_true, y_pred)
    assert m["mcc"] == pytest.approx(1.0)
    assert m["sensitivity"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(1.0)


def test_mcc_inverse():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    m = compute_metrics(y_true, y_pred)
    assert m["mcc"] == pytest.approx(-1.0)
    assert m["sensitivity"] == pytest.approx(0.0)
    assert m["specificity"] == pytest.approx(0.0)


def test_balanced_accuracy():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1])
    m = compute_metrics(y_true, y_pred)
    # Sensitivity = 2/2 = 1.0, Specificity = 3/4 = 0.75
    assert m["balanced_accuracy"] == pytest.approx(0.875)


def test_with_probabilities():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y_true, y_pred, y_prob)
    assert m["roc_auc"] == pytest.approx(1.0)


def test_bootstrap_ci():
    y_true = np.array([0, 0, 1, 1] * 10)
    y_pred = np.array([0, 0, 1, 1] * 10)
    ci = bootstrap_ci(y_true, y_pred, n_resamples=100, seed=42)
    assert "mean" in ci
    assert "ci_lower" in ci
    assert "ci_upper" in ci
    assert ci["ci_lower"] <= ci["mean"] <= ci["ci_upper"]
