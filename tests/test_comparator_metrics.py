import numpy as np

from src.icu.comparators.metrics import compute_binary_metrics


def test_compute_binary_metrics_includes_paper_facing_fields():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.7, 0.2, 0.8])
    lead_hours = np.array([6.0, 4.0, 8.0, 2.0])
    metrics = compute_binary_metrics(y_true, y_prob, lead_hours=lead_hours)
    assert "ece" in metrics
    assert "lead_time_precision_at_recall_050" in metrics


def test_compute_binary_metrics_returns_expected_keys():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.7, 0.2, 0.8])
    metrics = compute_binary_metrics(y_true, y_prob)
    expected_keys = {"count", "auroc", "auprc", "brier", "ece"}
    assert expected_keys.issubset(metrics.keys())


def test_compute_binary_metrics_handles_single_class():
    y_true = np.array([0, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.3])
    metrics = compute_binary_metrics(y_true, y_prob)
    assert metrics["count"] == 3
    assert np.isnan(metrics["auroc"])
