from __future__ import annotations

import numpy as np

from eval.metrics import compute_auc, equal_error_rate, tpr_at_fpr


def test_metrics_perfect_separation():
    human_scores = np.array([0.05, 0.1, 0.2, 0.3])
    synthetic_scores = np.array([0.7, 0.8, 0.9, 0.95])
    y_true = np.concatenate([np.zeros(4), np.ones(4)])
    scores = np.concatenate([human_scores, synthetic_scores])

    assert compute_auc(y_true, scores) == 1.0
    assert tpr_at_fpr(y_true, scores, 0.01) == 1.0
    assert equal_error_rate(y_true, scores) == 0.0


def test_metrics_chance_level():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])

    assert compute_auc(y_true, scores) == 0.5
    assert tpr_at_fpr(y_true, scores, 0.01) == 0.0
