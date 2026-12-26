from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores))


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_target: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    reachable = fpr <= fpr_target
    return float(tpr[reachable].max()) if reachable.any() else 0.0


def equal_error_rate(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fnr - fpr)))
    return float((fpr[index] + fnr[index]) / 2.0)


def ks_distance(human: np.ndarray, synthetic: np.ndarray) -> float:
    # Asymptotic KS avoids noisy exact-p-value fallbacks on heavily tied features.
    return float(stats.ks_2samp(human, synthetic, method="asymp").statistic)


def wasserstein_distance(human: np.ndarray, synthetic: np.ndarray) -> float:
    return float(stats.wasserstein_distance(human, synthetic))
