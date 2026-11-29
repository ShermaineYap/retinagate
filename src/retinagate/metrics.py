"""Screening metrics with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Largest threshold t such that sensitivity(p >= t) >= target."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(k, 0)])


def threshold_for_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Smallest threshold t such that specificity(p < t) >= target."""
    neg = np.sort(p[y == 0])
    k = int(np.ceil(target * len(neg))) - 1
    return float(np.nextafter(neg[max(k, 0)], 1.0))


def binary_stats(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    n = len(y)
    return dict(
        n=n, tp=tp, fn=fn, tn=tn, fp=fp,
        sensitivity=tp / max(tp + fn, 1),
        specificity=tn / max(tn + fp, 1),
        ppv=tp / max(tp + fp, 1),
        npv=tn / max(tn + fn, 1),
        missed_per_1000=1000 * fn / max(n, 1),
        unnecessary_referrals_per_1000=1000 * fp / max(n, 1),
        prevalence=(tp + fn) / max(n, 1),
    )


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append(dict(bin=b, n=int(m.sum()), mean_pred=float(p[m].mean()),
                            frac_pos=float(y[m].mean())))
    return out


def bootstrap_ci(fn, *arrays, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of a scalar statistic fn(*arrays) (resampling rows)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = [a[idx] for a in arrays]
        try:
            vals.append(fn(*sub))
        except ValueError:  # e.g. single class in resample
            continue
    vals = np.asarray(vals)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def auroc_with_ci(y, p, seed=0, n_boot=2000):
    auc = float(roc_auc_score(y, p))
    lo, hi = bootstrap_ci(lambda a, b: roc_auc_score(a, b), y, p, n_boot=n_boot, seed=seed)
    return dict(value=auc, ci=[lo, hi])


def stat_with_ci(y, pred, key, seed=0, n_boot=2000):
    val = binary_stats(y, pred)[key]
    lo, hi = bootstrap_ci(lambda a, b: binary_stats(a, b)[key], y, pred,
                          n_boot=n_boot, seed=seed)
    return dict(value=float(val), ci=[lo, hi])
