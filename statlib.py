from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

from utils import metric_panel


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def fast_delong(scores: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    y = np.asarray(y).astype(bool)
    pos = scores[:, y]
    neg = scores[:, ~y]
    m = pos.shape[1]
    n = neg.shape[1]
    k = scores.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_test(score_a: np.ndarray, score_b: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    aucs, cov = fast_delong(np.vstack([score_a, score_b]), y)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff), "se": float(np.sqrt(max(var, 0))),
            "z": float(z), "p": float(p)}


def delong_ci(score: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float]:
    aucs, cov = fast_delong(np.atleast_2d(score), y)
    se = float(np.sqrt(cov[0, 0]))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(aucs[0]), float(aucs[0] - z * se), float(aucs[0] + z * se)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def group_bootstrap_indices(groups: Sequence, n_boot: int, seed: int) -> List[np.ndarray]:
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def bootstrap_metrics(y: np.ndarray, prob: np.ndarray, indices: List[np.ndarray],
                      keys: Sequence[str]) -> Dict[str, np.ndarray]:
    out = {k: np.empty(len(indices)) for k in keys}
    for b, idx in enumerate(indices):
        m = metric_panel(y[idx], prob[idx])
        for k in keys:
            out[k][b] = m[k]
    return out


def percentile_ci(samples: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if s.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2)))


def bootstrap_p(diff_samples: np.ndarray) -> float:
    d = diff_samples[np.isfinite(diff_samples)]
    if d.size == 0:
        return float("nan")
    lo = (np.sum(d <= 0) + 1) / (d.size + 1)
    hi = (np.sum(d >= 0) + 1) / (d.size + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def corrected_resampled_ttest(diffs: Sequence[float], n_train: float, n_test: float) -> Dict[str, float]:
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    denom = np.sqrt((1.0 / j + n_test / n_train) * var)
    t = mean / denom if denom > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return {"mean_diff": mean, "sd_diff": float(np.sqrt(var)), "t": float(t), "df": j - 1, "p": float(p),
            "n_folds": j, "ratio_test_train": n_test / n_train}
