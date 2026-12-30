import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from statlib import corrected_resampled_ttest, delong_test, fast_delong, holm


def slow_delong(scores, y):
    y = y.astype(bool)
    k = scores.shape[0]
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]

    def psi(a, b):
        return (a > b) + 0.5 * (a == b)

    v10 = np.array([[psi(pos[r, i], neg[r]).mean() for i in range(m)] for r in range(k)])
    v01 = np.array([[psi(pos[r], neg[r, j]).mean() for j in range(n)] for r in range(k)])
    auc = v10.mean(axis=1)
    s10 = np.atleast_2d(np.cov(v10))
    s01 = np.atleast_2d(np.cov(v01))
    return auc, s10 / m + s01 / n


@pytest.mark.parametrize("seed", range(10))
def test_fast_matches_slow(seed):
    rng = np.random.default_rng(seed)
    y = rng.random(80) < 0.3
    y[:2] = [True, False]
    a = rng.normal(size=80) + y
    b = np.round(a + rng.normal(scale=0.7, size=80), 1)
    s = np.vstack([a, b])
    auc_f, cov_f = fast_delong(s, y)
    auc_s, cov_s = slow_delong(s, y)
    assert np.allclose(auc_f, auc_s)
    assert np.allclose(auc_f, [roc_auc_score(y, a), roc_auc_score(y, b)])
    assert np.allclose(cov_f, cov_s)


def test_identical_scores_p_one():
    rng = np.random.default_rng(1)
    y = rng.random(50) < 0.4
    a = rng.normal(size=50)
    assert delong_test(a, a, y)["p"] == pytest.approx(1.0)


def test_holm_known_example():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])


def test_corrected_ttest_wider_than_naive():
    rng = np.random.default_rng(0)
    d = rng.normal(0.02, 0.03, size=15)
    corr = corrected_resampled_ttest(d, n_train=515, n_test=147)
    naive_t = d.mean() / (d.std(ddof=1) / np.sqrt(15))
    assert abs(corr["t"]) < abs(naive_t)
