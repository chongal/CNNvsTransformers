import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import binary_auc, metric_panel


def random_case(seed, n=150, ties=False, skew=(0.74, 0.2, 0.06)):
    rng = np.random.default_rng(seed)
    y = rng.choice(3, size=n, p=skew)
    for c in range(3):
        y[c] = c
    logits = rng.normal(size=(n, 3)) + 0.8 * np.eye(3)[y]
    if ties:
        logits = np.round(logits, 1)
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    if ties:
        p = np.round(p, 2)
        p = p / p.sum(axis=1, keepdims=True)
    return y, p


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("ties", [False, True])
def test_against_sklearn(seed, ties):
    y, p = random_case(seed, ties=ties)
    m = metric_panel(y, p)
    pred = p.argmax(1)
    assert m["auc_macro"] == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"), abs=1e-12)
    assert m["auc_weighted"] == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="weighted"), abs=1e-12)
    for c, name in enumerate(("healthy", "partial", "complete")):
        assert m[f"auc_{name}"] == pytest.approx(roc_auc_score(y == c, p[:, c]), abs=1e-12)
    assert m["f1_macro"] == pytest.approx(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0), abs=1e-12)
    assert m["f1_weighted"] == pytest.approx(f1_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0), abs=1e-12)
    assert m["precision_weighted"] == pytest.approx(precision_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0), abs=1e-12)
    assert m["recall_weighted"] == pytest.approx(recall_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0), abs=1e-12)
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred), abs=1e-12)
    assert m["qwk"] == pytest.approx(cohen_kappa_score(y, pred, weights="quadratic"), abs=1e-12)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    assert [[m[f"cm_{a}{b}"] for b in range(3)] for a in range(3)] == cm.tolist()
    for c, name in enumerate(("healthy", "partial", "complete")):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        assert m[f"sensitivity_{name}"] == pytest.approx(tp / (tp + fn), abs=1e-12)
        assert m[f"specificity_{name}"] == pytest.approx(tn / (tn + fp), abs=1e-12)
    assert m["auc_injured_vs_healthy"] == pytest.approx(roc_auc_score(y != 0, 1 - p[:, 0]), abs=1e-12)
    assert m["auc_complete_vs_rest"] == pytest.approx(roc_auc_score(y == 2, p[:, 2]), abs=1e-12)


def test_constant_predictor():
    y = np.array([0] * 110 + [1] * 29 + [2] * 9)
    p = np.tile([1.0, 0.0, 0.0], (len(y), 1))
    m = metric_panel(y, p)
    assert m["accuracy"] == pytest.approx(110 / 148)
    assert m["auc_macro"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(1 / 3)
    assert m["qwk"] == pytest.approx(0.0)
    assert m["f1_weighted"] == pytest.approx(f1_score(y, p.argmax(1), average="weighted", zero_division=0))


def test_binary_auc_degenerate():
    assert np.isnan(binary_auc(np.zeros(5), np.arange(5)))
