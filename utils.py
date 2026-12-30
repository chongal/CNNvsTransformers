"""Utilities: reproducibility, metrics (Section 2.7), aggregation, I/O.

The metric set here mirrors Section 2.7 of the manuscript exactly:

    equations (1)-(3)  per-class precision, recall, F1        -> Table 4
    equations (4)-(6)  support-weighted precision, recall, F1 -> Table 3
    equation  (7)      per-class one-vs-rest AUC
    equation  (8)      support-weighted AUC                   -> Table 3

Balanced accuracy (the unweighted mean of per-class recall) is reported
alongside, because the healthy class dominates the weighted figures and a
model that fails entirely on ruptured knees can still post a respectable
weighted F1.

Macro averages are also computed: macro F1 is the checkpoint-selection
criterion of Table 2, and the macro figures fill the supplementary table.
They are not the headline numbers.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

CLASS_NAMES = ("healthy", "partial", "complete")
N_CLASSES = len(CLASS_NAMES)

# The metrics that make up Table 3, in the column order used there.
TABLE3_METRICS = (
    ("precision_weighted", "Precision"),
    ("recall_weighted", "Recall"),
    ("f1_weighted", "F1-score"),
    ("auc_weighted", "AUC"),
)

# Supplementary table: the class-blind summaries of Section 2.7.
SUPPLEMENTARY_METRICS = (
    ("balanced_accuracy", "Balanced accuracy"),
    ("accuracy", "Accuracy"),
    ("f1_macro", "Macro F1"),
    ("auc_macro", "Macro AUC"),
)


# --------------------------------------------------------------------------- #
# reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG that can affect a run (Section 2.9)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own reproducible seed.

    Only relevant when num_workers > 0. The default configuration holds every
    preprocessed slice in memory (see data.SliceStore) and therefore uses
    num_workers = 0, which is both faster and strictly reproducible here.
    """
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Every metric reported in the paper, from labels and probabilities.

    y_true : (N,)   integer class indices in {0, 1, 2}
    y_prob : (N, C) softmax probabilities

    Note on equation (5): the support-weighted recall of a multi-class problem
    is algebraically identical to overall accuracy. Both are reported because
    the manuscript names them separately; they will always agree, and that is
    a property of the definition rather than a defect in the code.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_classes = y_prob.shape[1]
    labels = list(range(n_classes))
    y_pred = y_prob.argmax(axis=1)

    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # unweighted mean of per-class recall; treats the three classes equally
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }

    scorers = (("precision", precision_score),
               ("recall", recall_score),
               ("f1", f1_score))

    # equations (4)-(6): support-weighted averages -> the headline figures
    for name, fn in scorers:
        out[name + "_weighted"] = float(
            fn(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        )
        out[name + "_macro"] = float(
            fn(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        )

    # equations (1)-(3): per class, unweighted -> Table 4
    for name, fn in scorers:
        per_class = fn(y_true, y_pred, labels=labels, average=None, zero_division=0)
        for cls, value in zip(CLASS_NAMES, per_class):
            out[name + "_" + cls] = float(value)

    # equation (7): one-vs-rest AUC per class, computed explicitly so that the
    # weighted combination of equation (8) is visibly the sum it claims to be
    support = np.bincount(y_true, minlength=n_classes).astype(float)
    per_class_auc = np.full(n_classes, np.nan)
    for i in range(n_classes):
        positive = y_true == i
        # AUC needs at least one positive and one negative case for the class
        if positive.any() and (~positive).any():
            per_class_auc[i] = roc_auc_score(positive.astype(int), y_prob[:, i])
    for cls, value in zip(CLASS_NAMES, per_class_auc):
        out["auc_" + cls] = float(value)

    # equation (8): support-weighted AUC. Undefined, and reported as such, if
    # any class is missing from the partition -- never imputed.
    if np.isfinite(per_class_auc).all() and support.sum() > 0:
        weights = support / support.sum()
        out["auc_weighted"] = float(np.dot(weights, per_class_auc))
        out["auc_macro"] = float(per_class_auc.mean())
    else:
        out["auc_weighted"] = float("nan")
        out["auc_macro"] = float("nan")

    return out


def confusion(y_true: np.ndarray, y_prob: np.ndarray,
              n_classes: int = N_CLASSES) -> np.ndarray:
    """Rows are reference labels, columns are predictions (Table 5)."""
    return confusion_matrix(
        np.asarray(y_true).astype(int),
        np.asarray(y_prob).argmax(axis=1),
        labels=list(range(n_classes)),
    )


# --------------------------------------------------------------------------- #
# aggregation across the five runs
# --------------------------------------------------------------------------- #
def aggregate(runs: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """mean / SD / min / max per metric across runs, ignoring NaNs.

    SD is the sample standard deviation (ddof = 1), which is what
    "mean +/- SD across five runs" means in Tables 3 and 4.
    """
    keys = sorted({k for r in runs for k in r})
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        values = np.array([r.get(k, np.nan) for r in runs], dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            summary[k] = {"mean": float("nan"), "std": float("nan"),
                          "min": float("nan"), "max": float("nan"), "n": 0}
            continue
        summary[k] = {
            "mean": float(finite.mean()),
            "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
            "min": float(finite.min()),
            "max": float(finite.max()),
            "n": int(finite.size),
        }
    return summary


def fmt_mean_std(summary: Dict[str, Dict[str, float]], key: str,
                 digits: int = 3) -> str:
    """Format as mean +/- SD, ready to paste into a manuscript table."""
    if key not in summary or not np.isfinite(summary[key]["mean"]):
        return "n/a"
    m, s = summary[key]["mean"], summary[key]["std"]
    return f"{m:.{digits}f} ± {s:.{digits}f}"


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class AverageMeter:
    """Running mean of a scalar."""

    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def binary_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0 or not np.isfinite(score).all():
        return float("nan")
    r = midrank(score)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int = N_CLASSES) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)), 1)
    return cm


def quadratic_weighted_kappa(cm: np.ndarray) -> float:
    cm = np.asarray(cm, dtype=float)
    k = cm.shape[0]
    n = cm.sum()
    if n == 0:
        return float("nan")
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / float((k - 1) ** 2)
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    denom = (w * expected).sum()
    if denom == 0:
        return float("nan")
    return float(1.0 - (w * cm).sum() / denom)


def metric_panel(y_true: Sequence[int], y_prob: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    k = y_prob.shape[1]
    y_pred = y_prob.argmax(axis=1)
    cm = confusion_counts(y_true, y_pred, k)
    n = cm.sum()
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    tp = np.diag(cm).astype(float)
    fn = support - tp
    fp = predicted - tp
    tn = n - tp - fn - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / np.maximum(predicted, 1), 0.0)
        recall = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
        f1 = np.where(precision + recall > 0,
                      2 * precision * recall / np.where(precision + recall > 0, precision + recall, 1), 0.0)
        specificity = np.where(tn + fp > 0, tn / np.maximum(tn + fp, 1), np.nan)
    weights = support / support.sum()
    auc = np.array([binary_auc(y_true == c, y_prob[:, c]) for c in range(k)])
    out: Dict[str, float] = {
        "accuracy": float(tp.sum() / n),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "precision_weighted": float((weights * precision).sum()),
        "recall_weighted": float((weights * recall).sum()),
        "f1_weighted": float((weights * f1).sum()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "auc_macro": float(auc.mean()) if np.isfinite(auc).all() else float("nan"),
        "auc_weighted": float((weights * auc).sum()) if np.isfinite(auc).all() else float("nan"),
        "qwk": quadratic_weighted_kappa(cm),
        "auc_injured_vs_healthy": binary_auc(y_true != 0, 1.0 - y_prob[:, 0]),
        "auc_complete_vs_rest": binary_auc(y_true == k - 1, y_prob[:, k - 1]),
        "frac_pred_healthy": float((y_pred == 0).mean()),
    }
    for c, name in enumerate(CLASS_NAMES[:k]):
        out[f"auc_{name}"] = float(auc[c])
        out[f"sensitivity_{name}"] = float(recall[c])
        out[f"specificity_{name}"] = float(specificity[c])
        out[f"precision_{name}"] = float(precision[c])
        out[f"f1_{name}"] = float(f1[c])
    for a in range(k):
        for b in range(k):
            out[f"cm_{a}{b}"] = int(cm[a, b])
    return out
