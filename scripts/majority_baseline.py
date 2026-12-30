import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import metric_panel


def main():
    part = pd.read_csv(ROOT / "results" / "partition_fixed.csv")
    test = part[part["split"] == "test"]
    train = part[part["split"] == "train"]
    y = test["label"].to_numpy()
    n = len(y)
    pred = np.zeros(n, dtype=int)
    maj = {
        "n_test": int(n),
        "test_counts": np.bincount(y, minlength=3).tolist(),
        "accuracy": float((pred == y).mean()),
        "precision_weighted": float(precision_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0)),
        "recall_weighted": float(recall_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", labels=[0, 1, 2], zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auc_macro": 0.5,
        "auc_weighted": 0.5,
        "qwk": 0.0,
    }
    prior = np.bincount(train["label"], minlength=3) / len(train)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(1000):
        p = rng.choice(3, size=n, p=prior)
        probs = np.eye(3)[p] * 0.999 + 0.001 / 3
        m = metric_panel(y, probs + rng.uniform(0, 1e-9, size=probs.shape))
        draws.append({k: m[k] for k in ("accuracy", "precision_weighted", "f1_weighted", "f1_macro",
                                        "balanced_accuracy", "qwk", "auc_macro")})
    d = pd.DataFrame(draws)
    rand = {k: {"mean": float(d[k].mean()), "sd": float(d[k].std(ddof=1))} for k in d.columns}
    out = {"majority": maj, "prior_matched_random": {"prior_train": prior.tolist(), "draws": 1000, **rand}}
    (ROOT / "results" / "baselines").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "baselines" / "majority_fixed_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
