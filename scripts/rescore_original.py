import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import DISPLAY_NAME, MAIN_MODELS
from utils import quadratic_weighted_kappa

SEEDS = range(1000, 1005)
CLS = ("healthy", "partial", "complete")
PARAMS = {"densenet121": 6.951, "vit_tiny_p8": 5.401, "regnety_004": 3.904, "pvt_v2_b0": 3.407,
          "mobilevit_xs": 1.934, "convmixer_256_8": 0.708}


def legacy_row(model, seed):
    d = json.loads((ROOT / "results" / "runs" / f"{model}_seed{seed}.json").read_text(encoding="utf-8"))
    tm = d["test_metrics"]
    cm = np.array(d["confusion"])
    n = cm.sum()
    row = {"model": model, "seed": seed, "source": "submission", "epochs_run": d["epochs_run"],
           "best_epoch_1based": d["best_epoch"] + 1, "train_loss_first": d["train_loss_first"],
           "train_loss_last": d["train_loss_final"]}
    for k in ("accuracy", "balanced_accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
              "f1_macro", "auc_weighted", "auc_macro"):
        row[k] = tm[k]
    for c, name in enumerate(CLS):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = n - tp - fn - fp
        row[f"auc_{name}"] = tm[f"auc_{name}"]
        row[f"sensitivity_{name}"] = tp / (tp + fn)
        row[f"specificity_{name}"] = tn / (tn + fp)
    row["qwk"] = quadratic_weighted_kappa(cm)
    row["frac_pred_healthy"] = cm[:, 0].sum() / n
    return row, d


def rerun_row(model, seed):
    p = ROOT / "results" / "runs" / "orig" / model / "A_mid" / f"seed{seed}" / "metrics.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    row = {"model": model, "seed": seed, "source": "rerun", "epochs_run": m["epochs_run"],
           "best_epoch_1based": m["epoch_used"], "train_loss_first": m["train_loss_first"],
           "train_loss_last": m["train_loss_last"]}
    row.update({k: v for k, v in m["test"].items() if not k.startswith("cm_")})
    return row


def fmt(s, d=3):
    return f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}"


def main():
    out = ROOT / "results" / "rescore"
    tables = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    rows, hist = [], []
    for m in MAIN_MODELS:
        for s in SEEDS:
            r, d = legacy_row(m, s)
            rows.append(r)
            for h in d["history"]:
                hist.append({"model": m, "seed": s, "epoch": h["epoch"] + 1, "train_loss": h["train_loss"],
                             "val_loss": h["val_loss"]})
            rr = rerun_row(m, s)
            if rr:
                rows.append(rr)
    df = pd.DataFrame(rows)
    df.to_csv(out / "original_runs_all_metrics.csv", index=False)
    pd.DataFrame(hist).to_csv(out / "original_submission_histories.csv", index=False)

    sub = df[df["source"] == "submission"]
    order = sorted(MAIN_MODELS, key=lambda m: -PARAMS[m])
    maj = json.loads((ROOT / "results" / "baselines" / "majority_fixed_test.json").read_text())["majority"]
    t3 = []
    for m in order:
        g = sub[sub["model"] == m]
        t3.append([DISPLAY_NAME[m], f"{PARAMS[m]:.3f}M", fmt(g["precision_weighted"]), fmt(g["recall_weighted"]),
                   fmt(g["f1_weighted"]), fmt(g["auc_weighted"])])
    t3.append(["Majority class", "–", f"{maj['precision_weighted']:.3f}", f"{maj['accuracy']:.3f}",
               f"{maj['f1_weighted']:.3f}", "0.500"])
    pd.DataFrame(t3, columns=["Model", "Parameters", "Precision", "Recall", "F1-score", "AUC"]).to_csv(
        tables / "table3_original_with_majority.csv", index=False, encoding="utf-8-sig")

    keys = ["auc_macro", "auc_healthy", "auc_partial", "auc_complete", "f1_macro", "balanced_accuracy", "qwk",
            "sensitivity_healthy", "sensitivity_partial", "sensitivity_complete", "specificity_complete",
            "accuracy", "frac_pred_healthy"]
    ts = []
    for m in order:
        g = sub[sub["model"] == m]
        ts.append([DISPLAY_NAME[m]] + [fmt(g[k]) for k in keys])
    ts.append(["Majority class", "0.500", "0.500", "0.500", "0.500", f"{maj['f1_macro']:.3f}", "0.333", "0.000",
               "1.000", "0.000", "0.000", "1.000", f"{maj['accuracy']:.3f}", "1.000"])
    pd.DataFrame(ts, columns=["Model"] + keys).to_csv(tables / "tableS_original_rescored.csv", index=False,
                                                       encoding="utf-8-sig")

    cmp = []
    rer = df[df["source"] == "rerun"]
    for m in MAIN_MODELS:
        for s in SEEDS:
            a = sub[(sub["model"] == m) & (sub["seed"] == s)]
            b = rer[(rer["model"] == m) & (rer["seed"] == s)]
            if b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            cmp.append({"model": m, "seed": s, "epochs_submission": a["epochs_run"], "epochs_rerun": b["epochs_run"],
                        "best_epoch_submission": a["best_epoch_1based"], "best_epoch_rerun": b["best_epoch_1based"],
                        **{f"{k}_submission": a[k] for k in ("auc_weighted", "f1_weighted", "auc_macro")},
                        **{f"{k}_rerun": b[k] for k in ("auc_weighted", "f1_weighted", "auc_macro")},
                        "abs_diff_auc_weighted": abs(a["auc_weighted"] - b["auc_weighted"]),
                        "abs_diff_train_loss_last": abs(a["train_loss_last"] - b["train_loss_last"])})
    cmp = pd.DataFrame(cmp)
    cmp.to_csv(out / "rerun_vs_submission.csv", index=False)

    lines = ["# Original protocol: re-scoring and re-run", ""]
    lines.append("Submission runs (from `results/runs/<model>_seed<s>.json`), all metrics, mean ± SD over 5 seeds:")
    lines.append("")
    lines.append(pd.DataFrame(ts, columns=["Model"] + keys).to_markdown(index=False))
    if len(cmp):
        lines += ["", f"Re-runs completed: {len(cmp)}/30. Per-run agreement with the submission:", "",
                  cmp.to_markdown(index=False), ""]
        exact = (cmp["abs_diff_auc_weighted"] < 1e-9) & (cmp["abs_diff_train_loss_last"] < 1e-6)
        lines.append(f"Bit-identical (weighted AUC and last train loss): {int(exact.sum())}/{len(cmp)}.")
        ms = []
        for m in MAIN_MODELS:
            g = rer[rer["model"] == m]
            if len(g) == 5:
                ms.append(f"{DISPLAY_NAME[m]}: re-run weighted AUC {fmt(g['auc_weighted'])}, paper "
                          f"{fmt(sub[sub['model'] == m]['auc_weighted'])}")
        lines += [""] + ms
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
