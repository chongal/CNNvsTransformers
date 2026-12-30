import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import DISPLAY_NAME, MAIN_MODELS
from statlib import bootstrap_metrics, group_bootstrap_indices, percentile_ci
from utils import metric_panel

SEEDS = range(1000, 1005)
PCOLS = ["p_healthy", "p_partial", "p_complete"]


def load_preds(exp, model, seed, variant):
    p = ROOT / "results" / "runs" / exp / model / "A_mid" / f"seed{seed}" / f"test_predictions_{variant}.csv"
    return pd.read_csv(p) if p.exists() else None


def entropy(prob):
    p = np.clip(prob, 1e-12, 1)
    return float((-(p * np.log(p)).sum(1) / np.log(3)).mean())


def main():
    out = ROOT / "results" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    part = pd.read_csv(ROOT / "results" / "partition_fixed.csv")
    test_part = part[part["split"] == "test"].set_index("volumeFilename")
    rows = []
    perm_rows = []
    for model in MAIN_MODELS:
        for seed in SEEDS:
            leg = json.loads((ROOT / "results" / "runs" / f"{model}_seed{seed}.json").read_text(encoding="utf-8"))
            hist = pd.DataFrame(leg["history"])
            sel = leg["best_epoch"]
            row = {"model": model, "seed": seed, "epochs_run": leg["epochs_run"], "selected_epoch": sel + 1,
                   "val_f1_weighted_selected": hist.loc[sel, "val_f1_weighted"],
                   "val_auc_macro_selected": hist.loc[sel, "val_auc_macro"],
                   "test_auc_macro_submission": leg["test_metrics"]["auc_macro"]}
            for name in ("healthy", "partial", "complete"):
                row[f"test_auc_{name}_submission"] = leg["test_metrics"][f"auc_{name}"]
            for variant, tag in (("best_val_f1_weighted", "sel"), ("final", "last")):
                d = load_preds("orig", model, seed, variant)
                if d is None:
                    continue
                assert (test_part.loc[d["volume"], "label"].to_numpy() == d["y_true"].to_numpy()).all()
                prob = d[PCOLS].to_numpy()
                m = metric_panel(d["y_true"].to_numpy(), prob)
                row[f"{tag}_auc_macro"] = m["auc_macro"]
                row[f"{tag}_frac_pred_healthy"] = m["frac_pred_healthy"]
                row[f"{tag}_entropy"] = entropy(prob)
                row[f"{tag}_p_std"] = float(prob.std(axis=0).mean())
                if tag == "sel":
                    y = d["y_true"].to_numpy()
                    for perm in itertools.permutations(range(3)):
                        perm_rows.append({"model": model, "seed": seed, "perm": "".join(map(str, perm)),
                                          "auc_macro": metric_panel(y, prob[:, perm])["auc_macro"]})
            nab = load_preds("orig_noabort", model, seed, "final")
            if nab is not None:
                row["noabort100_final_auc_macro"] = metric_panel(nab["y_true"].to_numpy(),
                                                                 nab[PCOLS].to_numpy())["auc_macro"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "pvt_and_all_models_per_seed.csv", index=False)
    perms = pd.DataFrame(perm_rows)
    if len(perms):
        perms.to_csv(out / "column_permutations.csv", index=False)

    ens = {}
    for model in MAIN_MODELS:
        ds = [load_preds("orig", model, s, "best_val_f1_weighted") for s in SEEDS]
        if any(d is None for d in ds):
            continue
        prob = np.mean([d[PCOLS].to_numpy() for d in ds], axis=0)
        y = ds[0]["y_true"].to_numpy()
        idx = group_bootstrap_indices(ds[0]["examId"].to_numpy(), 2000, 0)
        bs = bootstrap_metrics(y, prob, idx, ["auc_macro", "auc_healthy", "auc_partial", "auc_complete"])
        ens[model] = {"auc_macro": metric_panel(y, prob)["auc_macro"],
                      "ci": percentile_ci(bs["auc_macro"]),
                      "p_auc_macro_below_0.5": float(np.mean(bs["auc_macro"] < 0.5)),
                      "seed_corr_partial": float(np.corrcoef([d["p_partial"] for d in ds]).mean())}

    swap = []
    for model in MAIN_MODELS:
        ds = [load_preds("orig", model, s, "best_val_f1_weighted") for s in SEEDS]
        if any(d is None for d in ds):
            continue
        y = ds[0]["y_true"].to_numpy()
        prob = np.mean([d[PCOLS].to_numpy() for d in ds], axis=0)
        acc = []
        for s in SEEDS:
            h = ROOT / "results" / "runs" / "orig" / model / "A_mid" / f"seed{s}" / "history.csv"
            acc.append(float(pd.read_csv(h)["train_acc"].iloc[-1]))
        swap.append({"model": DISPLAY_NAME[model], "final_train_acc_mean": np.mean(acc),
                     "complete: mean p_partial": prob[y == 2, 1].mean(), "complete: mean p_complete": prob[y == 2, 2].mean(),
                     "partial: mean p_healthy": prob[y == 1, 0].mean(),
                     "AUC complete-vs-rest from p_complete": metric_panel(y, prob)["auc_complete"],
                     "AUC complete-vs-rest from p_partial": metric_panel(y, prob[:, [0, 2, 1]])["auc_complete"]})
    swap = pd.DataFrame(swap)
    swap.to_csv(out / "partial_complete_columns.csv", index=False)
    p = df[df["model"] == "pvt_v2_b0"]
    lines = ["# Why is PVTv2-B0's mean AUC below 0.5? (original protocol, input A)", ""]
    lines += ["## Class-index and probability-column alignment", "",
              "- Labels: `aclDiagnosis` 0/1/2 is used unchanged as the class index (healthy/partial/complete); the "
              "original metadata gives 690/172/55 for 0/1/2, which matches the published class sizes.",
              "- Every model ends in a 3-way linear head whose logit c is trained against target index c by "
              "`CrossEntropyLoss`; softmax column c is scored against `y_true == c` in `utils.metric_panel` "
              "(unit-tested against scikit-learn, `tests/test_metrics.py`).",
              "- The test loader is not shuffled, and every saved prediction row is checked against the label of "
              "the same volume in `results/partition_fixed.csv` (assertion in `experiment.save_predictions` and "
              "here): no mismatch for any model or seed.",
              "- The same evaluation path drives the overfit check (Section 3.1), where models reach training "
              "accuracies near 1.0; a column permutation would make that impossible.",
              ""]
    if len(perms):
        piv = perms.pivot_table(index="model", columns="perm", values="auc_macro", aggfunc="mean")
        lines += ["Mean test macro AUC of the selected checkpoint under each permutation of the probability "
                  "columns (identity = 012). For a model at chance the permutations scatter around 0.5; no "
                  "permutation lifts PVTv2-B0 clearly above chance:", "", piv.round(3).to_markdown(), ""]
    if len(swap):
        lines += ["Swapping the partial and complete columns raises macro AUC for the CNNs. This is learned "
                  "behaviour, not a column error: training accuracy under the identity mapping is close to 1.0 at "
                  "the last epoch, and on the test set completely ruptured knees receive a higher partial than "
                  "complete probability, while partially injured knees are mostly called healthy. The models "
                  "detect gross abnormality on this slice and assign it to the larger injured class; they do "
                  "not grade it (seed-averaged probabilities, selected checkpoint):", "",
                  swap.round(3).to_markdown(index=False), ""]
    lines += ["## PVTv2-B0 per seed", "",
              p.drop(columns=["model"]).round(3).to_markdown(index=False), ""]
    if ens:
        lines += ["## Seed-averaged probabilities, grouped bootstrap over examinations (2000 resamples)", ""]
        for m, e in ens.items():
            lines.append(f"- {DISPLAY_NAME[m]}: macro AUC {e['auc_macro']:.3f} [95% CI {e['ci'][0]:.3f}, "
                         f"{e['ci'][1]:.3f}], bootstrap P(macro AUC < 0.5) = {e['p_auc_macro_below_0.5']:.3f}, "
                         f"mean between-seed correlation of p_partial {e['seed_corr_partial']:.2f}")
        lines.append("")
    (out / "pvt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "pvt_summary.json").write_text(json.dumps(ens, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
