import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment import ALL_FROM_SCRATCH, INPUTS, SEEDS, revised, sample_search_space
from models import DISPLAY_NAME

RUNS = ROOT / "results" / "runs"


def update_revised(**kw):
    path = ROOT / "configs" / "revised.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.update(kw)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def metrics(exp, model, inp, unit):
    p = RUNS / exp / model / inp / unit / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def select_imbalance():
    rev = revised()
    rows = []
    for variant in ("sampler", "weights", "both"):
        for model in ALL_FROM_SCRATCH:
            for s in SEEDS[:int(rev["ablation_seeds"])]:
                m = metrics(f"ablation_{variant}", model, "C_roicrop", f"seed{s}")
                if m is None:
                    raise SystemExit(f"ablation_{variant}/{model}/seed{s} missing")
                rows.append({"variant": variant, "model": model, "seed": s,
                             "val_auc_macro": m["val"]["auc_macro"], "val_f1_macro": m["val"]["f1_macro"],
                             "test_auc_macro": m["test"]["auc_macro"], "test_f1_macro": m["test"]["f1_macro"],
                             "test_sensitivity_complete": m["test"]["sensitivity_complete"],
                             "test_frac_pred_healthy": m["test"]["frac_pred_healthy"],
                             "train_loss_first": m["train_loss_first"], "train_loss_last": m["train_loss_last"]})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "imbalance_runs.csv", index=False)
    per_model = df.groupby(["model", "variant"]).agg(["mean", "std"]).drop(columns="seed")
    per_model.columns = ["_".join(c) for c in per_model.columns]
    per_model.reset_index().to_csv(out / "imbalance_per_model.csv", index=False)
    overall = df.groupby("variant")[["val_auc_macro", "test_auc_macro", "val_f1_macro", "test_f1_macro",
                                     "test_sensitivity_complete"]].mean()
    overall.to_csv(out / "imbalance_overall.csv")
    best = overall["val_auc_macro"].idxmax()
    update_revised(imbalance_final=str(best))
    print(overall.round(4).to_string())
    print(f"IMBALANCE_FINAL = {best}")


def select_tuning():
    rev = revised()
    trials = sample_search_space(rev["search_space"], int(rev["tuning_trials"]), int(rev["tuning_seed"]))
    out = ROOT / "results" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trials).to_csv(out / "search_configs.csv", index=False)
    (ROOT / "configs" / "tuned").mkdir(parents=True, exist_ok=True)
    summary = []
    for model in ALL_FROM_SCRATCH:
        rows = []
        for t in trials:
            m = metrics("tune", model, rev["tuning_input"], f"trial{t['trial']:02d}")
            if m is None:
                raise SystemExit(f"tune/{model}/trial{t['trial']:02d} missing")
            rows.append({**t, "val_auc_macro": m["val"]["auc_macro"], "val_f1_macro": m["val"]["f1_macro"],
                         "val_auc_macro_best_epoch": m["variants"]["best_val_auc_macro"]["val_score"],
                         "train_loss_first": m["train_loss_first"], "train_loss_last": m["train_loss_last"],
                         "final_train_acc": None})
            h = pd.read_csv(RUNS / "tune" / model / rev["tuning_input"] / f"trial{t['trial']:02d}" / "history.csv")
            rows[-1]["final_train_acc"] = float(h["train_acc"].iloc[-1])
            rows[-1]["final_train_nll"] = float(h["train_nll"].iloc[-1])
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{model}.csv", index=False)
        best = df.sort_values(["val_auc_macro", "trial"], ascending=[False, True]).iloc[0]
        hp = {k: (float(best[k]) if k in ("lr", "weight_decay", "label_smoothing", "erase_prob") else
                  int(best[k]) if k == "warmup_epochs" else str(best[k]))
              for k in ("lr", "weight_decay", "label_smoothing", "warmup_epochs", "erase_prob", "imbalance")}
        doc = {"model": model, "display_name": DISPLAY_NAME[model], "selected_trial": int(best["trial"]),
               "selection": "highest validation macro AUC of the final checkpoint "
                            f"({int(rev['epochs_final'])} epochs, input {rev['tuning_input']}, seed "
                            f"{int(rev['tuning_run_seed'])})",
               "val_auc_macro": float(best["val_auc_macro"]), "hyperparameters": hp}
        (ROOT / "configs" / "tuned" / f"{model}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False),
                                                                   encoding="utf-8")
        summary.append({"model": model, **hp, "trial": int(best["trial"]), "val_auc_macro": float(best["val_auc_macro"]),
                        "val_auc_macro_trial_median": float(df["val_auc_macro"].median()),
                        "val_auc_macro_trial_min": float(df["val_auc_macro"].min())})
    s = pd.DataFrame(summary)
    s.to_csv(out / "selected.csv", index=False)
    print(s.to_string(index=False))


def select_input():
    rows = []
    for inp in INPUTS:
        for model in ALL_FROM_SCRATCH:
            for s in SEEDS:
                m = metrics("tuned", model, inp, f"seed{s}")
                if m is None:
                    raise SystemExit(f"tuned/{model}/{inp}/seed{s} missing")
                rows.append({"input": inp, "model": model, "seed": s, "val_auc_macro": m["val"]["auc_macro"]})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tuning"
    agg = df.groupby("input")["val_auc_macro"].agg(["mean", "std", "count"])
    agg.to_csv(out / "best_input_selection.csv")
    best = agg["mean"].idxmax()
    update_revised(best_input=str(best))
    print(agg.round(4).to_string())
    print(f"BEST_INPUT = {best}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["imbalance", "tuning", "input"])
    args = ap.parse_args()
    {"imbalance": select_imbalance, "tuning": select_tuning, "input": select_input}[args.what]()


if __name__ == "__main__":
    main()
