import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment import revised
from models import DISPLAY_NAME, FAMILY

STATS = ROOT / "results" / "stats"
TAB = ROOT / "results" / "tables"
SCRATCH = ["densenet121", "regnety_004", "convmixer_256_8", "vit_tiny_p8", "pvt_v2_b0", "mobilevit_xs", "cct_7_3x2"]
REFS = ["densenet121_radimagenet", "vit_tiny_in1k"]
LARGER = ["densenet201", "vit_small_p8"]
INPUTS = ["A_mid", "B_roimid", "C_roicrop"]
INPUT_LABEL = {"A_mid": "A", "B_roimid": "B", "C_roicrop": "C"}
FAM = {"densenet121": "CNN", "regnety_004": "CNN", "convmixer_256_8": "CNN", "vit_tiny_p8": "Attention",
       "pvt_v2_b0": "Attention", "mobilevit_xs": "Attention (hybrid)", "cct_7_3x2": "Attention (reference)",
       "densenet121_radimagenet": "CNN", "vit_tiny_in1k": "Attention", "densenet201": "CNN",
       "vit_small_p8": "Attention"}


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def ci(e, k="auc_macro"):
    lo, hi = e["ci"][k]
    return f"{e['point'][k]:.3f} [{lo:.3f}, {hi:.3f}]"


def msd(e, k):
    return f"{e['seed_mean'][k]:.3f} ± {e['seed_sd'][k]:.3f}"


def write(df, name):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / name, index=False, encoding="utf-8-sig")


def load_fixed():
    d = json.loads((STATS / "fixed_test.json").read_text(encoding="utf-8"))
    return {(e["exp"], e["model"], e["input"]): e for e in d}


def majority():
    return json.loads((ROOT / "results" / "baselines" / "majority_fixed_test.json").read_text())["majority"]


def table4(fx, exp="tuned", name="table4_inputs.csv"):
    rows = []
    for m in SCRATCH:
        row = {"Model": DISPLAY_NAME[m], "Family": FAM[m]}
        for inp in INPUTS:
            e = fx.get((exp, m, inp))
            row[f"Macro AUC [95% CI] ({INPUT_LABEL[inp]})"] = ci(e) if e else "–"
            row[f"Macro F1 ({INPUT_LABEL[inp]})"] = f3(e["point"]["f1_macro"]) if e else "–"
        rows.append(row)
    mj = majority()
    row = {"Model": "Majority class", "Family": "–"}
    for inp in INPUTS:
        row[f"Macro AUC [95% CI] ({INPUT_LABEL[inp]})"] = "0.500"
        row[f"Macro F1 ({INPUT_LABEL[inp]})"] = f3(mj["f1_macro"])
    rows.append(row)
    write(pd.DataFrame(rows), name)


def table5(fx, best):
    metrics = [("AUC healthy", "auc_healthy"), ("AUC partial", "auc_partial"), ("AUC complete", "auc_complete"),
               ("Sensitivity healthy", "sensitivity_healthy"), ("Sensitivity partial", "sensitivity_partial"),
               ("Sensitivity complete", "sensitivity_complete"), ("Specificity healthy", "specificity_healthy"),
               ("Specificity partial", "specificity_partial"), ("Specificity complete", "specificity_complete"),
               ("Macro F1", "f1_macro"), ("Balanced accuracy", "balanced_accuracy"), ("QWK", "qwk")]
    rows = []
    for m in SCRATCH:
        e = fx.get(("tuned", m, best))
        if not e:
            continue
        row = {"Model": DISPLAY_NAME[m]}
        for label, k in metrics:
            row[label] = msd(e, k)
        row["Macro AUC (mean ± SD)"] = msd(e, "auc_macro")
        row["Macro AUC, seed-averaged [95% CI]"] = ci(e)
        rows.append(row)
    df = pd.DataFrame(rows)
    write(df, "table5_per_class_long.csv")
    t = df.set_index("Model").T.reset_index().rename(columns={"index": "Metric"})
    write(t, "table5_per_class.csv")


def table6():
    p = STATS / "cv_per_model.csv"
    if not p.exists():
        return
    pm = pd.read_csv(p)
    fam = pd.read_csv(STATS / "cv_family_contrast.csv")
    rows = []
    for _, r in pm.iterrows():
        rows.append({"Model": DISPLAY_NAME[r["model"]], "Family": FAM[r["model"]],
                     "Macro AUC": f"{r['auc_macro_mean']:.3f} ± {r['auc_macro_sd']:.3f}",
                     "AUC injured vs healthy": f"{r['auc_injured_vs_healthy_mean']:.3f} ± {r['auc_injured_vs_healthy_sd']:.3f}",
                     "AUC complete vs rest": f"{r['auc_complete_vs_rest_mean']:.3f} ± {r['auc_complete_vs_rest_sd']:.3f}",
                     "Macro F1": f"{r['f1_macro_mean']:.3f} ± {r['f1_macro_sd']:.3f}"})
    if len(fam):
        f = fam.set_index("metric")
        row = {"Model": "CNN − attention (mean difference)", "Family": "–"}
        prow = {"Model": "p (corrected resampled t-test, Holm)", "Family": "–"}
        for col, k in (("Macro AUC", "auc_macro"), ("AUC injured vs healthy", "auc_injured_vs_healthy"),
                       ("AUC complete vs rest", "auc_complete_vs_rest")):
            row[col] = f"{f.loc[k, 'mean_diff']:+.3f}"
            prow[col] = f"{f.loc[k, 'p_holm']:.3f}"
        row["Macro F1"] = "–"
        prow["Macro F1"] = "–"
        rows += [row, prow]
    write(pd.DataFrame(rows), "table6_cv.csv")


def table7(fx, best):
    rows = []
    for exp, models, init in (("tuned", SCRATCH, "Random (from scratch, tuned)"),
                              ("pretrained", REFS, None)):
        for m in models:
            e = fx.get((exp, m, best))
            if not e:
                continue
            rows.append({"Model": DISPLAY_NAME[m],
                         "Initialisation": init or ("RadImageNet" if "radimagenet" in m else "ImageNet-21k → 1k"),
                         "Macro AUC [95% CI]": ci(e), "Macro F1": f3(e["point"]["f1_macro"]),
                         "Sensitivity, complete rupture": f3(e["point"]["sensitivity_complete"]),
                         "Sensitivity, complete (mean ± SD over seeds)": msd(e, "sensitivity_complete")})
    write(pd.DataFrame(rows), "table7_references.csv")
    rows = []
    for m in LARGER:
        e = fx.get(("larger", m, best))
        if e:
            rows.append({"Model": DISPLAY_NAME[m], "Macro AUC [95% CI]": ci(e), "Macro F1": f3(e["point"]["f1_macro"]),
                         "Sensitivity, complete rupture": f3(e["point"]["sensitivity_complete"])})
    if rows:
        write(pd.DataFrame(rows), "tableS_larger_models.csv")


def supplements(fx, best):
    write_orig_vs_tuned(fx)
    p = ROOT / "results" / "ablation" / "imbalance_per_model.csv"
    if p.exists():
        d = pd.read_csv(p)
        rows = []
        for m in SCRATCH:
            row = {"Model": DISPLAY_NAME[m]}
            for v in ("sampler", "weights", "both"):
                r = d[(d["model"] == m) & (d["variant"] == v)]
                if len(r):
                    r = r.iloc[0]
                    row[f"Val macro AUC ({v})"] = f"{r['val_auc_macro_mean']:.3f} ± {r['val_auc_macro_std']:.3f}"
                    row[f"Test macro AUC ({v})"] = f"{r['test_auc_macro_mean']:.3f} ± {r['test_auc_macro_std']:.3f}"
            rows.append(row)
        ov = pd.read_csv(ROOT / "results" / "ablation" / "imbalance_overall.csv").set_index("variant")
        row = {"Model": "Mean over models"}
        for v in ("sampler", "weights", "both"):
            row[f"Val macro AUC ({v})"] = f"{ov.loc[v, 'val_auc_macro']:.3f}"
            row[f"Test macro AUC ({v})"] = f"{ov.loc[v, 'test_auc_macro']:.3f}"
        rows.append(row)
        write(pd.DataFrame(rows), "tableS_imbalance_ablation.csv")
    p = STATS / "checkpoint_rule_comparison.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d[d["exp"].isin(["tuned", "orig_noabort", "ablation_both", "ablation_sampler", "ablation_weights", "cv"])]
        rows = []
        for _, r in d.iterrows():
            rows.append({"Protocol": r["exp"], "Input": INPUT_LABEL.get(r["input"], r["input"]),
                         "Model": DISPLAY_NAME.get(r["model"], r["model"]), "Runs": int(r["n"]),
                         "Test macro AUC, final checkpoint": f"{r['final_test_auc_macro']:.3f} ± {r['final_test_auc_macro_sd']:.3f}",
                         "Test macro AUC, best val macro AUC": f"{r['bestvalauc_test_auc_macro']:.3f} ± {r['bestvalauc_test_auc_macro_sd']:.3f}",
                         "Selected epoch (min–max)": f"{int(r['bestvalauc_epoch_min'])}–{int(r['bestvalauc_epoch_max'])}",
                         "Test macro F1, final": f"{r['final_test_f1_macro']:.3f}",
                         "Test macro F1, best val AUC": f"{r['bestvalauc_test_f1_macro']:.3f}"})
        write(pd.DataFrame(rows), "tableS_checkpoint_rule.csv")
    rows = []
    for m in SCRATCH:
        p = ROOT / "configs" / "tuned" / f"{m}.yaml"
        if p.exists():
            c = yaml.safe_load(p.read_text(encoding="utf-8"))
            h = c["hyperparameters"]
            rows.append({"Model": DISPLAY_NAME[m], "Trial": c["selected_trial"], "Learning rate": f"{h['lr']:.2e}",
                         "Weight decay": h["weight_decay"], "Label smoothing": h["label_smoothing"],
                         "Warmup (epochs)": h["warmup_epochs"], "Random erasing p": h["erase_prob"],
                         "Imbalance": h["imbalance"], "Val macro AUC": f"{c['val_auc_macro']:.3f}"})
    if rows:
        rows.append({"Model": "Original shared protocol", "Trial": "–", "Learning rate": "3.00e-04", "Weight decay": 0.05,
                     "Label smoothing": 0.05, "Warmup (epochs)": 10, "Random erasing p": 0.25,
                     "Imbalance": "weights (as run)", "Val macro AUC": "–"})
        write(pd.DataFrame(rows), "tableS_tuned_configs.csv")
    p = ROOT / "results" / "overfit" / "summary.csv"
    if p.exists():
        d = pd.read_csv(p)
        rows = []
        for m in SCRATCH:
            g = d[d["model"] == m]
            if g.empty:
                continue
            s = g[g["selected_lr"]].iloc[0]
            rows.append({"Model": DISPLAY_NAME[m], "Selected lr": f"{s['lr']:g}", "Passed (acc ≥ 0.99)": "yes" if s["passed"] else "no",
                         "First step with acc ≥ 0.99": "–" if pd.isna(s["first_step_acc_0.99"]) else int(s["first_step_acc_0.99"]),
                         "Final loss": f"{s['final_eval_loss']:.4f}", "Final accuracy": f"{s['final_eval_acc']:.3f}",
                         "Passed at lr 1e-3 / 3e-4 / 1e-4": " / ".join(
                             "yes" if bool(g[g['lr'] == lr]['passed'].iloc[0]) else "no"
                             for lr in (1e-3, 3e-4, 1e-4) if (g['lr'] == lr).any())})
        write(pd.DataFrame(rows), "tableS_overfit.csv")
    cx = pd.read_csv(ROOT / "results" / "model_complexity.csv")
    write(cx[["display_name", "family", "params_M", "gflops"]].rename(columns={
        "display_name": "Model", "family": "Family", "params_M": "Parameters (M)", "gflops": "GFLOPs (fvcore)"}),
        "tableS_complexity.csv")


def write_orig_vs_tuned(fx):
    rows = []
    for m in SCRATCH:
        for exp, label in (("orig_noabort", "Original shared protocol, 100 epochs, no early stop"),
                           ("tuned", "Tuned, final checkpoint")):
            row = {"Model": DISPLAY_NAME[m], "Protocol": label}
            any_ = False
            for inp in INPUTS:
                e = fx.get((exp, m, inp))
                row[f"Macro AUC [95% CI] ({INPUT_LABEL[inp]})"] = ci(e) if e else "–"
                row[f"Macro F1 ({INPUT_LABEL[inp]})"] = f3(e["point"]["f1_macro"]) if e else "–"
                any_ = any_ or bool(e)
            if any_:
                rows.append(row)
    for m in SCRATCH[:6]:
        e = fx.get(("orig", m, "A_mid"))
        if e:
            rows.append({"Model": DISPLAY_NAME[m], "Protocol": "Original protocol as run (Table 3)",
                         "Macro AUC [95% CI] (A)": ci(e), "Macro F1 (A)": f3(e["point"]["f1_macro"])})
    if rows:
        write(pd.DataFrame(rows), "tableS_original_vs_tuned.csv")


def main():
    fx = load_fixed()
    best = revised().get("best_input") or "C_roicrop"
    table4(fx)
    table5(fx, best)
    table6()
    table7(fx, best)
    supplements(fx, best)
    print("tables written:", sorted(p.name for p in TAB.glob("*.csv")))


if __name__ == "__main__":
    main()
