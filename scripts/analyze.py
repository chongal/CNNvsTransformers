import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment import revised
from models import ATTENTION_MODELS, CNN_MODELS, DISPLAY_NAME, MAIN_MODELS
from statlib import (bootstrap_metrics, bootstrap_p, corrected_resampled_ttest, delong_test,
                     group_bootstrap_indices, holm, percentile_ci)
from utils import metric_panel

RUNS = ROOT / "results" / "runs"
STATS = ROOT / "results" / "stats"
PCOLS = ["p_healthy", "p_partial", "p_complete"]
ORDER = ["densenet121", "regnety_004", "convmixer_256_8", "vit_tiny_p8", "pvt_v2_b0", "mobilevit_xs", "cct_7_3x2",
         "densenet121_radimagenet", "vit_tiny_in1k", "densenet201", "vit_small_p8"]
KEYS = ["auc_macro", "auc_weighted", "auc_healthy", "auc_partial", "auc_complete", "auc_injured_vs_healthy",
        "auc_complete_vs_rest", "f1_macro", "f1_weighted", "precision_weighted", "recall_weighted", "accuracy",
        "balanced_accuracy", "qwk", "sensitivity_healthy", "sensitivity_partial", "sensitivity_complete",
        "specificity_healthy", "specificity_partial", "specificity_complete", "frac_pred_healthy"]
SEEDS = [f"seed{s}" for s in range(1000, 1005)]


def collect() -> pd.DataFrame:
    rows = []
    for mpath in RUNS.glob("*/*/*/*/metrics.json"):
        unit_dir = mpath.parent
        exp, model, inp, unit = unit_dir.relative_to(RUNS).parts
        m = json.loads(mpath.read_text(encoding="utf-8"))
        cfg = json.loads((unit_dir / "config.json").read_text(encoding="utf-8"))
        row = {"exp": exp, "model": model, "input": inp, "unit": unit, "seed": cfg["seed"],
               "checkpoint_used": m["checkpoint_used"], "epoch_used": m["epoch_used"], "epochs_run": m["epochs_run"],
               "aborted_at": m["aborted_at"], "steps": m["steps"], "wall_clock_s": m["wall_clock_s"],
               "train_loss_first": m["train_loss_first"], "train_loss_last": m["train_loss_last"],
               "params": m["params"], "commit": cfg["git"]["commit"]}
        for k in KEYS:
            row[f"test_{k}"] = m["test"].get(k)
            row[f"val_{k}"] = m["val"].get(k)
        for v, d in m["variants"].items():
            row[f"{v}_epoch"] = d["epoch"]
            for k in ("auc_macro", "f1_macro", "sensitivity_complete"):
                row[f"{v}_test_{k}"] = d["test"][k]
                row[f"{v}_val_{k}"] = d["val"][k]
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values(["exp", "input", "model", "unit"]).reset_index(drop=True) if len(df) else df


def load_probs(exp, model, inp, units, fname="test_predictions.csv"):
    frames = []
    for u in units:
        p = RUNS / exp / model / inp / u / fname
        if not p.exists():
            return None
        frames.append(pd.read_csv(p))
    vols = frames[0]["volume"].tolist()
    for f in frames[1:]:
        assert f["volume"].tolist() == vols
    return (frames[0]["y_true"].to_numpy(), np.stack([f[PCOLS].to_numpy() for f in frames]),
            frames[0]["examId"].to_numpy(), vols)


class FixedAnalysis:
    def __init__(self, n_boot, seed=0):
        part = pd.read_csv(ROOT / "results" / "partition_fixed.csv")
        self.n_boot = n_boot
        self.seed = seed
        self.idx = None
        self.vols = None
        self.part = part
        self.cache = {}

    def indices(self, exam, vols):
        if self.idx is None:
            self.vols = vols
            self.idx = group_bootstrap_indices(exam, self.n_boot, self.seed)
        assert vols == self.vols
        return self.idx

    def model_stats(self, exp, model, inp, units=SEEDS, fname="test_predictions.csv"):
        key = (exp, model, inp, tuple(units), fname)
        if key in self.cache:
            return self.cache[key]
        got = load_probs(exp, model, inp, units, fname)
        if got is None:
            return None
        y, P, exam, vols = got
        idx = self.indices(exam, vols)
        ens = P.mean(axis=0)
        point = metric_panel(y, ens)
        boot = bootstrap_metrics(y, ens, idx, KEYS)
        per_seed = pd.DataFrame([metric_panel(y, p) for p in P])
        res = {"exp": exp, "model": model, "input": inp, "n_seeds": len(units), "y": y, "ens": ens, "boot": boot,
               "point": {k: point[k] for k in KEYS},
               "ci": {k: percentile_ci(boot[k]) for k in KEYS},
               "seed_mean": {k: float(per_seed[k].mean()) for k in KEYS},
               "seed_sd": {k: float(per_seed[k].std(ddof=1)) for k in KEYS},
               "cm_sum": [[int(per_seed[f"cm_{a}{b}"].sum()) for b in range(3)] for a in range(3)]}
        self.cache[key] = res
        return res


def serialisable(res):
    return {k: v for k, v in res.items() if k not in ("y", "ens", "boot")}


def pairwise(fa, exp, inp, models, family):
    stats = {m: fa.model_stats(exp, m, inp) for m in models}
    stats = {m: s for m, s in stats.items() if s is not None}
    rows = []
    for a, b in itertools.combinations([m for m in models if m in stats], 2):
        sa, sb = stats[a], stats[b]
        d = sa["boot"]["auc_macro"] - sb["boot"]["auc_macro"]
        dl_inj = delong_test(1 - sa["ens"][:, 0], 1 - sb["ens"][:, 0], sa["y"] != 0)
        dl_cmp = delong_test(sa["ens"][:, 2], sb["ens"][:, 2], sa["y"] == 2)
        rows.append({"exp": exp, "input": inp, "family": family, "model_a": a, "model_b": b,
                     "auc_macro_a": sa["point"]["auc_macro"], "auc_macro_b": sb["point"]["auc_macro"],
                     "diff_auc_macro": sa["point"]["auc_macro"] - sb["point"]["auc_macro"],
                     "diff_ci_lo": percentile_ci(d)[0], "diff_ci_hi": percentile_ci(d)[1], "p_boot": bootstrap_p(d),
                     "auc_injured_a": dl_inj["auc_a"], "auc_injured_b": dl_inj["auc_b"], "p_delong_injured": dl_inj["p"],
                     "auc_complete_a": dl_cmp["auc_a"], "auc_complete_b": dl_cmp["auc_b"],
                     "p_delong_complete": dl_cmp["p"]})
    df = pd.DataFrame(rows)
    if len(df):
        for c in ("p_boot", "p_delong_injured", "p_delong_complete"):
            df[c + "_holm"] = holm(df[c].to_numpy())
    return df


def family_contrast_fixed(fa, exp, inp):
    stats = {m: fa.model_stats(exp, m, inp) for m in MAIN_MODELS}
    if any(s is None for s in stats.values()):
        return None
    out = {}
    for k in ("auc_macro", "auc_injured_vs_healthy", "auc_complete_vs_rest"):
        cnn = np.mean([stats[m]["boot"][k] for m in CNN_MODELS], axis=0)
        att = np.mean([stats[m]["boot"][k] for m in ATTENTION_MODELS], axis=0)
        d = cnn - att
        pt = (np.mean([stats[m]["point"][k] for m in CNN_MODELS])
              - np.mean([stats[m]["point"][k] for m in ATTENTION_MODELS]))
        out[k] = {"diff": float(pt), "ci": percentile_ci(d), "p": bootstrap_p(d)}
    adj = holm([out[k]["p"] for k in out])
    for k, a in zip(out, adj):
        out[k]["p_holm"] = float(a)
    return out


def cv_analysis(df):
    cv = df[df["exp"] == "cv"]
    if cv.empty:
        return None
    folds_csv = pd.read_csv(ROOT / "results" / "cv_folds.csv")
    sizes = folds_csv.groupby(["repeat", "fold", "split"]).size().unstack()
    n_train = float(sizes["train"].mean())
    n_test = float(sizes["test"].mean())
    models = [m for m in ORDER if m in set(cv["model"])]
    wide = {k: cv.pivot_table(index="unit", columns="model", values=f"test_{k}")
            for k in ("auc_macro", "auc_injured_vs_healthy", "auc_complete_vs_rest", "f1_macro", "balanced_accuracy",
                      "sensitivity_complete", "qwk")}
    per_model = []
    for m in models:
        row = {"model": m, "n_folds": int(wide["auc_macro"][m].notna().sum())}
        for k, w in wide.items():
            row[f"{k}_mean"] = float(w[m].mean())
            row[f"{k}_sd"] = float(w[m].std(ddof=1))
        per_model.append(row)
    per_model = pd.DataFrame(per_model)
    complete = wide["auc_macro"].dropna()
    pairs = []
    main = [m for m in MAIN_MODELS if m in complete.columns]
    for a, b in itertools.combinations(main, 2):
        t = corrected_resampled_ttest((complete[a] - complete[b]).to_numpy(), n_train, n_test)
        pairs.append({"model_a": a, "model_b": b, **t})
    pairs = pd.DataFrame(pairs)
    if len(pairs):
        pairs["p_holm"] = holm(pairs["p"].to_numpy())
    extra = []
    if "cct_7_3x2" in complete.columns:
        for b in main:
            t = corrected_resampled_ttest((complete["cct_7_3x2"] - complete[b]).to_numpy(), n_train, n_test)
            extra.append({"model_a": "cct_7_3x2", "model_b": b, **t})
    extra = pd.DataFrame(extra)
    if len(extra):
        extra["p_holm"] = holm(extra["p"].to_numpy())
    fam = []
    if all(m in complete.columns for m in MAIN_MODELS):
        for k in ("auc_macro", "auc_injured_vs_healthy", "auc_complete_vs_rest"):
            w = wide[k].dropna()
            d = w[list(CNN_MODELS)].mean(axis=1) - w[list(ATTENTION_MODELS)].mean(axis=1)
            fam.append({"metric": k, "cnn_mean": float(w[list(CNN_MODELS)].mean(axis=1).mean()),
                        "attention_mean": float(w[list(ATTENTION_MODELS)].mean(axis=1).mean()),
                        **corrected_resampled_ttest(d.to_numpy(), n_train, n_test)})
        fam = pd.DataFrame(fam)
        fam["p_holm"] = holm(fam["p"].to_numpy())
    else:
        fam = pd.DataFrame()
    return {"per_model": per_model, "pairs": pairs, "cct_pairs": extra, "family": fam,
            "n_train": n_train, "n_test": n_test, "per_fold": wide["auc_macro"]}


def checkpoint_comparison(df):
    rows = []
    for (exp, model, inp), g in df.groupby(["exp", "model", "input"]):
        if "final_test_auc_macro" not in g or g["best_val_auc_macro_test_auc_macro"].isna().all():
            continue
        rows.append({"exp": exp, "model": model, "input": inp, "n": len(g),
                     "final_test_auc_macro": g["final_test_auc_macro"].mean(),
                     "final_test_auc_macro_sd": g["final_test_auc_macro"].std(ddof=1),
                     "bestvalauc_test_auc_macro": g["best_val_auc_macro_test_auc_macro"].mean(),
                     "bestvalauc_test_auc_macro_sd": g["best_val_auc_macro_test_auc_macro"].std(ddof=1),
                     "bestvalauc_epoch_mean": g["best_val_auc_macro_epoch"].mean(),
                     "bestvalauc_epoch_min": g["best_val_auc_macro_epoch"].min(),
                     "bestvalauc_epoch_max": g["best_val_auc_macro_epoch"].max(),
                     "final_val_auc_macro": g["final_val_auc_macro"].mean(),
                     "bestvalauc_val_auc_macro": g["best_val_auc_macro_val_auc_macro"].mean(),
                     "bestvalf1m_test_auc_macro": g["best_val_f1_macro_test_auc_macro"].mean(),
                     "bestvalf1w_test_auc_macro": g["best_val_f1_weighted_test_auc_macro"].mean(),
                     "final_test_f1_macro": g["final_test_f1_macro"].mean(),
                     "bestvalauc_test_f1_macro": g["best_val_auc_macro_test_f1_macro"].mean()})
    return pd.DataFrame(rows)


def late_stability(exp_filter=("tuned",)):
    rows = []
    for h in RUNS.glob("*/*/*/*/history.csv"):
        exp, model, inp, unit = h.parent.relative_to(RUNS).parts
        if exp not in exp_filter:
            continue
        d = pd.read_csv(h)
        tail = d.tail(max(5, len(d) // 10))
        rows.append({"exp": exp, "model": model, "input": inp, "unit": unit,
                     "val_auc_macro_last10pct_sd": tail["val_auc_macro"].std(ddof=1),
                     "val_auc_macro_last10pct_range": tail["val_auc_macro"].max() - tail["val_auc_macro"].min(),
                     "train_loss_last10pct_sd": tail["train_loss"].std(ddof=1),
                     "val_auc_macro_all_epochs_sd": d["val_auc_macro"].std(ddof=1)})
    return pd.DataFrame(rows)


def training_fit(exps=("orig", "orig_noabort", "tuned")):
    rows = []
    for h in RUNS.glob("*/*/*/*/history.csv"):
        exp, model, inp, unit = h.parent.relative_to(RUNS).parts
        if exp not in exps or not (h.parent / "metrics.json").exists():
            continue
        d = pd.read_csv(h)
        rows.append({"exp": exp, "model": model, "input": inp, "unit": unit, "epochs": int(d["epoch"].iloc[-1]),
                     "train_loss_first": float(d["train_loss"].iloc[0]),
                     "train_loss_last": float(d["train_loss"].iloc[-1]),
                     "train_nll_last": float(d["train_nll"].iloc[-1]),
                     "train_acc_last": float(d["train_acc"].iloc[-1])})
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, runs
    keys = ["train_loss_first", "train_loss_last", "train_nll_last", "train_acc_last"]
    agg = runs.groupby(["exp", "model", "input"]).agg(
        n=("unit", "size"), epochs_mean=("epochs", "mean"),
        **{f"{k}_{f}": (k, f) for k in keys for f in ("mean", "min", "max")}).reset_index()
    return runs.sort_values(["exp", "input", "model", "unit"]), agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    rev = revised()
    n_boot = args.n_boot or int(rev["n_boot"])
    STATS.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(STATS / "all_runs.csv", index=False)
    fa = FixedAnalysis(n_boot)
    fixed = []
    pair_frames = []
    fam_rows = []
    for (exp, inp), g in df[df["unit"].isin(SEEDS)].groupby(["exp", "input"]):
        complete = [m for m in ORDER if (g["model"] == m).sum() == 5]
        for m in complete:
            s = fa.model_stats(exp, m, inp)
            if s is not None:
                fixed.append(serialisable(s))
            if exp in ("orig", "orig_noabort"):
                for variant in ("final", "best_val_auc_macro"):
                    s2 = fa.model_stats(exp, m, inp, fname=f"test_predictions_{variant}.csv")
                    if s2 is not None:
                        r = serialisable(s2)
                        r["exp"] = f"{exp}@{variant}"
                        fixed.append(r)
        main = [m for m in MAIN_MODELS if m in complete]
        if len(main) >= 2:
            pair_frames.append(pairwise(fa, exp, inp, main, "main"))
        if "cct_7_3x2" in complete and main:
            pair_frames.append(pairwise_ref(fa, exp, inp, "cct_7_3x2", main, "cct_vs_main"))
        if exp == "tuned":
            refs = [r for r in ("densenet121_radimagenet", "vit_tiny_in1k") if (df[(df["exp"] == "pretrained") & (df["input"] == inp) & (df["model"] == r)].shape[0] == 5)]
            for r in refs:
                pair_frames.append(pairwise_cross(fa, ("pretrained", r), [("tuned", m) for m in complete], inp,
                                                  f"{r}_vs_scratch"))
        fc = family_contrast_fixed(fa, exp, inp)
        if fc:
            for k, v in fc.items():
                fam_rows.append({"exp": exp, "input": inp, "metric": k, "diff": v["diff"], "ci_lo": v["ci"][0],
                                 "ci_hi": v["ci"][1], "p": v["p"], "p_holm": v["p_holm"]})
    (STATS / "fixed_test.json").write_text(json.dumps(fixed, indent=1, default=float), encoding="utf-8")
    pairs = pd.concat(pair_frames) if pair_frames else pd.DataFrame()
    pairs.to_csv(STATS / "pairwise_fixed.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(STATS / "family_contrast_fixed.csv", index=False)
    extra_contrasts(fa, rev.get("best_input") or "C_roicrop").to_csv(STATS / "extra_contrasts.csv", index=False)
    cv = cv_analysis(df)
    if cv:
        cv["per_model"].to_csv(STATS / "cv_per_model.csv", index=False)
        cv["pairs"].to_csv(STATS / "cv_pairs.csv", index=False)
        cv["cct_pairs"].to_csv(STATS / "cv_cct_pairs.csv", index=False)
        cv["family"].to_csv(STATS / "cv_family_contrast.csv", index=False)
        cv["per_fold"].to_csv(STATS / "cv_per_fold_auc_macro.csv")
        (STATS / "cv_sizes.json").write_text(json.dumps({"n_train_mean": cv["n_train"], "n_test_mean": cv["n_test"]}))
    checkpoint_comparison(df).to_csv(STATS / "checkpoint_rule_comparison.csv", index=False)
    fit_runs, fit = training_fit()
    fit_runs.to_csv(STATS / "training_fit_runs.csv", index=False)
    fit.to_csv(STATS / "training_fit.csv", index=False)
    late_stability(("tuned", "ablation_sampler", "ablation_weights", "ablation_both")).to_csv(
        STATS / "late_epoch_stability.csv", index=False)
    print(f"runs: {len(df)}; fixed-test model entries: {len(fixed)}; pair rows: {len(pairs)}")


def pairwise_ref(fa, exp, inp, ref, others, family):
    sr = fa.model_stats(exp, ref, inp)
    rows = []
    for b in others:
        sb = fa.model_stats(exp, b, inp)
        d = sr["boot"]["auc_macro"] - sb["boot"]["auc_macro"]
        rows.append({"exp": exp, "input": inp, "family": family, "model_a": ref, "model_b": b,
                     "auc_macro_a": sr["point"]["auc_macro"], "auc_macro_b": sb["point"]["auc_macro"],
                     "diff_auc_macro": sr["point"]["auc_macro"] - sb["point"]["auc_macro"],
                     "diff_ci_lo": percentile_ci(d)[0], "diff_ci_hi": percentile_ci(d)[1], "p_boot": bootstrap_p(d)})
    df = pd.DataFrame(rows)
    df["p_boot_holm"] = holm(df["p_boot"].to_numpy())
    return df


def pairwise_cross(fa, ref, others, inp, family):
    sr = fa.model_stats(ref[0], ref[1], inp)
    rows = []
    for exp_b, b in others:
        sb = fa.model_stats(exp_b, b, inp)
        if sb is None:
            continue
        d = sr["boot"]["auc_macro"] - sb["boot"]["auc_macro"]
        rows.append({"exp": f"{ref[0]}|{exp_b}", "input": inp, "family": family, "model_a": ref[1], "model_b": b,
                     "auc_macro_a": sr["point"]["auc_macro"], "auc_macro_b": sb["point"]["auc_macro"],
                     "diff_auc_macro": sr["point"]["auc_macro"] - sb["point"]["auc_macro"],
                     "diff_ci_lo": percentile_ci(d)[0], "diff_ci_hi": percentile_ci(d)[1], "p_boot": bootstrap_p(d)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_boot_holm"] = holm(df["p_boot"].to_numpy())
    return df


def contrast(fa, pairs, family):
    rows = []
    for (ea, ma, ia), (eb, mb, ib) in pairs:
        sa, sb = fa.model_stats(ea, ma, ia), fa.model_stats(eb, mb, ib)
        if sa is None or sb is None:
            continue
        d = sa["boot"]["auc_macro"] - sb["boot"]["auc_macro"]
        rows.append({"family": family, "exp_a": ea, "model_a": ma, "input_a": ia, "exp_b": eb, "model_b": mb,
                     "input_b": ib, "auc_macro_a": sa["point"]["auc_macro"], "auc_macro_b": sb["point"]["auc_macro"],
                     "diff_auc_macro": sa["point"]["auc_macro"] - sb["point"]["auc_macro"],
                     "diff_ci_lo": percentile_ci(d)[0], "diff_ci_hi": percentile_ci(d)[1], "p_boot": bootstrap_p(d)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_boot_holm"] = holm(out["p_boot"].to_numpy())
    return out


def extra_contrasts(fa, best):
    scratch = list(MAIN_MODELS) + ["cct_7_3x2"]
    frames = [contrast(fa, [(("tuned", m, a), ("tuned", m, b)) for m in scratch], f"input_{a}_vs_{b}")
              for a, b in (("C_roicrop", "A_mid"), ("B_roimid", "A_mid"), ("C_roicrop", "B_roimid"))]
    frames.append(contrast(fa, [(("larger", big, best), ("tuned", src, best))
                                for big, src in (("densenet201", "densenet121"), ("vit_small_p8", "vit_tiny_p8"))],
                           "larger_vs_base"))
    return pd.concat(frames)


if __name__ == "__main__":
    main()
