"""Entry point for the six-architecture comparison.

    python main.py --data-root /path/to/kneeMRI --models all

Protocol (Sections 2.5-2.6): the data is partitioned ONCE into 70 / 10 / 20
train / val / test, stratified by class and grouped by examination. That one
partition is then used by every architecture and every run. Each architecture
is trained five times on it with seeds 1000-1004, the runs differing only in
random initialisation, batch ordering and augmentation sampling, and results
are reported as mean +/- sample SD over those five runs.

Cross-validation is NOT the reported protocol. It is available as
"--protocol cv" for the confirmation experiment named in Section 4, and the
output directory should differ when it is used.

Writes, under --out:
    runs/<model>_<run>.json          per-run metrics, confusion matrix, history
    summary.json                     everything, machine-readable
    split.json                       the fixed partition, per-class counts
    table1_architectures.csv         measured parameter counts (Table 1)
    table3_main.csv                  support-weighted metrics (Table 3)
    table4_per_class.csv             per-class F1 and recall (Table 4)
    table5_confusion_<model>.csv     summed confusion matrix (Table 5)
    table6_convergence.csv           convergence check (Sections 2.8, 3.1)
    table_supplementary.csv          balanced accuracy and macro figures
    figure_params_vs_f1.csv          data for the scatter of Section 3.2
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml

from data import (
    AugConfig,
    SliceStore,
    build_loaders,
    class_weights,
    describe_split,
    make_cv_folds,
    make_split,
    read_metadata,
)
from models import (
    DISPLAY_NAME,
    FAMILY,
    PRIOR_RANK,
    REGISTRY,
    STRUCTURAL_PRIOR,
    build_model,
)
from training import TrainConfig, fit
from utils import (
    CLASS_NAMES,
    SUPPLEMENTARY_METRICS,
    TABLE3_METRICS,
    aggregate,
    count_parameters,
    fmt_mean_std,
    save_json,
    set_seed,
)

# A per-architecture config file may carry identifying information only. Any
# hyperparameter there would reintroduce exactly the confound Section 2.6
# exists to remove, so the loader refuses to apply one.
ALLOWED_MODEL_KEYS = {"model", "display_name", "family", "note", "reference"}


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def load_config(model_name: str, config_dir: Path) -> Dict:
    """Load configs/base.yaml, and refuse any per-architecture override.

    Section 2.9: "the training protocol is defined once and shared by all six
    architectures, with per-architecture configuration files containing no
    hyperparameter overrides". This function enforces that claim instead of
    trusting it.
    """
    base_path = config_dir / "base.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"{base_path} not found (use --config-dir)")
    with open(base_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    model_path = config_dir / f"{model_name}.yaml"
    if model_path.exists():
        with open(model_path, encoding="utf-8") as fh:
            extra = yaml.safe_load(fh) or {}
        offending = sorted(set(extra) - ALLOWED_MODEL_KEYS)
        if offending:
            raise ValueError(
                f"{model_path} sets {offending}, but the protocol is shared by "
                f"all six architectures and must not be tuned per model "
                f"(Section 2.6). Move the setting to base.yaml or remove it."
            )
    return cfg


# --------------------------------------------------------------------------- #
# one architecture
# --------------------------------------------------------------------------- #
def run_model(model_name: str, units: List[Tuple[str, Dict, int]],
              store: SliceStore, cfg: Dict, out_dir: Path) -> Dict:
    """Train one architecture once per unit (a run seed, or a CV fold)."""
    runs: List[Dict[str, float]] = []
    details: List[Dict] = []
    summed_cm = np.zeros((3, 3), dtype=int)
    n_params = None

    for tag, split, seed in units:
        set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))

        loaders = build_loaders(
            split,
            store,
            batch_size=int(cfg["batch_size"]),
            num_workers=int(cfg.get("num_workers", 0)),
            aug=AugConfig(**cfg.get("augmentation", {})),
            balanced_sampler=bool(cfg.get("balanced_sampler", True)),
        )

        model = build_model(
            model_name,
            num_classes=int(cfg["num_classes"]),
            in_chans=int(cfg["in_chans"]),
            drop_rate=float(cfg.get("drop_rate", 0.0)),
        )
        if n_params is None:
            n_params = count_parameters(model)

        train_cfg = TrainConfig(
            epochs=int(cfg["epochs"]),
            warmup_epochs=int(cfg["warmup_epochs"]),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
            min_lr_factor=float(cfg.get("min_lr_factor", 0.01)),
            label_smoothing=float(cfg["label_smoothing"]),
            grad_clip=float(cfg["grad_clip"]),
            use_class_weights=bool(cfg["use_class_weights"]),
            amp=bool(cfg["amp"]),
            early_stop_patience=int(cfg.get("early_stop_patience", 0)),
            min_progress_epoch=int(cfg.get("min_progress_epoch", 0)),
            min_progress_ratio=float(cfg.get("min_progress_ratio", 0.9)),
            monitor=str(cfg.get("monitor", "f1_macro")),
            device="cuda" if torch.cuda.is_available() else "cpu",
            log_every=int(cfg.get("log_every", 0)),
            seed=seed,
        )

        print(f"  {DISPLAY_NAME[model_name]}  {tag}  seed {seed}  "
              f"({n_params/1e6:.3f}M params)", flush=True)
        result = fit(model, loaders, train_cfg,
                     class_weights(split["train"]["label"].to_numpy()))

        if not result["converged"]:
            print(f"    WARNING: training loss did not fall below half its "
                  f"initial value ({result['train_loss_first']:.3f} -> "
                  f"{result['train_loss_final']:.3f}). Section 2.8: this is a "
                  f"convergence failure, not a performance result.", flush=True)

        runs.append(result["test_metrics"])
        summed_cm += np.array(result["confusion"], dtype=int)
        details.append({"run": tag, "seed": seed, **result})
        save_json({"model": model_name, "run": tag, "seed": seed, **result},
                  out_dir / "runs" / f"{model_name}_{tag}.json")

        del model, loaders
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    converged_runs = [d for d in details if d["converged"]]
    return {
        "model": model_name,
        "display_name": DISPLAY_NAME[model_name],
        "family": FAMILY[model_name],
        "structural_prior": STRUCTURAL_PRIOR[model_name],
        "prior_rank": PRIOR_RANK[model_name],
        "params": n_params,
        "n_runs": len(runs),
        "summary": aggregate(runs),
        # Section 2.8: the same aggregation restricted to runs that converged,
        # so a failure cannot quietly drag an architecture's mean down.
        "summary_converged_only": (aggregate([d["test_metrics"] for d in converged_runs])
                                   if converged_runs else {}),
        "summed_confusion": summed_cm.tolist(),
        "converged_runs": len(converged_runs),
        "train_loss_first_mean": float(np.mean([d["train_loss_first"] for d in details])),
        "train_loss_final_mean": float(np.mean([d["train_loss_final"] for d in details])),
        "best_epochs": [d["best_epoch"] for d in details],
        "seeds": [d["seed"] for d in details],
        "mean_wall_clock_s": float(np.mean([d["wall_clock_s"] for d in details])),
    }


# --------------------------------------------------------------------------- #
# manuscript tables
# --------------------------------------------------------------------------- #
def _write(path: Path, header: List[str], rows: List[List]) -> None:
    # utf-8-sig so that the "+/-" of fmt_mean_std survives being opened in
    # Excel on the way into the manuscript
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_tables(results: List[Dict], out_dir: Path) -> None:
    # Tables 1, 3 and 4 are ordered by parameter count, as in the manuscript.
    order = sorted(results, key=lambda r: -r["params"])

    _write(out_dir / "table1_architectures.csv",
           ["Architecture", "Family", "Parameters", "Built-in structural prior"],
           [[r["display_name"], r["family"], f"{r['params']/1e6:.3f}M",
             r["structural_prior"]] for r in order])

    _write(out_dir / "table3_main.csv",
           ["Model", "Parameters"] + [label for _, label in TABLE3_METRICS],
           [[r["display_name"], f"{r['params']/1e6:.3f}M"]
            + [fmt_mean_std(r["summary"], key) for key, _ in TABLE3_METRICS]
            for r in order])

    _write(out_dir / "table4_per_class.csv",
           ["Model", "F1 healthy", "F1 partially injured", "F1 completely ruptured",
            "Recall healthy", "Recall partially injured", "Recall completely ruptured"],
           [[r["display_name"]]
            + [fmt_mean_std(r["summary"], f"f1_{c}") for c in CLASS_NAMES]
            + [fmt_mean_std(r["summary"], f"recall_{c}") for c in CLASS_NAMES]
            for r in order])

    # Table 5: one summed confusion matrix per architecture. Every run shares
    # the same test partition, so each cell counts every test case once per
    # run -- the matrix shows which confusions recur across initialisations.
    for r in order:
        _write(out_dir / f"table5_confusion_{r['model']}.csv",
               ["", "Predicted healthy", "Predicted partial", "Predicted complete"],
               [[name] + list(row) for name, row in zip(
                   ("Healthy", "Partially injured", "Completely ruptured"),
                   r["summed_confusion"])])

    # Section 3.1
    _write(out_dir / "table6_convergence.csv",
           ["Model", "Runs", "Converged", "Mean first-epoch train loss",
            "Mean final-epoch train loss", "Ratio"],
           [[r["display_name"], r["n_runs"], r["converged_runs"],
             f"{r['train_loss_first_mean']:.3f}",
             f"{r['train_loss_final_mean']:.3f}",
             f"{r['train_loss_final_mean'] / r['train_loss_first_mean']:.3f}"
             if r["train_loss_first_mean"] else "n/a"]
            for r in order])

    _write(out_dir / "table_supplementary.csv",
           ["Model", "Family", "Parameters"]
           + [label for _, label in SUPPLEMENTARY_METRICS],
           [[r["display_name"], r["family"], f"{r['params']/1e6:.3f}M"]
            + [fmt_mean_std(r["summary"], key) for key, _ in SUPPLEMENTARY_METRICS]
            for r in order])

    # Section 3.2: parameter count against performance, and Section 3.3:
    # observed ranking against the ranking by structural prior.
    by_f1 = sorted(results, key=lambda r: -r["summary"]["f1_weighted"]["mean"])
    _write(out_dir / "figure_params_vs_f1.csv",
           ["Model", "Family", "Params (M)", "Prior rank", "Observed rank",
            "F1 weighted mean", "F1 weighted SD", "Balanced accuracy mean"],
           [[r["display_name"], r["family"], f"{r['params']/1e6:.4f}",
             r["prior_rank"], by_f1.index(r) + 1,
             f"{r['summary']['f1_weighted']['mean']:.4f}",
             f"{r['summary']['f1_weighted']['std']:.4f}",
             f"{r['summary']['balanced_accuracy']['mean']:.4f}"]
            for r in order])


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Six backbones, three-class ACL classification, from scratch."
    )
    ap.add_argument("--data-root", required=True,
                    help="directory containing metadata.csv and the volumes")
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--runs", type=int, default=None,
                    help="runs per architecture on the fixed partition. "
                         "Default is 'runs' from configs/base.yaml, i.e. the "
                         "five runs of Section 2.5")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="first run seed; run k uses seed-base + k. Default is "
                         "seed_base from configs/base.yaml, i.e. seeds 1000-1004")
    ap.add_argument("--protocol", choices=["single", "cv"], default="single",
                    help="'single' (default) = one fixed 70/10/20 partition, "
                         "five seeds, as reported. 'cv' = grouped stratified "
                         "cross-validation, the confirmation experiment of "
                         "Section 4; use a separate --out directory for it")
    ap.add_argument("--cv-folds", type=int, default=5,
                    help="number of folds when --protocol cv")
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--slice-mode", choices=["central", "roi"], default=None,
                    help="override slice_mode from configs/base.yaml. 'central' "
                         "= geometric middle slice, 'roi' = centre of the "
                         "annotated ACL region. Use separate --out directories "
                         "when running both")
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for the partition itself. Independent of the run "
                         "seeds, so all architectures and all runs see exactly "
                         "the same partition. Default is 'split_seed' from "
                         "configs/base.yaml")
    ap.add_argument("--max-runs", type=int, default=0,
                    help="run only the first N units (0 = all). --max-runs 1 is "
                         "a smoke test: it checks that every architecture "
                         "converges before committing GPU hours. Results from a "
                         "truncated run are NOT publication-ready")
    args = ap.parse_args()

    names = sorted(REGISTRY) if args.models == ["all"] else args.models
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}; available: {sorted(REGISTRY)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(args.config_dir)

    # The protocol is shared, so resolve it once rather than per architecture.
    base_cfg = load_config(names[0], config_dir)
    slice_mode = args.slice_mode or str(base_cfg.get("slice_mode", "central"))
    seed_base = (args.seed_base if args.seed_base is not None
                 else int(base_cfg.get("seed_base", 1000)))
    n_runs = args.runs if args.runs is not None else int(base_cfg.get("runs", 5))
    split_seed = (args.split_seed if args.split_seed is not None
                  else int(base_cfg.get("split_seed", 0)))

    # ---- dataset (Section 2.1) -------------------------------------------- #
    frame = read_metadata(args.data_root)
    counts = frame["label"].value_counts().sort_index().to_dict()
    total = len(frame)
    print(f"loaded {total} volumes from {frame['group'].nunique()} examinations")
    for label, name in enumerate(CLASS_NAMES):
        n = int(counts.get(label, 0))
        print(f"  {label} = {name:9s} {n:4d}  ({100.0 * n / total:5.2f} %)")

    # ---- partition (Section 2.5) ------------------------------------------ #
    if args.protocol == "single":
        split = make_split(frame, test_frac=0.20, val_frac=0.10, seed=split_seed)
        units = [(f"seed{seed_base + k}", split, seed_base + k)
                 for k in range(n_runs)]
        split_report = describe_split(split)
        print(f"\nfixed 70/10/20 partition (split seed {split_seed}), "
              f"identical for every architecture and all {n_runs} runs:")
    else:
        if args.runs is not None:
            print("note: --runs applies to the fixed-partition protocol only; "
                  "with --protocol cv the number of runs is --cv-folds")
        folds = make_cv_folds(frame, n_folds=args.cv_folds, seed=split_seed)
        units = [(f"fold{k}", folds[k], seed_base + k) for k in range(len(folds))]
        split_report = {f"fold{k}": describe_split(folds[k])
                        for k in range(len(folds))}
        print(f"\n{args.cv_folds}-fold grouped stratified cross-validation "
              f"(confirmation protocol, Section 4):")

    for part, info in (split_report.items() if args.protocol == "single"
                       else split_report["fold0"].items()):
        print(f"  {part:5s} {info['volumes']:4d} volumes "
              f"({info['percent']:4.1f} %), {info['examinations']:4d} exams, "
              f"healthy {info['healthy']:3d} / partial {info['partial']:3d} / "
              f"complete {info['complete']:3d}")

    if args.max_runs:
        units = units[:args.max_runs]
        print(f"\n--max-runs {args.max_runs}: running {len(units)} unit(s); "
              f"results are NOT publication-ready")

    # ---- preprocessing, once for the whole study (Section 2.2) ------------ #
    print(f"\npreprocessing slices (slice_mode={slice_mode}, "
          f"{base_cfg['img_size']} x {base_cfg['img_size']}):")
    store = SliceStore(frame, slice_mode=slice_mode,
                       img_size=int(base_cfg["img_size"]))

    # ---- train ------------------------------------------------------------ #
    results: List[Dict] = []
    for name in names:
        print(f"\n=== {DISPLAY_NAME[name]} ===")
        cfg = load_config(name, config_dir)
        results.append(run_model(name, units, store, cfg, out_dir))

    # ---- report ----------------------------------------------------------- #
    save_json({"protocol": args.protocol,
               "runs_per_architecture": len(units),
               "seeds": [seed for _, _, seed in units],
               "split_seed": split_seed,
               "slice_mode": slice_mode,
               "dataset": {"volumes": total,
                           "examinations": int(frame["group"].nunique()),
                           "class_counts": {name: int(counts.get(i, 0))
                                            for i, name in enumerate(CLASS_NAMES)}},
               "partition": split_report,
               "results": results},
              out_dir / "summary.json")
    save_json(split_report, out_dir / "split.json")
    write_tables(results, out_dir)

    print("\n" + "=" * 84)
    print(f"{'Model':18s} {'Params':>9s}  " + "  ".join(
        f"{label:>15s}" for _, label in TABLE3_METRICS))
    for r in sorted(results, key=lambda x: -x["params"]):
        print(f"{r['display_name']:18s} {r['params']/1e6:8.3f}M  " + "  ".join(
            f"{fmt_mean_std(r['summary'], key):>15s}" for key, _ in TABLE3_METRICS))

    failed = [r for r in results if r["converged_runs"] < r["n_runs"]]
    if failed:
        print("\nconvergence failures (Section 2.8) -- exclude these from claims "
              "about architectural performance:")
        for r in failed:
            print(f"  {r['display_name']:18s} "
                  f"{r['n_runs'] - r['converged_runs']} of {r['n_runs']} runs "
                  f"(train loss {r['train_loss_first_mean']:.3f} -> "
                  f"{r['train_loss_final_mean']:.3f})")
    else:
        print("\nall runs met the convergence criterion of Section 2.8.")

    print(f"\ntables written to {out_dir}")


if __name__ == "__main__":
    main()