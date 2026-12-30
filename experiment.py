import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from data import AugConfig, build_input_store, build_loaders, class_weights, make_split, read_metadata
from models import DISPLAY_NAME, FAMILY, MAIN_MODELS, build_model
from training import CHECKPOINT_VARIANTS, RunConfig, fit_run
from utils import CLASS_NAMES, count_parameters, metric_panel, set_seed

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"
CACHE = ROOT / "results" / "cache"
INPUTS = ("A_mid", "B_roimid", "C_roicrop")
SEEDS = (1000, 1001, 1002, 1003, 1004)
IMBALANCE = {"sampler": (True, False), "weights": (False, True), "both": (True, True), "none": (False, False)}
ALL_FROM_SCRATCH = MAIN_MODELS + ("cct_7_3x2",)


def load_yaml(path: Path) -> Dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def base_protocol() -> Dict:
    b = load_yaml(ROOT / "configs" / "base.yaml")
    return {
        "epochs": int(b["epochs"]), "warmup_epochs": int(b["warmup_epochs"]), "lr": float(b["lr"]),
        "weight_decay": float(b["weight_decay"]), "min_lr_factor": float(b["min_lr_factor"]),
        "label_smoothing": float(b["label_smoothing"]), "grad_clip": float(b["grad_clip"]),
        "batch_size": int(b["batch_size"]), "amp": bool(b["amp"]),
        "imbalance": "both" if b["balanced_sampler"] and b["use_class_weights"]
        else "sampler" if b["balanced_sampler"] else "weights" if b["use_class_weights"] else "none",
        "checkpoint": "best_val_" + str(b["monitor"]),
        "min_progress_epoch": int(b["min_progress_epoch"]), "min_progress_ratio": float(b["min_progress_ratio"]),
        "augmentation": dict(b["augmentation"]), "train_augment": True,
        "img_size": int(b["img_size"]), "split_seed": int(b["split_seed"]),
    }


def revised() -> Dict:
    return load_yaml(ROOT / "configs" / "revised.yaml")


def tuned_config(model: str) -> Dict:
    path = ROOT / "configs" / "tuned" / f"{model}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/tune.py --select first")
    return load_yaml(path)["hyperparameters"]


def revised_shared(rev: Dict) -> Dict:
    cfg = base_protocol()
    cfg.update({"epochs": int(rev["epochs_final"]), "checkpoint": rev["checkpoint_rule"],
                "min_progress_epoch": 0, "imbalance": rev["imbalance_final"]})
    return cfg


def apply_hparams(cfg: Dict, hp: Dict) -> Dict:
    cfg = json.loads(json.dumps(cfg))
    for k, v in hp.items():
        if k == "erase_prob":
            cfg["augmentation"]["erase_prob"] = float(v)
        else:
            cfg[k] = v
    return cfg


def sample_search_space(space: Dict, n: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        lo, hi = space["lr"]["log_uniform"]
        out.append({
            "trial": i,
            "lr": float(10 ** rng.uniform(np.log10(lo), np.log10(hi))),
            "weight_decay": float(rng.choice(space["weight_decay"])),
            "label_smoothing": float(rng.choice(space["label_smoothing"])),
            "warmup_epochs": int(rng.choice(space["warmup_epochs"])),
            "erase_prob": float(rng.choice(space["erase_prob"])),
            "imbalance": str(rng.choice(space["imbalance"])),
        })
    return out


def cv_assignments(frame: pd.DataFrame, repeats: int, folds: int, val_fraction: float, seed0: int) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold

    from data import _pick_balanced_fold

    rows = []
    labels = frame["label"].to_numpy()
    groups = frame["group"].to_numpy()
    for r in range(repeats):
        outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed0 + r)
        for f, (dev_idx, test_idx) in enumerate(outer.split(frame, labels, groups)):
            dev = frame.iloc[dev_idx].reset_index(drop=True)
            inner = StratifiedGroupKFold(n_splits=int(round(1 / val_fraction)), shuffle=True,
                                         random_state=seed0 + 100 * r + f)
            tr, va = _pick_balanced_fold(inner, dev, dev["label"].to_numpy(), dev["group"].to_numpy(),
                                         val_fraction)
            for part, idx in (("train", tr), ("val", va)):
                for v in dev.iloc[idx]["volumeFilename"]:
                    rows.append((r, f, v, part))
            for v in frame.iloc[test_idx]["volumeFilename"]:
                rows.append((r, f, v, "test"))
    out = pd.DataFrame(rows, columns=["repeat", "fold", "volumeFilename", "split"])
    meta = frame[["volumeFilename", "examId", "label"]]
    return out.merge(meta, on="volumeFilename")[["repeat", "fold", "examId", "volumeFilename", "label", "split"]]


def get_cv_folds(frame: pd.DataFrame, rev: Dict) -> pd.DataFrame:
    path = ROOT / "results" / "cv_folds.csv"
    if path.exists():
        return pd.read_csv(path)
    folds = cv_assignments(frame, int(rev["cv_repeats"]), int(rev["cv_folds"]),
                           float(rev["cv_val_fraction"]), int(rev["cv_seed"]))
    for (r, f), g in folds.groupby(["repeat", "fold"]):
        ex = {p: set(g.loc[g["split"] == p, "examId"]) for p in ("train", "val", "test")}
        assert not (ex["train"] & ex["val"]) and not (ex["train"] & ex["test"]) and not (ex["val"] & ex["test"])
        assert len(g) == len(frame)
    folds.to_csv(path, index=False)
    return folds


def split_from_assignment(frame: pd.DataFrame, assign: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    m = dict(zip(assign["volumeFilename"], assign["split"]))
    part = frame["volumeFilename"].map(m)
    out = {}
    for p in ("train", "val", "test"):
        sub = frame[part == p]
        order = assign.loc[assign["split"] == p, "volumeFilename"].tolist()
        out[p] = sub.set_index("volumeFilename").loc[order].reset_index()[frame.columns].reset_index(drop=True)
    return out


def make_jobs(phase: str, frame: pd.DataFrame) -> List[Dict]:
    rev = revised()
    jobs = []
    base = base_protocol()
    if phase == "orig":
        for m in MAIN_MODELS:
            for s in SEEDS:
                jobs.append(dict(exp="orig", model=m, input="A_mid", unit=f"seed{s}", seed=s, split="fixed", cfg=base))
    elif phase == "orig_noabort":
        cfg = dict(base, min_progress_epoch=0)
        for inp in INPUTS:
            for m in ALL_FROM_SCRATCH:
                if inp == "A_mid" and m == "cct_7_3x2":
                    continue
                for s in SEEDS:
                    jobs.append(dict(exp="orig_noabort", model=m, input=inp, unit=f"seed{s}", seed=s,
                                     split="fixed", cfg=cfg))
    elif phase == "ablation":
        for s in SEEDS[:int(rev["ablation_seeds"])]:
            for variant in ("sampler", "weights", "both"):
                cfg = dict(base, min_progress_epoch=0, checkpoint=rev["checkpoint_rule"], imbalance=variant)
                for m in ALL_FROM_SCRATCH:
                    jobs.append(dict(exp=f"ablation_{variant}", model=m, input="C_roicrop", unit=f"seed{s}",
                                     seed=s, split="fixed", cfg=cfg))
    elif phase == "tune":
        trials = sample_search_space(rev["search_space"], int(rev["tuning_trials"]), int(rev["tuning_seed"]))
        shared = revised_shared(rev)
        for t in trials:
            for m in ALL_FROM_SCRATCH:
                hp = {k: v for k, v in t.items() if k != "trial"}
                jobs.append(dict(exp="tune", model=m, input=rev["tuning_input"], unit=f"trial{t['trial']:02d}",
                                 seed=int(rev["tuning_run_seed"]), split="fixed", cfg=apply_hparams(shared, hp),
                                 hparams=hp))
    elif phase == "tuned":
        shared = revised_shared(rev)
        first = rev.get("best_input") or rev["tuning_input"]
        order = [first] + [i for i in INPUTS if i != first]
        for inp in order:
            for s in SEEDS:
                for m in ALL_FROM_SCRATCH:
                    hp = tuned_config(m)
                    jobs.append(dict(exp="tuned", model=m, input=inp, unit=f"seed{s}", seed=s, split="fixed",
                                     cfg=apply_hparams(shared, hp), hparams=hp))
    elif phase == "cv":
        shared = revised_shared(rev)
        folds = get_cv_folds(frame, rev)
        for r in range(int(rev["cv_repeats"])):
            for f in range(int(rev["cv_folds"])):
                for m in ALL_FROM_SCRATCH:
                    hp = tuned_config(m)
                    jobs.append(dict(exp="cv", model=m, input=rev["best_input"], unit=f"r{r}f{f}",
                                     seed=1000 + int(rev["cv_folds"]) * r + f, split=("cv", r, f),
                                     cfg=apply_hparams(shared, hp), hparams=hp))
    elif phase == "pretrained":
        shared = revised_shared(rev)
        for ref, src in (("densenet121_radimagenet", "densenet121"), ("vit_tiny_in1k", "vit_tiny_p8")):
            hp = dict(tuned_config(src))
            cfg = apply_hparams(shared, hp)
            cfg["backbone_lr_factor"] = 0.1
            if ref == "densenet121_radimagenet":
                cfg["amp"] = False
            for s in SEEDS:
                jobs.append(dict(exp="pretrained", model=ref, input=rev["best_input"], unit=f"seed{s}", seed=s,
                                 split="fixed", cfg=cfg, hparams=dict(hp, backbone_lr_factor=0.1, tuned_from=src,
                                                                      amp=cfg["amp"])))
    elif phase == "larger":
        shared = revised_shared(rev)
        for big, src in (("vit_small_p8", "vit_tiny_p8"), ("densenet201", "densenet121")):
            hp = tuned_config(src)
            for s in SEEDS:
                jobs.append(dict(exp="larger", model=big, input=rev["best_input"], unit=f"seed{s}", seed=s,
                                 split="fixed", cfg=apply_hparams(shared, hp), hparams=dict(hp, tuned_from=src)))
    else:
        raise SystemExit(f"unknown phase {phase}")
    return jobs


def run_dir(job: Dict) -> Path:
    return RUNS / job["exp"] / job["model"] / job["input"] / job["unit"]


def git_state() -> Dict:
    def g(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


def versions() -> Dict:
    import sklearn
    import timm
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "timm": timm.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "platform": platform.platform()}


def instantiate(name: str, cfg: Dict):
    if name in ("densenet121_radimagenet", "vit_tiny_in1k"):
        from models import build_reference
        return build_reference(name)
    return build_model(name)


def head_prefixes(name: str):
    return {"densenet121_radimagenet": ("classifier",), "vit_tiny_in1k": ("head",)}.get(name, ())


def save_predictions(path: Path, split_frame: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> None:
    assert (split_frame["label"].to_numpy() == y_true).all()
    pd.DataFrame({"examId": split_frame["examId"].to_numpy(), "volume": split_frame["volumeFilename"].to_numpy(),
                  "y_true": y_true.astype(int), "p_healthy": y_prob[:, 0], "p_partial": y_prob[:, 1],
                  "p_complete": y_prob[:, 2]}).to_csv(path, index=False)


def execute(job: Dict, frame: pd.DataFrame, stores: Dict, fixed: Dict, folds: pd.DataFrame | None) -> None:
    out = run_dir(job)
    cfg = job["cfg"]
    if job["split"] == "fixed":
        split = fixed
        split_desc = {"type": "fixed", "split_seed": cfg["split_seed"]}
    else:
        _, r, f = job["split"]
        split = split_from_assignment(frame, folds[(folds["repeat"] == r) & (folds["fold"] == f)])
        split_desc = {"type": "cv", "repeat": r, "fold": f}
    split_desc.update({p: {"volumes": len(split[p]),
                           "counts": np.bincount(split[p]["label"], minlength=3).tolist()}
                       for p in ("train", "val", "test")})
    sampler, weights = IMBALANCE[cfg["imbalance"]]
    set_seed(job["seed"], deterministic=True)
    loaders = build_loaders(split, stores[job["input"]], batch_size=int(cfg["batch_size"]), num_workers=0,
                            aug=AugConfig(**cfg["augmentation"]), balanced_sampler=sampler,
                            train_augment=bool(cfg.get("train_augment", True)))
    model = instantiate(job["model"], cfg)
    n_params = count_parameters(model)
    rc = RunConfig(epochs=int(cfg["epochs"]), warmup_epochs=int(cfg["warmup_epochs"]), lr=float(cfg["lr"]),
                   weight_decay=float(cfg["weight_decay"]), min_lr_factor=float(cfg["min_lr_factor"]),
                   label_smoothing=float(cfg["label_smoothing"]), grad_clip=float(cfg["grad_clip"]),
                   use_class_weights=weights, amp=bool(cfg["amp"]), checkpoint=cfg["checkpoint"],
                   min_progress_epoch=int(cfg.get("min_progress_epoch", 0)),
                   min_progress_ratio=float(cfg.get("min_progress_ratio", 0.9)),
                   backbone_lr_factor=float(cfg.get("backbone_lr_factor", 1.0)),
                   head_prefixes=head_prefixes(job["model"]))
    out.mkdir(parents=True, exist_ok=True)
    config = {"exp": job["exp"], "model": job["model"], "display_name": DISPLAY_NAME.get(job["model"], job["model"]),
              "family": FAMILY.get(job["model"], ""), "input_mode": job["input"], "unit": job["unit"],
              "seed": job["seed"], "params": n_params, "hyperparameters": cfg, "tuned_hparams": job.get("hparams"),
              "run_config": asdict(rc), "imbalance": {"sampler": sampler, "class_weights": weights},
              "roi_margin": float(revised().get("roi_margin", 0.5)), "split": split_desc,
              "git": git_state(), "versions": versions(),
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] {job['exp']} {job['model']} {job['input']} {job['unit']} "
          f"({n_params / 1e6:.2f}M)", flush=True)
    res = fit_run(model, loaders, rc, class_weights(split["train"]["label"].to_numpy()))
    pd.DataFrame(res["history"]).to_csv(out / "history.csv", index=False)
    if not all(np.isfinite(o["test_y_prob"]).all() and np.isfinite(o["val_y_prob"]).all()
               for o in res["outputs"].values()):
        raise RuntimeError("non-finite predicted probabilities")
    variants = {}
    for v, o in res["outputs"].items():
        save_predictions(out / f"test_predictions_{v}.csv", split["test"], o["test_y_true"], o["test_y_prob"])
        save_predictions(out / f"val_predictions_{v}.csv", split["val"], o["val_y_true"], o["val_y_prob"])
        variants[v] = {"epoch": o["epoch"], "val_score": o["val_score"],
                       "test": metric_panel(o["test_y_true"], o["test_y_prob"]),
                       "val": metric_panel(o["val_y_true"], o["val_y_prob"])}
    used = cfg["checkpoint"]
    o = res["outputs"][used]
    save_predictions(out / "test_predictions.csv", split["test"], o["test_y_true"], o["test_y_prob"])
    metrics = {"checkpoint_used": used, "epoch_used": o["epoch"], "test": variants[used]["test"],
               "val": variants[used]["val"], "variants": variants,
               "train_loss_first": res["train_loss_first"], "train_loss_last": res["train_loss_last"],
               "epochs_run": res["epochs_run"], "aborted_at": res["aborted_at"], "steps": res["steps"],
               "steps_per_epoch": res["steps_per_epoch"], "wall_clock_s": res["wall_clock_s"], "params": n_params}
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, out / "metrics.json")
    m = metrics["test"]
    print(f"    done in {res['wall_clock_s'] / 60:.1f} min, epochs {res['epochs_run']}, "
          f"test macro-AUC {m['auc_macro']:.3f} macro-F1 {m['f1_macro']:.3f} acc {m['accuracy']:.3f}", flush=True)
    del model, loaders
    torch.cuda.empty_cache()


def claim(path: Path) -> bool:
    path.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path / ".lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {socket.gethostname()} {time.time()}".encode())
    os.close(fd)
    return True


def prepare(frame: pd.DataFrame, inputs) -> Dict:
    rev = revised()
    margin = float(rev.get("roi_margin", 0.5))
    return {i: build_input_store(frame, i, 128, margin, CACHE) for i in inputs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "dataset" / "kneeMRI"))
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--inputs", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--clear-locks", action="store_true")
    args = ap.parse_args()
    if os.name == "nt" and not args.list and not args.clear_locks:
        import ctypes
        import ctypes.wintypes as wt
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)

        class PowerThrottling(ctypes.Structure):
            _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
        throttling = PowerThrottling(1, 1, 0)
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(throttling), ctypes.sizeof(throttling))

    frame = read_metadata(args.data_root)
    jobs = make_jobs(args.phase, frame)
    if args.models:
        jobs = [j for j in jobs if j["model"] in args.models]
    if args.inputs:
        jobs = [j for j in jobs if j["input"] in args.inputs]
    if args.clear_locks:
        for j in jobs:
            lk = run_dir(j) / ".lock"
            if lk.exists() and not (run_dir(j) / "metrics.json").exists():
                lk.unlink()
        return
    todo = [j for j in jobs if not (run_dir(j) / "metrics.json").exists()]
    print(f"phase {args.phase}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
    if args.list:
        for j in todo:
            print("  ", run_dir(j).relative_to(ROOT))
        return
    if not todo:
        return
    base = base_protocol()
    fixed = make_split(frame, test_frac=0.20, val_frac=0.10, seed=base["split_seed"])
    folds = get_cv_folds(frame, revised()) if args.phase == "cv" else None
    stores = prepare(frame, sorted({j["input"] for j in todo}))
    for j in todo:
        if (ROOT / "results" / "STOP").exists():
            print("results/STOP found: stopping before the next run", flush=True)
            break
        d = run_dir(j)
        if (d / "metrics.json").exists() or not claim(d):
            continue
        try:
            execute(j, frame, stores, fixed, folds)
        except Exception:
            import traceback
            (d / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"    FAILED {d}", flush=True)
            print(traceback.format_exc(), flush=True)
            torch.cuda.empty_cache()
        finally:
            lk = d / ".lock"
            if lk.exists():
                lk.unlink()


if __name__ == "__main__":
    main()
