import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data import KneeMRISliceDataset, build_input_store, make_split, read_metadata
from experiment import revised
from models import DISPLAY_NAME, build_model
from utils import set_seed

MODELS = ["densenet121", "regnety_004", "convmixer_256_8", "vit_tiny_p8", "pvt_v2_b0", "mobilevit_xs", "cct_7_3x2"]
LRS = [1e-3, 3e-4, 1e-4]


def evaluate(model, loader):
    model.eval()
    loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            with torch.autocast("cuda"):
                logits = model(x)
            logits = logits.float()
            loss += float(nn.functional.cross_entropy(logits, y, reduction="sum"))
            correct += int((logits.argmax(1) == y).sum())
            n += len(y)
    return loss / n, correct / n


def run(name, lr, subset, store, steps, every, seed):
    set_seed(seed, deterministic=True)
    ds = KneeMRISliceDataset(subset, store, train=False)
    train_loader = DataLoader(ds, batch_size=32, shuffle=True, drop_last=False)
    eval_loader = DataLoader(ds, batch_size=64, shuffle=False)
    model = build_model(name).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    log = []
    step = 0
    window = []
    t0 = time.time()
    while step < steps:
        for x, y in train_loader:
            model.train()
            x, y = x.cuda(), y.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            window.append(loss.item())
            if step % every == 0:
                el, ea = evaluate(model, eval_loader)
                log.append({"step": step, "batch_loss": float(np.mean(window)), "eval_loss": el, "eval_acc": ea})
                window = []
            if step >= steps:
                break
    del model, opt
    torch.cuda.empty_cache()
    return pd.DataFrame(log), time.time() - t0


def summarise(subset, out, n):
    rows = []
    for name in MODELS:
        cands = []
        for lr in LRS:
            path = out / f"log_{name}_lr{lr:g}.csv"
            if not path.exists():
                continue
            log = pd.read_csv(path)
            hit = log[log["eval_acc"] >= 0.99]
            cands.append({
                "model": name, "display_name": DISPLAY_NAME[name], "lr": lr, "n_images": n,
                "class_counts": json.dumps(np.bincount(subset["label"], minlength=3).tolist()),
                "passed": bool(len(hit)), "first_step_acc_0.99": int(hit["step"].iloc[0]) if len(hit) else None,
                "final_eval_loss": float(log["eval_loss"].iloc[-1]), "final_eval_acc": float(log["eval_acc"].iloc[-1]),
                "min_eval_loss": float(log["eval_loss"].min()), "first_eval_loss": float(log["eval_loss"].iloc[0]),
                "steps": int(log["step"].iloc[-1]),
            })
        if not cands:
            continue
        passed = [c for c in cands if c["passed"]]
        best = (min(passed, key=lambda c: (c["first_step_acc_0.99"], c["final_eval_loss"])) if passed
                else min(cands, key=lambda c: c["final_eval_loss"]))
        for c in cands:
            c["selected_lr"] = c["lr"] == best["lr"]
            rows.append(c)
    return pd.DataFrame(rows)


def plot(summary, out):
    import matplotlib.pyplot as plt
    import style

    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for _, r in summary[summary["selected_lr"]].iterrows():
        log = pd.read_csv(out / f"log_{r['model']}_lr{r['lr']:g}.csv")
        kw = dict(color=style.COLOR[r["model"]], linestyle=style.linestyle(r["model"]),
                  marker=style.MARKER[r["model"]], markevery=max(1, len(log) // 8), markersize=4,
                  label=f"{r['display_name']} (lr {r['lr']:g})")
        axes[0].plot(log["step"], log["eval_loss"].clip(lower=1e-4), **kw)
        axes[1].plot(log["step"], log["eval_acc"], **kw)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Optimiser step")
    axes[0].set_ylabel("Cross-entropy on the subset")
    axes[1].set_xlabel("Optimiser step")
    axes[1].set_ylabel("Accuracy on the subset")
    axes[1].axhline(0.99, color="#52514e", linewidth=0.8, linestyle=":")
    axes[1].set_ylim(0, 1.02)
    axes[0].set_title("(a) Training loss")
    axes[1].set_title("(b) Training accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "figS1_overfit.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    rev = revised()
    n = int(rev["overfit_n"])
    out = ROOT / "results" / "overfit"
    out.mkdir(parents=True, exist_ok=True)
    frame = read_metadata(ROOT / "dataset" / "kneeMRI")
    split = make_split(frame, 0.2, 0.1, 0)
    train = split["train"]
    subset, _ = train_test_split(train, train_size=n, stratify=train["label"], random_state=0)
    subset = subset.reset_index(drop=True)
    subset[["examId", "volumeFilename", "label"]].to_csv(out / "subset.csv", index=False)
    store = build_input_store(frame, "C_roicrop", 128, float(rev["roi_margin"]), ROOT / "results" / "cache")
    for name in args.models:
        for lr in LRS:
            path = out / f"log_{name}_lr{lr:g}.csv"
            if path.exists():
                continue
            log, secs = run(name, lr, subset, store, args.steps, args.every, args.seed)
            log.to_csv(path, index=False)
            hit = log[log["eval_acc"] >= 0.99]
            print(f"{DISPLAY_NAME[name]:16s} lr {lr:g}: final loss {log['eval_loss'].iloc[-1]:.4f} "
                  f"acc {log['eval_acc'].iloc[-1]:.3f} first>=0.99 at "
                  f"{int(hit['step'].iloc[0]) if len(hit) else 'never'} ({secs:.0f}s)", flush=True)
    summary = summarise(subset, out, n)
    summary.to_csv(out / "summary.csv", index=False)
    plot(summary, out)
    print(summary[summary["selected_lr"]].to_string(index=False))


if __name__ == "__main__":
    main()
