import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

import style
from experiment import revised
from models import DISPLAY_NAME

RUNS = ROOT / "results" / "runs"
FIG = ROOT / "results" / "figures"
SEEDS = [f"seed{s}" for s in range(1000, 1005)]
PCOLS = ["p_healthy", "p_partial", "p_complete"]
CLASSES = ["Healthy", "Partially injured", "Completely ruptured"]
INPUT_NAME = {"A_mid": "geometric middle slice (A)", "B_roimid": "ROI-middle slice (B)", "C_roicrop": "ROI crop (C)"}
CM = 2.54


def histories(exp, model, inp):
    hs = []
    for u in SEEDS:
        p = RUNS / exp / model / inp / u / "history.csv"
        if p.exists():
            hs.append(pd.read_csv(p))
    return hs


def mean_sd(hs, col):
    n = max(len(h) for h in hs)
    arr = np.full((len(hs), n), np.nan)
    for i, h in enumerate(hs):
        arr[i, :len(h)] = h[col].to_numpy()
    with np.errstate(all="ignore"):
        m = np.nanmean(arr, axis=0)
        s = np.nanstd(arr, axis=0, ddof=1) if len(hs) > 1 else np.zeros(n)
    return np.arange(1, n + 1), m, np.nan_to_num(s)


def draw(ax, x, m, s, model):
    ax.plot(x, m, color=style.COLOR[model], linestyle=style.linestyle(model), linewidth=1.1,
            marker=style.MARKER[model], markevery=max(1, len(x) // 6), markersize=3)
    ax.fill_between(x, m - s, m + s, color=style.COLOR[model], alpha=0.15, linewidth=0)


def legend_handles(models):
    return [Line2D([], [], color=style.COLOR[m], linestyle=style.linestyle(m), marker=style.MARKER[m],
                   markersize=4, linewidth=1.2, label=DISPLAY_NAME[m]) for m in models]


def fig3(best):
    cols = [("orig", "A_mid", "train_loss", "val_loss", "(a) Original protocol, as run (A)"),
            ("orig_noabort", "A_mid", "train_loss", "val_loss", "(b) Original protocol, no early stop (A)"),
            ("tuned", best, "train_nll", "val_nll",
             f"(c) Tuned, {int(revised()['epochs_final'])} epochs, input {best[0]}")]
    models = [m for m in style.ORDER]
    fig, axes = plt.subplots(2, 3, figsize=(16 / CM, 10.5 / CM), sharey="row")
    present = set()
    for c, (exp, inp, tcol, vcol, title) in enumerate(cols):
        for m in models:
            hs = histories(exp, m, inp)
            if len(hs) < 5:
                continue
            present.add(m)
            draw(axes[0, c], *mean_sd(hs, tcol), m)
            draw(axes[1, c], *mean_sd(hs, vcol), m)
        axes[0, c].set_title(title, fontsize=7.5)
        axes[1, c].set_xlabel("Epoch")
        if exp == "orig":
            for r in (0, 1):
                axes[r, c].axvline(20, color="#52514e", linewidth=0.7, linestyle=":")
            axes[0, c].text(21, 0.98, "automatic stop\n(4 models)", transform=axes[0, c].get_xaxis_transform(),
                            fontsize=5.5, va="top", color="#52514e")
    axes[0, 0].set_ylabel("Training loss")
    axes[1, 0].set_ylabel("Validation loss")
    axes[0, 2].set_ylabel("Training CE (unweighted)", fontsize=6.5)
    axes[1, 2].set_ylabel("Validation CE (unweighted)", fontsize=6.5)
    axes[0, 2].yaxis.set_tick_params(labelleft=True)
    axes[1, 2].yaxis.set_tick_params(labelleft=True)
    fig.legend(handles=legend_handles([m for m in models if m in present]), loc="lower center", ncol=4,
               frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6, h_pad=0.6)
    fig.savefig(FIG / "fig3_loss_curves.png", dpi=300)
    plt.close(fig)


def ensemble(exp, model, inp):
    ds = []
    for u in SEEDS:
        p = RUNS / exp / model / inp / u / "test_predictions.csv"
        if not p.exists():
            return None
        ds.append(pd.read_csv(p))
    return ds[0]["y_true"].to_numpy(), np.mean([d[PCOLS].to_numpy() for d in ds], axis=0), ds


def fig4(best):
    fig, axes = plt.subplots(1, 3, figsize=(16 / CM, 6.4 / CM))
    present = []
    for m in style.ORDER:
        got = ensemble("tuned", m, best)
        if got is None:
            continue
        present.append(m)
        y, p, _ = got
        for c in range(3):
            fpr, tpr, _ = roc_curve(y == c, p[:, c])
            axes[c].plot(fpr, tpr, color=style.COLOR[m], linestyle=style.linestyle(m), linewidth=1.1,
                         marker=style.MARKER[m], markevery=max(1, len(fpr) // 5), markersize=3)
    for c in range(3):
        axes[c].plot([0, 1], [0, 1], color="#9a9893", linewidth=0.7, linestyle=":")
        axes[c].set_title(f"{CLASSES[c]} vs rest", fontsize=7.5)
        axes[c].set_xlabel("False-positive rate")
        axes[c].set_aspect("equal")
        axes[c].set_xlim(0, 1)
        axes[c].set_ylim(0, 1.01)
    axes[0].set_ylabel("True-positive rate")
    fig.legend(handles=legend_handles(present), loc="lower center", ncol=4, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(FIG / "fig4_roc.png", dpi=300)
    plt.close(fig)


def fig5(best):
    models = [m for m in style.ORDER if ensemble("tuned", m, best) is not None]
    fig, axes = plt.subplots(2, 4, figsize=(16 / CM, 8.6 / CM))
    labels = ["H", "P", "C"]
    for ax, m in zip(axes.ravel(), models):
        cm = np.zeros((3, 3))
        for u in SEEDS:
            d = pd.read_csv(RUNS / "tuned" / m / best / u / "test_predictions.csv")
            pred = d[PCOLS].to_numpy().argmax(1)
            for a, b in zip(d["y_true"], pred):
                cm[a, b] += 1
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{norm[a, b]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[a, b] > 0.55 else "#0b0b0b")
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.grid(False)
        ax.set_title(DISPLAY_NAME[m], fontsize=7)
        ax.tick_params(length=0)
    for ax in axes.ravel()[len(models):]:
        ax.axis("off")
    if len(models) < 8:
        ax = axes.ravel()[-1]
        ax.text(0.05, 0.5, "Rows: reference\nColumns: prediction\nH healthy, P partial,\nC complete\n"
                           "Summed over 5 seeds,\nrow-normalised", fontsize=6.5, va="center", transform=ax.transAxes)
    fig.tight_layout(w_pad=0.4, h_pad=0.8)
    fig.savefig(FIG / "fig5_confusion.png", dpi=300)
    plt.close(fig)


def main():
    style.setup()
    FIG.mkdir(parents=True, exist_ok=True)
    best = revised().get("best_input") or "C_roicrop"
    fig3(best)
    if ensemble("tuned", "densenet121", best) is not None:
        fig4(best)
        fig5(best)
    print("figures written")


if __name__ == "__main__":
    main()
