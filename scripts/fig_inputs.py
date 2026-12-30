import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import style
from data import build_input_store, load_volume, read_metadata, roi_square, slice_axis
from experiment import revised

LABEL = {0: "healthy", 1: "partial", 2: "complete"}
TITLES = {"A_mid": "(A) geometric middle slice", "B_roimid": "(B) ROI-middle slice", "C_roicrop": "(C) ROI crop"}
YLABELS = {"A_mid": "(A) geometric\nmiddle slice", "B_roimid": "(B) ROI-middle\nslice", "C_roicrop": "(C) ROI crop"}


def main():
    style.setup()
    rev = revised()
    margin = float(rev["roi_margin"])
    frame = read_metadata(ROOT / "dataset" / "kneeMRI")
    rng = np.random.default_rng(12)
    idx = []
    for c, k in ((0, 6), (1, 4), (2, 2)):
        idx += list(rng.choice(np.flatnonzero(frame["label"].to_numpy() == c), k, replace=False))
    stores = {m: build_input_store(frame, m, 128, margin, ROOT / "results" / "cache") for m in TITLES}
    fig, axes = plt.subplots(3, 12, figsize=(10.0, 3.35))
    for col, i in enumerate(idx):
        row = frame.iloc[i]
        vol = load_volume(row.path)
        h, w = vol.shape[1], vol.shape[2]
        for r, mode in enumerate(TITLES):
            ax = axes[r, col]
            ax.imshow(stores[mode].get(row.uid)[0].numpy(), cmap="gray")
            if mode in ("A_mid", "B_roimid"):
                sx, sy = 128 / w, 128 / h
                ax.add_patch(Rectangle((row.roiX * sx, row.roiY * sy), row.roiWidth * sx, row.roiHeight * sy,
                                       fill=False, ec="#eda100", lw=0.8))
            else:
                y0, x0, side = roi_square(int(row.roiX), int(row.roiY), int(row.roiWidth), int(row.roiHeight),
                                          h, w, margin)
                s = 128 / side
                ax.add_patch(Rectangle(((row.roiX - x0) * s, (row.roiY - y0) * s), row.roiWidth * s,
                                       row.roiHeight * s, fill=False, ec="#eda100", lw=0.8, ls="--"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                inside = row.roiZ <= vol.shape[slice_axis(vol.shape)] // 2 < row.roiZ + row.roiDepth
                ax.set_title(f"{LABEL[int(row.label)]}\n{row.volumeFilename[:-4]}" + ("" if inside else "\n(A outside ROI)"),
                             fontsize=5.5)
            if col == 0:
                ax.set_ylabel(YLABELS[mode], fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    out = ROOT / "results" / "figures" / "figS2_inputs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
