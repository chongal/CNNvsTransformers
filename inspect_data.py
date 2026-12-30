"""Verify the dataset and produce the numbers the manuscript asks for. Run FIRST.

    python inspect_data.py --data-root /path/to/kneeMRI
    python inspect_data.py --data-root /path/to/kneeMRI --preview 8 --save-png previews

It reports the dataset figures given in the paper:

  Section 2.1  number of volumes, number of distinct examinations, and the
               count and percentage of each class
  Section 2.2  percentage of volumes for which the geometric middle slice
               falls OUTSIDE the annotated ACL region
  Section 2.5  the sizes and class composition of the fixed 70 / 10 / 20
               partition that every architecture and every run is trained on

It also checks the things that fail silently: the axis order of the volumes,
whether every file loads, and the intensity range that per-slice z-scoring
has to cope with.

It writes nothing except optional preview PNGs, and changes no data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import CLASS_NAMES, load_volume, make_split, read_metadata, slice_axis

CLASS_LABELS = {0: "healthy", 1: "partially injured", 2: "completely ruptured"}


def _rule(title: str) -> None:
    print("\n" + "-" * 78)
    print(title)
    print("-" * 78)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--preview", type=int, default=8,
                    help="volumes to print individually (0 = none)")
    ap.add_argument("--limit", type=int, default=0,
                    help="scan only the first N volumes instead of all of them; "
                         "0 = all. The Section 2.2 percentage is only valid "
                         "when every volume is scanned")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="must match --split-seed in main.py")
    ap.add_argument("--save-png", default="", help="directory for preview images")
    args = ap.parse_args()

    frame = read_metadata(args.data_root)

    # ---- Section 2.1 ------------------------------------------------------ #
    _rule("Section 2.1 -- dataset composition")
    total = len(frame)
    n_exams = int(frame["group"].nunique())
    print(f"metadata.csv lists {total} volumes from {n_exams} distinct "
          f"examinations")
    if total != n_exams:
        print(f"  {total - n_exams} volume(s) share an examId with another "
              f"volume: several series can come from one examination.")
        print("  The partition groups by examination (Section 2.5).")
    if total != 917:
        print(f"  NOTE: the original release describes 917 volumes; this copy "
              f"has {total}.")

    counts = frame["label"].value_counts().sort_index()
    print("\nclass distribution (these are the Section 2.1 numbers):")
    for label, n in counts.items():
        print(f"  {label} = {CLASS_LABELS.get(int(label), label):20s} {n:4d}  "
              f"({100.0 * n / total:5.2f} %)")
    print(f"  {'total':24s} {total:4d}")
    smallest = int(counts.min())
    print(f"\nsmallest class: {smallest} cases "
          f"({100.0 * smallest / total:.2f} % of the data)")

    # ---- Section 2.5 ------------------------------------------------------ #
    _rule("Section 2.5 -- the fixed 70 / 10 / 20 partition")
    split = make_split(frame, test_frac=0.20, val_frac=0.10, seed=args.split_seed)
    print(f"split seed {args.split_seed}; stratified by class, grouped by "
          f"examination, held fixed for every architecture and every run\n")
    print(f"  {'part':6s} {'volumes':>8s} {'%':>6s} {'exams':>7s} "
          f"{'healthy':>8s} {'partial':>8s} {'complete':>9s}")
    for part in ("train", "val", "test"):
        sub = split[part]
        per_class = np.bincount(sub["label"].to_numpy().astype(int), minlength=3)
        print(f"  {part:6s} {len(sub):8d} {100.0 * len(sub) / total:5.1f}% "
              f"{sub['group'].nunique():7d} "
              f"{per_class[0]:8d} {per_class[1]:8d} {per_class[2]:9d}")
    test_smallest = int(np.bincount(
        split["test"]["label"].to_numpy().astype(int), minlength=3).min())
    print(f"\nthe smallest class contributes {test_smallest} case(s) to the test "
          f"partition.")
    print("Section 4 should state this: per-class estimates for that class rest")
    print("on those cases alone, and the SD in Tables 3-4 describes sensitivity")
    print("to initialisation, not to the choice of partition.")

    # ---- Section 2.2: scan the volumes ------------------------------------ #
    _rule("Section 2.2 -- slice selection, and volume integrity")
    has_roi = {"roiZ", "roiDepth"} <= set(frame.columns)
    if not has_roi:
        print("NOTE: no roiZ/roiDepth columns; cannot compare the central slice")
        print("against the annotated region. slice_mode='roi' is unavailable.\n")

    n_scan = len(frame) if args.limit <= 0 else min(args.limit, len(frame))
    print(f"scanning {n_scan} of {len(frame)} volumes "
          f"(each one is opened once; this takes a minute or two)\n")

    axes, depths, offsets, inside_flags, ranges, failures = [], [], [], [], [], []
    for i in range(n_scan):
        row = frame.iloc[i]
        try:
            vol = load_volume(row["path"])
        except Exception as exc:                       # noqa: BLE001
            failures.append((row["volumeFilename"], repr(exc)))
            continue

        ax = slice_axis(vol.shape)
        depth = int(vol.shape[ax])
        mid = depth // 2
        axes.append(ax)
        depths.append(depth)
        ranges.append((float(vol.min()), float(vol.max())))

        if has_roi:
            z0 = float(row["roiZ"])
            z1 = z0 + float(row["roiDepth"])
            roi_mid = int(z0 + float(row["roiDepth"]) / 2)
            offsets.append(roi_mid - mid)
            inside_flags.append(bool(z0 <= mid <= z1))

        if i < args.preview:
            line = (f"  {row['volumeFilename']:22s} shape={tuple(vol.shape)} "
                    f"slice_axis={ax} depth={depth:3d} mid={mid:3d} "
                    f"range=[{vol.min():.0f}, {vol.max():.0f}]")
            if has_roi:
                line += (f" roi=[{z0:.0f},{z1:.0f}] roi_mid={roi_mid:3d} "
                         f"offset={roi_mid - mid:+d} "
                         f"{'inside' if inside_flags[-1] else 'OUTSIDE'}")
            print(line)

    if failures:
        print(f"\n*** {len(failures)} of {n_scan} volumes FAILED TO LOAD:")
        for name, exc in failures[:10]:
            print(f"      {name}: {exc}")
        print("*** Fix this before training; a missing volume is a silent")
        print("*** change to the class distribution.")

    # axis order
    if axes:
        uniq = sorted(set(axes))
        print(f"\nslice axis across {len(axes)} volumes: {uniq}; "
              f"depth {min(depths)}-{max(depths)} (median {int(np.median(depths))})")
        if uniq == [2]:
            print("  OK: axes are (H, W, D) with slices last, as documented in")
            print("  Section 2.1. data.py locates this axis automatically.")
        elif len(uniq) == 1:
            print(f"  Axes are consistent but slices sit on axis {uniq[0]} rather")
            print("  than the documented axis 2. data.py infers the axis so this")
            print("  still works -- confirm with --save-png that the slices look")
            print("  anatomical before trusting any result.")
        else:
            print("  *** WARNING: volumes disagree about which axis holds the")
            print("  *** slices. Inspect the outliers individually: a wrongly")
            print("  *** indexed volume yields a non-anatomical cross-section,")
            print("  *** and that error is invisible in the metrics.")

    # intensity, for the per-slice z-score of Section 2.2
    if ranges:
        lo = np.array([r[0] for r in ranges])
        hi = np.array([r[1] for r in ranges])
        print(f"\nintensity range across volumes: min {lo.min():.0f} to "
              f"{lo.max():.0f}, max {hi.min():.0f} to {hi.max():.0f}")
        print("  Twelve-bit records with per-volume scaling: this spread is why")
        print("  normalisation is per slice rather than dataset-wide.")

    # the Section 2.2 number
    if inside_flags:
        inside = np.array(inside_flags)
        off = np.array(offsets)
        pct_outside = 100.0 * (1.0 - inside.mean())
        print(f"\nROI centre minus geometric centre: mean {off.mean():+.2f}, "
              f"SD {off.std(ddof=1):.2f}, range [{off.min():+d}, {off.max():+d}]")
        print(f"\n>>> Section 2.2: the geometric middle slice falls OUTSIDE the")
        print(f">>> annotated ACL region in {pct_outside:.1f} % of volumes "
              f"({int((~inside).sum())} of {len(inside)}).")
        if args.limit > 0:
            print(">>> WARNING: computed on a subset (--limit). Re-run without")
            print(">>> --limit before quoting this number in the manuscript.")
        print("    In those cases the input slice cannot contain the ligament at")
        print("    all, whatever the architecture.")
        if pct_outside > 20:
            print("\n  *** slice_mode='central' discards the annotated region in a")
            print("  *** large share of cases. Run --slice-mode roi as well; the")
            print("  *** difference may exceed the difference between")
            print("  *** architectures, which would make it the headline result")
            print("  *** rather than a preprocessing footnote.")
        elif pct_outside > 5:
            print("\n  Mostly inside, but a non-trivial minority is not. Report")
            print("  the percentage and run both slice modes.")
        else:
            print("\n  OK: the middle slice lies inside the annotated region for")
            print("  nearly every volume; slice_mode='central' is defensible.")

    # ---- previews --------------------------------------------------------- #
    if args.save_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out = Path(args.save_png)
        out.mkdir(parents=True, exist_ok=True)
        n_png = min(max(args.preview, 8), len(frame))
        for i in range(n_png):
            row = frame.iloc[i]
            try:
                vol = load_volume(row["path"])
            except Exception:                          # noqa: BLE001
                continue
            ax = slice_axis(vol.shape)
            img = np.take(vol, vol.shape[ax] // 2, axis=ax)
            plt.figure(figsize=(3, 3))
            plt.imshow(img, cmap="gray")
            plt.title(CLASS_LABELS.get(int(row["label"]), "?"), fontsize=8)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(out / f"{Path(row['volumeFilename']).stem}.png", dpi=110)
            plt.close()
        print(f"\n{n_png} preview images written to {out}")
        print("LOOK AT THEM. A sagittal knee slice shows the femur above, the")
        print("tibia below and the patella at the front. If it does not, the")
        print("axis order is wrong and every number in the paper is meaningless.")

    _rule("summary of what to paste into the manuscript")
    print(f"Section 2.1: {total} volumes, {n_exams} examinations; "
          + ", ".join(f"{CLASS_LABELS[int(l)]} {n} ({100.0 * n / total:.1f} %)"
                      for l, n in counts.items()))
    if inside_flags:
        pct_outside = 100.0 * (1.0 - np.array(inside_flags).mean())
        print(f"Section 2.2: middle slice outside the annotated region in "
              f"{pct_outside:.1f} % of volumes")
    print("Section 2.5: " + "; ".join(
        f"{part} {len(split[part])} volumes ({100.0 * len(split[part]) / total:.0f} %)"
        for part in ("train", "val", "test")))
    print(f"             class order in the tables: {', '.join(CLASS_NAMES)}")


if __name__ == "__main__":
    main()
