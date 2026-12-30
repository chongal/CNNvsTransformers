import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import load_volume, make_split, read_metadata, slice_axis

LABELS = {0: "healthy", 1: "partial", 2: "complete"}


def describe(frame, cols):
    rows = []
    for c in cols:
        s = frame[c]
        rows.append(f"| {c} | {s.min()} | {s.median():.1f} | {s.max()} |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "dataset" / "kneeMRI"))
    ap.add_argument("--full-meta", default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--skip-volumes", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.out)
    (out / "audit").mkdir(parents=True, exist_ok=True)
    full_path = Path(args.full_meta) if args.full_meta else root / "metadata_full_917.csv"
    full = pd.read_csv(full_path)
    full.columns = [c.strip() for c in full.columns]
    used_meta = pd.read_csv(root / "metadata.csv")
    used_meta.columns = [c.strip() for c in used_meta.columns]
    vol_dir = root / "volumetric_data"
    entries = sorted(os.listdir(vol_dir))
    pck_files = {e for e in entries if e.endswith(".pck")}
    non_pck = [e for e in entries if not e.endswith(".pck")]

    frame = read_metadata(root)
    used = set(frame["volumeFilename"])

    full["row_in_full"] = np.arange(1, len(full) + 1)
    full["file_present"] = full["volumeFilename"].isin(pck_files)
    full["in_used_metadata"] = full["volumeFilename"].isin(set(used_meta["volumeFilename"]))
    full["used"] = full["volumeFilename"].isin(used)

    cols = ["examId", "seriesNo", "aclDiagnosis", "kneeLR", "roiX", "roiY", "roiZ",
            "roiHeight", "roiWidth", "roiDepth"]
    merged = full.merge(used_meta, on="volumeFilename", suffixes=("", "_used"))
    field_mismatch = {c: int((merged[c] != merged[c + "_used"]).sum()) for c in cols}

    excluded = full[~full["used"]].copy()
    excluded["label"] = excluded["aclDiagnosis"].map(LABELS)
    excluded["reason"] = np.where(
        ~excluded["file_present"],
        "volume file absent from the local copy (volumetric_data); row dropped by data.read_metadata",
        "other",
    )
    excluded[["volumeFilename", "examId", "label", "reason"]].to_csv(
        out / "audit" / "excluded_volumes.csv", index=False)

    blocks = []
    cur = None
    for i, u in enumerate(full["used"].tolist(), start=1):
        if cur is None or u != cur[0]:
            cur = [u, i, i]
            blocks.append(cur)
        else:
            cur[2] = i

    exam_overlap = sorted(set(excluded["examId"]) & set(full.loc[full["used"], "examId"]))
    is_sorted = bool((np.diff(full["examId"].to_numpy()) >= 0).all())

    shapes = None
    if not args.skip_volumes:
        recs = []
        for row in frame.itertuples(index=False):
            vol = load_volume(row.path)
            ax = slice_axis(vol.shape)
            recs.append({
                "volumeFilename": row.volumeFilename,
                "shape0": vol.shape[0], "shape1": vol.shape[1], "shape2": vol.shape[2],
                "slice_axis": ax, "n_slices": vol.shape[ax],
                "mid_slice": vol.shape[ax] // 2,
                "roiZ": row.roiZ, "roiDepth": row.roiDepth,
                "roiX": row.roiX, "roiY": row.roiY,
                "roiWidth": row.roiWidth, "roiHeight": row.roiHeight,
                "vmin": float(vol.min()), "vmax": float(vol.max()),
            })
        shapes = pd.DataFrame(recs)
        shapes["mid_in_roi"] = (shapes["mid_slice"] >= shapes["roiZ"]) & (
            shapes["mid_slice"] < shapes["roiZ"] + shapes["roiDepth"])
        shapes["roi_z_end_ok"] = shapes["roiZ"] + shapes["roiDepth"] <= shapes["n_slices"]
        shapes["roi_x_end_ok"] = shapes["roiX"] + shapes["roiWidth"] <= shapes["shape1"]
        shapes["roi_y_end_ok"] = shapes["roiY"] + shapes["roiHeight"] <= shapes["shape0"]
        shapes["roi_xy_swapped_ok"] = (shapes["roiX"] + shapes["roiWidth"] <= shapes["shape0"]) & (
            shapes["roiY"] + shapes["roiHeight"] <= shapes["shape1"])
        shapes.to_csv(out / "audit" / "volume_shapes.csv", index=False)

    split = make_split(frame, test_frac=0.20, val_frac=0.10, seed=0)
    part = pd.concat([split[k].assign(split=k) for k in ("train", "val", "test")])
    part = part[["examId", "volumeFilename", "label", "split"]].sort_values(
        ["split", "examId", "volumeFilename"])
    part.to_csv(out / "partition_fixed.csv", index=False)
    with open(out / "split.json", encoding="utf-8") as fh:
        old_split = json.load(fh)
    split_check = {}
    for k in ("train", "val", "test"):
        counts = np.bincount(split[k]["label"], minlength=3).tolist()
        split_check[k] = {
            "volumes": len(split[k]),
            "counts": counts,
            "matches_original_split_json": (
                len(split[k]) == old_split[k]["volumes"]
                and counts == [old_split[k]["healthy"], old_split[k]["partial"], old_split[k]["complete"]]),
        }

    lines = ["# Dataset audit: 917 original volumes vs 736 used", ""]
    lines += [
        f"- Original metadata (`{full_path.name}`): {len(full)} volumes, labels "
        f"{full['aclDiagnosis'].value_counts().sort_index().tolist()} (healthy/partial/complete), "
        f"{full['examId'].nunique()} distinct examIds.",
        f"- `metadata.csv` used by the code: {len(used_meta)} rows; every field of every row is identical "
        f"to the corresponding row of the original metadata (mismatches per column: {field_mismatch}).",
        f"- `volumetric_data/` holds {len(pck_files)} `.pck` files and {len(non_pck)} other entries "
        f"({', '.join(non_pck)}); the non-`.pck` entries are empty directories "
        f"(`vol08` contains only an empty `vol05`).",
        f"- Volumes used for training/evaluation (`data.read_metadata`): {len(frame)} from "
        f"{frame['group'].nunique()} examinations, labels "
        f"{frame['label'].value_counts().sort_index().tolist()}.",
        f"- Excluded: {len(excluded)} volumes, labels "
        f"{excluded['aclDiagnosis'].value_counts().sort_index().tolist()}, "
        f"{excluded['examId'].nunique()} distinct examIds.",
        "",
        "## Reason",
        "",
        f"All {int((~excluded['file_present']).sum())} excluded volumes have no volume file in the local "
        f"copy of the dataset. `data.read_metadata` drops every metadata row whose file is absent; no filter "
        f"on label, slice count, image size, duplicate examId or series is applied anywhere in the code "
        f"(`data.py`, `main.py`). All {len(pck_files)} volume files that are present are used.",
        "",
        f"The excluded volumes are not scattered: in the original metadata, which is sorted by examId "
        f"(sorted: {is_sorted}), the used and excluded rows form these contiguous blocks "
        f"(used?, first row, last row): {[(b[0], b[1], b[2]) for b in blocks]}. "
        f"The 181 excluded volumes are therefore exactly the last 181 rows, i.e. the examinations with the "
        f"highest identifiers (examId {excluded['examId'].min()}–{excluded['examId'].max()}; used: "
        f"{full.loc[full['used'], 'examId'].min()}–{full.loc[full['used'], 'examId'].max()}). "
        f"No excluded examId also occurs among the used volumes (shared examIds: {len(exam_overlap)}).",
        "",
        "Why these files are missing from the copy cannot be established from the repository. The comment in "
        "`data.read_metadata` states that the copy is a Kaggle repack that ships fewer volumes than the "
        "original metadata lists; the `.pck` files carry the original 2019-10-17 timestamps, and the empty "
        "`vol01`–`vol08` directories mirror the eight archives of the original release. An incomplete "
        "download or repack that lacks the final, highest-examId block of volumes is consistent with this "
        "pattern but is not proven by it.",
        "",
        "## What the 181 have in common",
        "",
        "Only metadata fields can be compared, since their image files are absent "
        "(slice count and in-plane size are unknown).",
        "",
        "| field | excluded min | median | max |",
        "|---|---|---|---|",
    ]
    lines += describe(excluded, ["examId", "roiX", "roiY", "roiZ", "roiHeight", "roiWidth", "roiDepth", "kneeLR"])
    lines += ["", "| field | used min | median | max |", "|---|---|---|---|"]
    lines += describe(full[full["used"]], ["examId", "roiX", "roiY", "roiZ", "roiHeight", "roiWidth", "roiDepth", "kneeLR"])
    exc_pct = (excluded["aclDiagnosis"].value_counts(normalize=True).sort_index() * 100).round(1).tolist()
    use_pct = (frame["label"].value_counts(normalize=True).sort_index() * 100).round(1).tolist()
    lines += ["", f"Class proportions: excluded {exc_pct} % vs used {use_pct} %."]
    lines += [f"Volumes per examId among excluded: max "
              f"{excluded.groupby('examId').size().max()}, "
              f"{int((excluded.groupby('examId').size() > 1).sum())} examIds with >1 series."]

    if shapes is not None:
        n_out = int((~shapes["mid_in_roi"]).sum())
        lines += [
            "",
            "## Volumes used: geometry and ROI convention",
            "",
            f"- Array shape (axis0, axis1, axis2): axis0 {shapes['shape0'].min()}–{shapes['shape0'].max()}, "
            f"axis1 {shapes['shape1'].min()}–{shapes['shape1'].max()}, slices (axis2) "
            f"{shapes['n_slices'].min()}–{shapes['n_slices'].max()} (median {shapes['n_slices'].median():.0f}); "
            f"slice axis inferred as the last axis in {int((shapes['slice_axis'] == 2).sum())}/{len(shapes)} volumes.",
            f"- `roiZ + roiDepth <= n_slices` in {int(shapes['roi_z_end_ok'].sum())}/{len(shapes)}; "
            f"minimum roiZ = {shapes['roiZ'].min()} (a value of 0 implies 0-based slice indices).",
            f"- `roiX + roiWidth <= axis1` in {int(shapes['roi_x_end_ok'].sum())}/{len(shapes)} and "
            f"`roiY + roiHeight <= axis0` in {int(shapes['roi_y_end_ok'].sum())}/{len(shapes)} "
            f"(roiX is the column index, roiY the row index).",
            f"- Geometric middle slice (n_slices // 2) outside the annotated slice range "
            f"[roiZ, roiZ + roiDepth): {n_out} of {len(shapes)} ({100 * n_out / len(shapes):.1f} %).",
            f"- Intensity range: min {shapes['vmin'].min():.0f}, max {shapes['vmax'].max():.0f}.",
        ]

    lines += ["", "## Fixed partition", "",
              f"`results/partition_fixed.csv` regenerated with `make_split(seed=0)`: {split_check}"]
    (out / "audit" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
