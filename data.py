"""KneeMRI dataset: slice extraction, augmentation, and the fixed partition.

Dataset: Stajduhar et al. (2017), sagittal PD-weighted knee MRI volumes
labelled 0 = healthy, 1 = partially injured, 2 = completely ruptured.
Volumes are pickled numpy arrays (*.pck) with per-volume ROI annotation in
metadata.csv. Class counts are read from the data, not hard-coded here: run
inspect_data.py to get the numbers for Section 2.1.

Volume axis order is (slice height, slice width, number of slices) -- the
slice axis is the LAST one. See slice_axis().

Input representation (Section 2.2): ONE slice per volume, single channel,
128 x 128, identical for every architecture in the comparison.

Partitioning (Section 2.5): the data is divided ONCE into train / val / test
at 70 / 10 / 20, stratified by class and grouped by examination, and that
partition is held fixed for every architecture and every run. The five runs
per architecture differ only in random initialisation, batch ordering and
augmentation sampling -- see make_split(). Cross-validation is available via
make_cv_folds() as the confirmation protocol described in Section 4; it is
not the protocol behind the reported results.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# one definition of the class order, shared with the metric code
from utils import CLASS_NAMES, N_CLASSES

IMG_SIZE = 128


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #
def read_metadata(root: str | Path) -> pd.DataFrame:
    """Load metadata.csv and add the columns the rest of the code uses.

    Columns as distributed: examId, seriesNo, aclDiagnosis, kneeLR, roiX,
    roiY, roiZ, roiHeight, roiWidth, roiDepth. Note that there is no
    volumeFilename column -- the file name is built from examId and seriesNo
    as "{examId}-{seriesNo}.pck". Older descriptions of this dataset list a
    volumeFilename column, so both layouts are accepted.

    Adds:
        label -- aclDiagnosis as int (0 healthy, 1 partial, 2 complete)
        group -- examId; several series can belong to one examination, and
                 they must never be split across partitions
        uid   -- stable per-volume key, used by SliceStore
        path  -- absolute path to the volume file
    """
    root = Path(root)
    meta_path = root / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found under {root}")

    df = pd.read_csv(meta_path)
    df.columns = [c.strip() for c in df.columns]

    if "aclDiagnosis" not in df.columns:
        raise ValueError(
            f"metadata.csv must contain 'aclDiagnosis'; found {list(df.columns)}"
        )
    df["label"] = df["aclDiagnosis"].astype(int)
    if not set(df["label"].unique()) <= {0, 1, 2}:
        raise ValueError(f"unexpected labels: {sorted(df['label'].unique())}")

    # file name: use the column if present, otherwise build it
    if "volumeFilename" in df.columns:
        names = df["volumeFilename"].astype(str)
    else:
        series_col = next((c for c in ("seriesNo", "serNum", "seriesNum")
                           if c in df.columns), None)
        if series_col is None or "examId" not in df.columns:
            raise ValueError(
                "cannot determine volume file names: need either "
                "'volumeFilename', or 'examId' together with 'seriesNo'; "
                f"found {list(df.columns)}"
            )
        names = df["examId"].astype(str) + "-" + df[series_col].astype(str) + ".pck"
    df["volumeFilename"] = names

    # one examination can contribute several series -> group key for splitting
    df["group"] = (df["examId"].astype(str) if "examId" in df.columns
                   else df["volumeFilename"].astype(str))
    df["uid"] = names

    # Locate the sub-directory that actually holds the volumes. This Kaggle
    # repack ships fewer volumes than metadata.csv lists (the original release
    # has 917), so require only that SOME expected files are present in a
    # candidate directory -- the rows whose file is absent are dropped below.
    for sub in ("volumetric_data", "volumes", ""):
        cand = names.apply(lambda f: str(root / sub / f) if sub else str(root / f))
        if cand.apply(lambda p: Path(p).exists()).any():
            df["path"] = cand
            break
    else:
        probe = str(root / "volumetric_data" / names.iloc[0])
        raise FileNotFoundError(
            f"volume files not found; looked under {root}/volumetric_data, "
            f"{root}/volumes and {root} itself. First expected file: {probe}"
        )

    # Drop volumes listed in metadata.csv but absent from this copy. The number
    # dropped is the Section 2.1 exclusion criterion: state in the manuscript
    # that N of the 917 original volumes were unavailable in this distribution
    # and were excluded, leaving the count reported by inspect_data.py.
    present = df["path"].apply(lambda p: Path(p).exists())
    n_missing = int((~present).sum())
    if n_missing:
        print(f"note: {n_missing} of {len(df)} volumes listed in metadata.csv "
              f"are absent from this copy and were dropped "
              f"({int(present.sum())} remain; the published release has 917).")
        df = df[present].reset_index(drop=True)

    if df["uid"].duplicated().any():
        dupes = df.loc[df["uid"].duplicated(), "uid"].unique()[:3]
        raise ValueError(f"duplicate volume identifiers in metadata.csv: {list(dupes)}")

    n_dup = int(len(df) - df["group"].nunique())
    if n_dup:
        print(f"note: {n_dup} volume(s) share an examId with another volume; "
              f"the partition keeps each examination entirely within one part")
    return df.reset_index(drop=True)


def load_volume(path: str | Path) -> np.ndarray:
    """Return a volume as a float32 3D array, axes unchanged from the file.

    Do not assume an axis order here: use slice_axis() to locate the slice
    axis instead.
    """
    path = Path(path)
    if path.suffix == ".pck":
        with open(path, "rb") as fh:
            vol = pickle.load(fh, encoding="latin1")
    elif path.suffix == ".npy":
        vol = np.load(path)
    else:
        raise ValueError(f"unsupported volume format: {path.suffix}")

    vol = np.asarray(vol, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"expected 3D volume, got shape {vol.shape} for {path}")
    return vol


# --------------------------------------------------------------------------- #
# preprocessing (Section 2.2)
# --------------------------------------------------------------------------- #
def slice_axis(shape) -> int:
    """Index of the axis holding the slices.

    Verified against the dataset documentation: volumes range from
    290 x 300 x 21 to 320 x 320 x 60 with a median of 320 x 320 x 32, where
    the axes are (slice height, slice width, number of slices). The slice
    axis is therefore the LAST one, not the first, and it is unambiguously
    the short one.

    It is still inferred rather than hard-coded: indexing the wrong axis
    would yield a non-anatomical cross-section, and that error is invisible
    in the metrics. Confirm on the actual files with inspect_data.py.
    """
    candidates = [i for i, s in enumerate(shape) if 10 <= s <= 80]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        raise ValueError(
            f"no axis of shape {tuple(shape)} has a plausible slice count "
            f"(10-80); check the volume format with inspect_data.py"
        )
    # Several plausible axes: fall back to the shortest, but say so.
    import warnings
    warnings.warn(
        f"ambiguous slice axis for shape {tuple(shape)}; using the shortest "
        f"axis {int(np.argmin(shape))}",
        RuntimeWarning,
        stacklevel=2,
    )
    return int(np.argmin(shape))


def central_slice(vol: np.ndarray) -> np.ndarray:
    """Geometric middle slice along the inferred slice axis.

    NOTE: this is the geometric centre of the volume, not the centre of the
    annotated ACL region. metadata.csv provides roiZ and roiDepth; if
    inspect_data.py shows that the annotated region is systematically offset
    from the middle slice, use slice_mode="roi" instead and record the choice
    in Section 2.2 of the manuscript.
    """
    ax = slice_axis(vol.shape)
    return np.take(vol, vol.shape[ax] // 2, axis=ax)


def roi_centre_slice(vol: np.ndarray, roi_z: float, roi_depth: float) -> np.ndarray:
    """Slice at the centre of the annotated ROI along the slice axis."""
    ax = slice_axis(vol.shape)
    idx = int(np.clip(round(roi_z + roi_depth / 2), 0, vol.shape[ax] - 1))
    return np.take(vol, idx, axis=ax)


def select_slice(vol: np.ndarray, slice_mode: str,
                 roi_z: float | None = None,
                 roi_depth: float | None = None) -> np.ndarray:
    if slice_mode == "roi":
        if roi_z is None or roi_depth is None:
            raise ValueError("slice_mode='roi' needs roiZ and roiDepth")
        return roi_centre_slice(vol, float(roi_z), float(roi_depth))
    if slice_mode == "central":
        return central_slice(vol)
    raise ValueError(f"slice_mode must be 'central' or 'roi', got {slice_mode!r}")


INPUT_MODES = ("A_mid", "B_roimid", "C_roicrop")


def roi_mid_index(roi_z: int, roi_depth: int, n_slices: int) -> int:
    return int(np.clip(int(roi_z) + int(roi_depth) // 2, 0, n_slices - 1))


def roi_square(roi_x: int, roi_y: int, roi_w: int, roi_h: int, height: int, width: int,
               margin: float) -> Tuple[int, int, int]:
    side = int(round(max(roi_w, roi_h) * (1.0 + margin)))
    side = max(1, min(side, height, width))
    cx = roi_x + roi_w / 2.0
    cy = roi_y + roi_h / 2.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x0 = min(max(x0, 0), width - side)
    y0 = min(max(y0, 0), height - side)
    return y0, x0, side


def extract_input(vol: np.ndarray, row, input_mode: str, roi_margin: float = 0.5) -> np.ndarray:
    ax = slice_axis(vol.shape)
    if input_mode == "A_mid":
        return normalise(np.take(vol, vol.shape[ax] // 2, axis=ax))
    idx = roi_mid_index(row.roiZ, row.roiDepth, vol.shape[ax])
    img = np.take(vol, idx, axis=ax)
    if input_mode == "B_roimid":
        return normalise(img)
    if input_mode == "C_roicrop":
        y0, x0, side = roi_square(int(row.roiX), int(row.roiY), int(row.roiWidth),
                                  int(row.roiHeight), img.shape[0], img.shape[1], roi_margin)
        return normalise(img[y0:y0 + side, x0:x0 + side])
    raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")


def build_input_store(frame: pd.DataFrame, input_mode: str, img_size: int = IMG_SIZE,
                      roi_margin: float = 0.5, cache_dir: str | Path | None = None,
                      verbose: bool = True) -> "SliceStore":
    cache = None
    if cache_dir is not None:
        tag = f"{input_mode}_{img_size}" + (f"_m{roi_margin:g}" if input_mode == "C_roicrop" else "")
        cache = Path(cache_dir) / f"{tag}.pt"
        if cache.exists():
            tensors = torch.load(cache, weights_only=True)
            if set(frame["uid"]) <= set(tensors):
                store = SliceStore.__new__(SliceStore)
                store.slice_mode = input_mode
                store.img_size = img_size
                store.tensors = {u: tensors[u] for u in frame["uid"]}
                return store
    store = SliceStore.__new__(SliceStore)
    store.slice_mode = input_mode
    store.img_size = img_size
    store.tensors = {}
    n = len(frame)
    for i, row in enumerate(frame.itertuples(index=False)):
        img = extract_input(load_volume(row.path), row, input_mode, roi_margin)
        store.tensors[row.uid] = resize(
            torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).unsqueeze(0), img_size)
        if verbose and ((i + 1) % 200 == 0 or i + 1 == n):
            print(f"  {input_mode}: preprocessed {i + 1}/{n} volumes", flush=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(store.tensors, cache)
    return store


def normalise(img: np.ndarray) -> np.ndarray:
    """Per-slice z-score. Intensity units are not comparable across exams,
    so normalisation must be per-slice rather than dataset-wide."""
    mean, std = float(img.mean()), float(img.std())
    return (img - mean) / (std + 1e-8)


def resize(img: torch.Tensor, size: int = IMG_SIZE) -> torch.Tensor:
    """Bilinear resize of a (1, H, W) tensor to (1, size, size)."""
    return F.interpolate(
        img.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


# --------------------------------------------------------------------------- #
# in-memory slice store
# --------------------------------------------------------------------------- #
class SliceStore:
    """Load, slice, normalise and resize every volume exactly once.

    The deterministic half of the pipeline does not depend on the model, the
    run or the partition, so with a fixed partition it can be done once for
    the whole study instead of 30 times (six architectures x five runs). The
    whole dataset is about 60 MB at 128 x 128 float32, so it stays in memory
    and no volume is read from disk during training.
    """

    def __init__(self, frame: pd.DataFrame, slice_mode: str = "central",
                 img_size: int = IMG_SIZE, verbose: bool = True) -> None:
        if slice_mode not in ("central", "roi"):
            raise ValueError(
                f"slice_mode must be 'central' or 'roi', got {slice_mode!r}")
        if slice_mode == "roi" and not {"roiZ", "roiDepth"} <= set(frame.columns):
            raise ValueError(
                "slice_mode='roi' requires roiZ and roiDepth in metadata.csv")

        self.slice_mode = slice_mode
        self.img_size = img_size
        self.tensors: Dict[str, torch.Tensor] = {}

        n = len(frame)
        for i, row in enumerate(frame.itertuples(index=False)):
            vol = load_volume(row.path)
            raw = select_slice(
                vol, slice_mode,
                getattr(row, "roiZ", None), getattr(row, "roiDepth", None),
            )
            img = normalise(raw)
            self.tensors[row.uid] = resize(
                torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0), img_size
            )
            if verbose and ((i + 1) % 200 == 0 or i + 1 == n):
                print(f"  preprocessed {i + 1}/{n} volumes", flush=True)

    def __len__(self) -> int:
        return len(self.tensors)

    def get(self, uid: str) -> torch.Tensor:
        return self.tensors[uid]


# --------------------------------------------------------------------------- #
# augmentation (Section 2.3)
# --------------------------------------------------------------------------- #
@dataclass
class AugConfig:
    """Mild geometric and intensity augmentation.

    No horizontal flip: in the sagittal plane a horizontal flip reverses the
    anterior-posterior axis, which is anatomically invalid (the ACL would run
    in the opposite direction). Left and right knees differ along the slice
    axis, not in plane, so flipping does not map one to the other either.
    No vertical flip, for the same reason with respect to the
    superior-inferior axis.
    """

    rotate_deg: float = 10.0
    translate_frac: float = 0.05
    scale_range: Tuple[float, float] = (0.9, 1.1)
    intensity_scale: float = 0.10   # multiplicative contrast jitter
    intensity_shift: float = 0.10   # additive brightness jitter
    noise_std: float = 0.02
    erase_prob: float = 0.25
    erase_frac: float = 0.10        # side length of erased square, as fraction


def _affine(img: torch.Tensor, cfg: AugConfig, rng: np.random.Generator) -> torch.Tensor:
    """Random rotation + translation + isotropic scale via ONE sampling grid.

    Composing the three transformations into a single grid means the image is
    interpolated once rather than three times, which matters at 128 x 128.
    Translation is expressed in normalised grid units, where the full image
    side spans 2.0 -- hence the factor of two on translate_frac.
    """
    angle = np.deg2rad(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    scale = rng.uniform(*cfg.scale_range)
    tx = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * 2.0
    ty = rng.uniform(-cfg.translate_frac, cfg.translate_frac) * 2.0

    cos, sin = np.cos(angle) / scale, np.sin(angle) / scale
    theta = torch.tensor(
        [[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32
    ).unsqueeze(0)

    grid = F.affine_grid(theta, [1, *img.shape], align_corners=False)
    out = F.grid_sample(
        img.unsqueeze(0), grid, mode="bilinear",
        padding_mode="zeros", align_corners=False,
    )
    return out.squeeze(0)


def augment(img: torch.Tensor, cfg: AugConfig, rng: np.random.Generator) -> torch.Tensor:
    img = _affine(img, cfg, rng)

    img = img * (1.0 + rng.uniform(-cfg.intensity_scale, cfg.intensity_scale))
    img = img + rng.uniform(-cfg.intensity_shift, cfg.intensity_shift)

    if cfg.noise_std > 0:
        img = img + torch.from_numpy(
            rng.normal(0.0, cfg.noise_std, size=tuple(img.shape)).astype(np.float32)
        )

    if cfg.erase_prob > 0 and rng.random() < cfg.erase_prob:
        h, w = int(img.shape[-2]), int(img.shape[-1])
        side = max(1, int(round(cfg.erase_frac * w)))
        side = min(side, h, w)
        # rng.integers is exclusive on the upper bound, so +1 keeps the last
        # legal offset reachable and avoids an empty range when side == w
        y = int(rng.integers(0, h - side + 1))
        x = int(rng.integers(0, w - side + 1))
        # zero is the per-slice mean after z-scoring, so this erases to mean
        img[:, y:y + side, x:x + side] = 0.0

    return img


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class KneeMRISliceDataset(Dataset):
    """One slice per volume, resized to 128 x 128, single channel.

    Deterministic preprocessing is done by SliceStore; this class only
    indexes into it and applies the random augmentation of Section 2.3 to
    training samples.
    """

    def __init__(self, frame: pd.DataFrame, store: SliceStore, train: bool,
                 aug: AugConfig | None = None) -> None:
        self.frame = frame.reset_index(drop=True)
        self.store = store
        self.train = train
        self.aug = aug or AugConfig()
        self.uids = self.frame["uid"].tolist()
        self._labels = self.frame["label"].to_numpy().astype(int)

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def labels(self) -> np.ndarray:
        return self._labels

    def __getitem__(self, idx: int):
        img = self.store.get(self.uids[idx]).clone()
        if self.train:
            # Draw the augmentation seed from the global torch RNG, which
            # set_seed() fixes per run: augmentation is then reproducible and
            # differs between the five runs, as Section 2.5 requires.
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            img = augment(img, self.aug, rng)
        return img, int(self._labels[idx])


# --------------------------------------------------------------------------- #
# partitioning (Section 2.5)
# --------------------------------------------------------------------------- #
def _check_disjoint(split: Dict[str, pd.DataFrame], where: str = "split") -> None:
    """Fail loudly rather than reporting inflated metrics."""
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        shared = set(split[a]["group"]) & set(split[b]["group"])
        if shared:
            raise AssertionError(
                f"{where}: {len(shared)} examId(s) appear in both {a} and {b}, "
                f"e.g. {sorted(shared)[:3]}"
            )


def _pick_balanced_fold(splitter, frame: pd.DataFrame, labels: np.ndarray,
                        groups: np.ndarray, target_frac: float
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Choose the candidate fold whose class proportions best match the whole.

    StratifiedGroupKFold is a greedy approximation: when the grouping
    constraint binds, its individual folds can depart noticeably from the
    overall class distribution, and simply taking the first one produced a
    validation partition of 85 % healthy against 75 % overall on this data.
    Since only one fold is actually needed, all candidates are generated and
    the closest to the overall distribution is kept.

    The choice depends on the labels alone, never on a model or on any
    prediction, and it is made once before training begins. It is what
    "stratified" in Section 2.5 is meant to deliver; taking the first fold
    would leave the claim only approximately true.

    Candidates are ranked by the largest RELATIVE departure of any class
    proportion from its overall value, then by total variation distance, then
    by how close the fold is to its target size, then by fold index -- so the
    result is deterministic for a given seed. The relative criterion is the
    one that matters here: an absolute error of one percentage point is
    negligible for the healthy class and a fifth of the completely ruptured
    class, and it is the small class whose per-class F1 and AUC the error
    would distort.
    """
    n = len(frame)
    overall = np.bincount(labels, minlength=N_CLASSES) / n
    present = overall > 0
    best = None
    for idx, (keep_idx, held_idx) in enumerate(splitter.split(frame, labels, groups)):
        if len(held_idx) == 0:
            continue
        held = labels[held_idx]
        proportions = np.bincount(held, minlength=N_CLASSES) / len(held_idx)
        # a class missing from the fold scores 1.0 here, which rules it out:
        # equation (8) would be undefined on such a partition
        relative = np.abs(proportions[present] - overall[present]) / overall[present]
        tv_distance = 0.5 * float(np.abs(proportions - overall).sum())
        size_error = abs(len(held_idx) / (target_frac * n) - 1.0)
        score = (round(float(relative.max()), 6), round(tv_distance, 6),
                 round(size_error, 6), idx)
        if best is None or score < best[0]:
            best = (score, keep_idx, held_idx)
    if best is None:
        raise RuntimeError("the splitter produced no usable fold")
    return best[1], best[2]


def make_split(frame: pd.DataFrame, test_frac: float = 0.20,
               val_frac: float = 0.10, seed: int = 0) -> Dict[str, pd.DataFrame]:
    """The single fixed 70 / 10 / 20 partition used for every reported result.

    Stratified: class proportions are preserved in each of the three parts,
    which matters because the smallest class is a few per cent of the data.

    Group-aware: one examination can appear as several series (same examId,
    different seriesNo). Placing two such series on opposite sides of the
    train-test boundary would let a model be evaluated on a knee it had
    already seen, so grouping is by examId rather than by row.

    Fixed: this function is called once, with a seed that does not depend on
    the run seed, so all six architectures and all five runs see exactly the
    same partition. The standard deviations in Tables 3 and 4 therefore
    measure sensitivity to initialisation, not to the choice of partition --
    which is what Section 2.5 claims and Section 4 lists as a limitation.
    """
    if not 0 < test_frac < 1 or not 0 < val_frac < 1 or test_frac + val_frac >= 1:
        raise ValueError(f"invalid fractions: test={test_frac}, val={val_frac}")

    labels = frame["label"].to_numpy()
    groups = frame["group"].to_numpy()

    # 1 / 0.20 = 5 outer parts -> hold out one of them as the test partition
    outer_splits = int(round(1.0 / test_frac))
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True,
                                 random_state=seed)
    dev_idx, test_idx = _pick_balanced_fold(outer, frame, labels, groups, test_frac)
    dev = frame.iloc[dev_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)

    # val is 10 % of the whole, i.e. 0.10 / 0.80 = 1/8 of what remains
    inner_splits = int(round((1.0 - test_frac) / val_frac))
    inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True,
                                 random_state=seed)
    train_idx, val_idx = _pick_balanced_fold(
        inner, dev, dev["label"].to_numpy(), dev["group"].to_numpy(),
        val_frac / (1.0 - test_frac),
    )

    split = {
        "train": dev.iloc[train_idx].reset_index(drop=True),
        "val": dev.iloc[val_idx].reset_index(drop=True),
        "test": test,
    }
    _check_disjoint(split, "fixed partition")
    return split


def make_cv_folds(frame: pd.DataFrame, n_folds: int = 5, val_frac: float = 0.125,
                  seed: int = 0) -> List[Dict[str, pd.DataFrame]]:
    """Stratified, group-aware k-fold cross-validation.

    NOT the protocol behind the reported results. Section 2.5 uses a fixed
    partition so that the figures stay comparable with our earlier study on
    this data; cross-validation is kept here because Section 4 names it as
    the way to confirm the ordering under a different partitioning scheme,
    and running it changes what the standard deviation means (variation
    across partitions as well as across initialisations). Select it with
    "python main.py --protocol cv".
    """
    labels = frame["label"].to_numpy()
    groups = frame["group"].to_numpy()

    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    inner_splits = max(2, int(round(1.0 / val_frac)))

    folds: List[Dict[str, pd.DataFrame]] = []
    for fold, (dev_idx, test_idx) in enumerate(outer.split(frame, labels, groups)):
        dev = frame.iloc[dev_idx].reset_index(drop=True)
        inner = StratifiedGroupKFold(
            n_splits=inner_splits, shuffle=True, random_state=seed + fold
        )
        train_idx, val_idx = _pick_balanced_fold(
            inner, dev, dev["label"].to_numpy(), dev["group"].to_numpy(), val_frac
        )
        split = {
            "fold": fold,
            "train": dev.iloc[train_idx].reset_index(drop=True),
            "val": dev.iloc[val_idx].reset_index(drop=True),
            "test": frame.iloc[test_idx].reset_index(drop=True),
        }
        _check_disjoint(split, f"cv fold {fold}")
        folds.append(split)
    return folds


def describe_split(split: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, int]]:
    """Per-partition sizes and class counts, for Section 2.5 of the paper."""
    out: Dict[str, Dict[str, int]] = {}
    total = sum(len(split[p]) for p in ("train", "val", "test"))
    for part in ("train", "val", "test"):
        frame = split[part]
        counts = np.bincount(frame["label"].to_numpy().astype(int),
                             minlength=N_CLASSES)
        out[part] = {
            "volumes": int(len(frame)),
            "examinations": int(frame["group"].nunique()),
            "percent": round(100.0 * len(frame) / total, 1) if total else 0.0,
            **{name: int(c) for name, c in zip(CLASS_NAMES, counts)},
        }
    return out


# --------------------------------------------------------------------------- #
# class imbalance (Section 2.5) -- training side only
# --------------------------------------------------------------------------- #
def class_weights(labels: Sequence[int], n_classes: int = N_CLASSES) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    counts = np.bincount(np.asarray(labels).astype(int), minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def build_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    """Draw training batches with class-balanced probability.

    Training only -- the test distribution is never rebalanced, since metrics
    on a rebalanced test set would not describe clinical performance.
    """
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(float)
    counts[counts == 0] = 1.0
    per_sample = (1.0 / counts)[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(per_sample, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def build_loaders(
    split: Dict[str, pd.DataFrame],
    store: SliceStore,
    batch_size: int = 32,
    num_workers: int = 0,
    aug: AugConfig | None = None,
    balanced_sampler: bool = True,
    train_augment: bool = True,
) -> Dict[str, DataLoader]:
    from utils import worker_init_fn

    train_ds = KneeMRISliceDataset(split["train"], store, train=train_augment, aug=aug)
    val_ds = KneeMRISliceDataset(split["val"], store, train=False)
    test_ds = KneeMRISliceDataset(split["test"], store, train=False)

    sampler = build_sampler(train_ds.labels) if balanced_sampler else None
    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    if num_workers > 0:
        common.update(worker_init_fn=worker_init_fn, persistent_workers=True)

    return {
        "train": DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                            shuffle=sampler is None, drop_last=False, **common),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common),
    }