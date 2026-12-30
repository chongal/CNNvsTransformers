# Dataset audit: 917 original volumes vs 736 used

- Original metadata (`metadata_full_917.csv`): 917 volumes, labels [690, 172, 55] (healthy/partial/complete), 909 distinct examIds.
- `metadata.csv` used by the code: 736 rows; every field of every row is identical to the corresponding row of the original metadata (mismatches per column: {'examId': 0, 'seriesNo': 0, 'aclDiagnosis': 0, 'kneeLR': 0, 'roiX': 0, 'roiY': 0, 'roiZ': 0, 'roiHeight': 0, 'roiWidth': 0, 'roiDepth': 0}).
- `volumetric_data/` holds 736 `.pck` files and 7 other entries (vol01, vol02, vol03, vol04, vol06, vol07, vol08); the non-`.pck` entries are empty directories (`vol08` contains only an empty `vol05`).
- Volumes used for training/evaluation (`data.read_metadata`): 736 from 728 examinations, labels [547, 144, 45].
- Excluded: 181 volumes, labels [143, 28, 10], 181 distinct examIds.

## Reason

All 181 excluded volumes have no volume file in the local copy of the dataset. `data.read_metadata` drops every metadata row whose file is absent; no filter on label, slice count, image size, duplicate examId or series is applied anywhere in the code (`data.py`, `main.py`). All 736 volume files that are present are used.

The excluded volumes are not scattered: in the original metadata, which is sorted by examId (sorted: True), the used and excluded rows form these contiguous blocks (used?, first row, last row): [(True, 1, 736), (False, 737, 917)]. The 181 excluded volumes are therefore exactly the last 181 rows, i.e. the examinations with the highest identifiers (examId 919803–1028670; used: 329637–919795). No excluded examId also occurs among the used volumes (shared examIds: 0).

Why these files are missing from the copy cannot be established from the repository. The comment in `data.read_metadata` states that the copy is a Kaggle repack that ships fewer volumes than the original metadata lists; the `.pck` files carry the original 2019-10-17 timestamps, and the empty `vol01`–`vol08` directories mirror the eight archives of the original release. An incomplete download or repack that lacks the final, highest-examId block of volumes is consistent with this pattern but is not proven by it.

## What the 181 have in common

Only metadata fields can be compared, since their image files are absent (slice count and in-plane size are unknown).

| field | excluded min | median | max |
|---|---|---|---|
| examId | 919803 | 980967.0 | 1028670 |
| roiX | 91 | 118.0 | 142 |
| roiY | 63 | 106.0 | 170 |
| roiZ | 11 | 15.0 | 18 |
| roiHeight | 62 | 95.0 | 123 |
| roiWidth | 67 | 92.0 | 136 |
| roiDepth | 2 | 3.0 | 6 |
| kneeLR | 0 | 1.0 | 1 |

| field | used min | median | max |
|---|---|---|---|
| examId | 329637 | 674840.5 | 919795 |
| roiX | 71 | 115.0 | 146 |
| roiY | 22 | 110.0 | 184 |
| roiZ | 9 | 14.0 | 22 |
| roiHeight | 65 | 91.0 | 124 |
| roiWidth | 61 | 90.0 | 128 |
| roiDepth | 2 | 3.0 | 6 |
| kneeLR | 0 | 1.0 | 1 |

Class proportions: excluded [79.0, 15.5, 5.5] % vs used [74.3, 19.6, 6.1] %.
Volumes per examId among excluded: max 1, 0 examIds with >1 series.

## Volumes used: geometry and ROI convention

- Array shape (axis0, axis1, axis2): axis0 21–45, axis1 290–320, slices (axis2) 21–45 (median 30); slice axis inferred as the last axis in 0/736 volumes.
- `roiZ + roiDepth <= n_slices` in 736/736; minimum roiZ = 9 (a value of 0 implies 0-based slice indices).
- `roiX + roiWidth <= axis1` in 736/736 and `roiY + roiHeight <= axis0` in 0/736 (roiX is the column index, roiY the row index).
- Geometric middle slice (n_slices // 2) outside the annotated slice range [roiZ, roiZ + roiDepth): 37 of 736 (5.0 %).
- Intensity range: min 0, max 4095.

## Fixed partition

`results/partition_fixed.csv` regenerated with `make_split(seed=0)`: {'train': {'volumes': 514, 'counts': [382, 101, 31], 'matches_original_split_json': True}, 'val': {'volumes': 74, 'counts': [55, 14, 5], 'matches_original_split_json': True}, 'test': {'volumes': 148, 'counts': [110, 29, 9], 'matches_original_split_json': True}}
