# CNNs and transformers trained from scratch for three-class ACL grading on knee MRI

Code, configuration, partition files and per-run results for the revised manuscript
"A Comparative Analysis of CNNs and Transformers for Three-Class ACL Grading on Knee MRI".

Six backbones (DenseNet-121, RegNetY-400MF, ConvMixer-256/8, ViT-Tiny/8, PVTv2-B0, MobileViT-XS) plus
CCT-7/3×2 are trained from random initialisation on single 1 × 128 × 128 sagittal slices of the KneeMRI
cohort (Štajduhar et al., 2017) for healthy / partially injured / completely ruptured. Two pre-trained
references (DenseNet-121 with RadImageNet weights, ViT-Tiny with ImageNet weights) and two larger
from-scratch models (DenseNet-201, ViT-Small/8) are evaluated on the best input.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows; use .venv/bin/python elsewhere
```

Tested on Windows 11, Python 3.11, one NVIDIA RTX 4050 Laptop GPU (6 GB), CUDA 12.4, PyTorch 2.5.1, timm 1.0.28.

## Data

Download the KneeMRI dataset from its authors (Štajduhar et al., 2017) and place it as

```
dataset/kneeMRI/metadata.csv              the original metadata (917 rows)
dataset/kneeMRI/volumetric_data/*.pck     one pickled volume per row
```

`data.read_metadata` uses every row whose volume file is present. The copy used for the paper contained
736 of the 917 volumes; `results/audit/excluded_volumes.csv` lists the 181 that were absent and
`results/audit/summary.md` explains how they were identified. To reproduce the paper exactly, keep only
the volumes listed in `results/partition_fixed.csv`.

Pre-trained weights are downloaded on first use: RadImageNet DenseNet-121 from the Hugging Face mirror
`Lab-Rasool/RadImageNet` (`DenseNet121.pt`, MIT licence) into `weights/radimagenet/`, ViT-Tiny from timm
(`vit_tiny_patch16_224.augreg_in21k_ft_in1k`). Neither data nor weights are tracked in git.

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Lab-Rasool/RadImageNet','DenseNet121.pt',local_dir='weights/radimagenet')"
```

## Partitions

| File | Content |
|---|---|
| `results/partition_fixed.csv` | fixed grouped, stratified 70/10/20 split (examId, volumeFilename, label, split) |
| `results/cv_folds.csv` | 3 × 5-fold grouped, stratified CV with the inner 1/8 validation hold-out |
| `results/audit/excluded_volumes.csv` | the 181 volumes of the original release that were not available |

## Reproducing the results

Every training run writes `results/runs/<exp>/<model>/<input>/<seed_or_fold>/` with `config.json`
(hyperparameters, git commit, package versions), `history.csv`, `test_predictions*.csv`,
`val_predictions_*.csv` and `metrics.json`. The commit hashes in `config.json` refer to the
authors' working repository, whose history is not part of this release. A run is skipped if its `metrics.json` exists, so every
command below can be interrupted and restarted. Several copies of the same command can run at once;
they share the work through lock files.

| Step | Command | Output |
|---|---|---|
| Dataset audit, fixed partition | `python scripts/audit_dataset.py` | `results/audit/`, `results/partition_fixed.csv` |
| Majority and random baselines | `python scripts/majority_baseline.py` | `results/baselines/` |
| FLOPs and parameters (Table 1) | `python scripts/count_flops.py` | `results/model_complexity.csv` |
| Original protocol, re-run (Table 3) | `python experiment.py --phase orig` | `results/runs/orig/` |
| Re-scoring of the original runs | `python scripts/rescore_original.py` | `results/rescore/`, `results/tables/table3_*.csv` |
| PVTv2-B0 diagnosis | `python scripts/diagnose_pvt.py` | `results/diagnostics/pvt.md` |
| Overfit check (Fig. S1) | `python scripts/overfit_check.py` | `results/overfit/`, `results/figures/figS1_overfit.png` |
| Input examples (Fig. S2) | `python scripts/fig_inputs.py` | `results/figures/figS2_inputs.png` |
| Imbalance ablation | `python experiment.py --phase ablation` then `python scripts/select_configs.py imbalance` | `results/ablation/` |
| Original protocol without early stop | `python experiment.py --phase orig_noabort` | `results/runs/orig_noabort/` |
| Equal tuning budget | `python experiment.py --phase tune` then `python scripts/select_configs.py tuning` | `results/tuning/`, `configs/tuned/` |
| Main runs, inputs A/B/C (Table 4) | `python experiment.py --phase tuned` then `python scripts/select_configs.py input` | `results/runs/tuned/` |
| Repeated cross-validation (Table 6) | `python experiment.py --phase cv` | `results/runs/cv/`, `results/cv_folds.csv` |
| Pre-trained references (Table 7) | `python experiment.py --phase pretrained` | `results/runs/pretrained/` |
| Larger models | `python experiment.py --phase larger` | `results/runs/larger/` |
| Statistics | `python scripts/analyze.py` | `results/stats/` |
| Tables 4–7 and supplements | `python scripts/make_tables.py` | `results/tables/` |
| Figures 3–5 | `python scripts/make_figures.py` | `results/figures/` |
| Everything, in order | `bash scripts/pipeline.sh` | all of the above runs |

Unit tests for the metrics and the statistics: `python -m pytest tests`.

## Protocols

`configs/base.yaml` is the original shared protocol exactly as it was run for the submission
(class-weighted loss without the balanced sampler, checkpoint on validation weighted F1, and an automatic
stop at epoch 20 for runs whose training loss had not fallen below 0.9 × its first-epoch value).
`configs/revised.yaml` holds the revised settings (input representations, 300 epochs, final-checkpoint
rule, search space, cross-validation). `configs/tuned/<model>.yaml` is written by the tuning selection.
The legacy entry point `main.py` reproduces the submission's output tables.

## Licence

MIT, see `LICENSE`. The KneeMRI data are distributed by their authors under their own terms.
