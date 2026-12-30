# GPU-hour estimate (RTX 4050 Laptop, measured s/epoch incl. validation, batch 32)

| model | s/epoch |
|---|---|
| densenet121 | 1.86 |
| regnety_004 | 1.07 |
| convmixer_256_8 | 2.54 |
| vit_tiny_p8 | 1.17 |
| pvt_v2_b0 | 0.95 |
| mobilevit_xs | 1.31 |
| vit_small_p8 | 2.53 |
| densenet201 | 2.93 |
| cct_7_3x2 | 3.50 |

| priority | phase | GPU hours |
|---|---|---|
| P0 | orig re-run (A, 30 runs; 4 models stop at epoch 20) | 0.7 |
| P0 | overfit check (7 models x 3 lr x 2000 steps on 64 images) | 0.7 |
| P0 | imbalance ablation (C, 7 models x 3 variants x 3 seeds, 100 ep) | 3.1 |
| P0 | original protocol without abort, A (4 models x 5 seeds, 100 ep) | 0.6 |
| P1 | tuning (C, 7 models x 12 trials, 300 ep) | 12.4 |
| P1 | tuned main runs (A/B/C, 7 models x 5 seeds, 300 ep) | 15.5 |
| P0 | repeated grouped CV (3x5 folds, 7 models, 300 ep) | 15.5 |
| P1 | pre-trained references (2 models x 5 seeds, 300 ep) | 1.3 |
| P1 | original protocol without abort, B and C (7 models x 5 seeds, 100 ep) | 3.4 |
| P2 | larger models (ViT-Small/8, DenseNet-201 x 5 seeds, 300 ep) | 2.3 |
| | **total** | **55.5** |

CCT-7/3x2 s/epoch from a step benchmark (3.1 s train + validation). Two workers share the GPU; the GPU is saturated, so wall-clock time is close to the sum above.
