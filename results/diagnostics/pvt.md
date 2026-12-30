# Why is PVTv2-B0's mean AUC below 0.5? (original protocol, input A)

## Class-index and probability-column alignment

- Labels: `aclDiagnosis` 0/1/2 is used unchanged as the class index (healthy/partial/complete); the original metadata gives 690/172/55 for 0/1/2, which matches the published class sizes.
- Every model ends in a 3-way linear head whose logit c is trained against target index c by `CrossEntropyLoss`; softmax column c is scored against `y_true == c` in `utils.metric_panel` (unit-tested against scikit-learn, `tests/test_metrics.py`).
- The test loader is not shuffled, and every saved prediction row is checked against the label of the same volume in `results/partition_fixed.csv` (assertion in `experiment.save_predictions` and here): no mismatch for any model or seed.
- The same evaluation path drives the overfit check (Section 3.1), where models reach training accuracies near 1.0; a column permutation would make that impossible.

Mean test macro AUC of the selected checkpoint under each permutation of the probability columns (identity = 012). For a model at chance the permutations scatter around 0.5; no permutation lifts PVTv2-B0 clearly above chance:

| model           |   012 |   021 |   102 |   120 |   201 |   210 |
|:----------------|------:|------:|------:|------:|------:|------:|
| convmixer_256_8 | 0.609 | 0.643 | 0.503 | 0.352 | 0.56  | 0.375 |
| densenet121     | 0.568 | 0.679 | 0.416 | 0.373 | 0.544 | 0.39  |
| mobilevit_xs    | 0.488 | 0.548 | 0.483 | 0.497 | 0.512 | 0.466 |
| pvt_v2_b0       | 0.45  | 0.533 | 0.492 | 0.554 | 0.51  | 0.489 |
| regnety_004     | 0.546 | 0.524 | 0.464 | 0.489 | 0.462 | 0.51  |
| vit_tiny_p8     | 0.514 | 0.537 | 0.477 | 0.493 | 0.501 | 0.494 |

Swapping the partial and complete columns raises macro AUC for the CNNs. This is learned behaviour, not a column error: training accuracy under the identity mapping is close to 1.0 at the last epoch, and on the test set completely ruptured knees receive a higher partial than complete probability, while partially injured knees are mostly called healthy. The models detect gross abnormality on this slice and assign it to the larger injured class; they do not grade it (seed-averaged probabilities, selected checkpoint):

| model           |   final_train_acc_mean |   complete: mean p_partial |   complete: mean p_complete |   partial: mean p_healthy |   AUC complete-vs-rest from p_complete |   AUC complete-vs-rest from p_partial |
|:----------------|-----------------------:|---------------------------:|----------------------------:|--------------------------:|---------------------------------------:|--------------------------------------:|
| DenseNet-121    |                  0.998 |                      0.465 |                       0.265 |                     0.586 |                                  0.499 |                                 0.779 |
| RegNetY-400MF   |                  0.351 |                      0.322 |                       0.301 |                     0.372 |                                  0.514 |                                 0.483 |
| ConvMixer-256/8 |                  0.998 |                      0.429 |                       0.285 |                     0.611 |                                  0.752 |                                 0.806 |
| ViT-Tiny/8      |                  0.256 |                      0.307 |                       0.302 |                     0.39  |                                  0.515 |                                 0.555 |
| PVTv2-B0        |                  0.443 |                      0.325 |                       0.253 |                     0.406 |                                  0.45  |                                 0.587 |
| MobileViT-XS    |                  0.5   |                      0.393 |                       0.209 |                     0.406 |                                  0.444 |                                 0.576 |

## PVTv2-B0 per seed

|   seed |   epochs_run |   selected_epoch |   val_f1_weighted_selected |   val_auc_macro_selected |   test_auc_macro_submission |   test_auc_healthy_submission |   test_auc_partial_submission |   test_auc_complete_submission |   sel_auc_macro |   sel_frac_pred_healthy |   sel_entropy |   sel_p_std |   last_auc_macro |   last_frac_pred_healthy |   last_entropy |   last_p_std |   noabort100_final_auc_macro |
|-------:|-------------:|-----------------:|---------------------------:|-------------------------:|----------------------------:|------------------------------:|------------------------------:|-------------------------------:|----------------:|------------------------:|--------------:|------------:|-----------------:|-------------------------:|---------------:|-------------:|-----------------------------:|
|   1000 |           20 |               20 |                      0.715 |                    0.612 |                       0.471 |                         0.52  |                         0.397 |                          0.496 |           0.471 |                   0.764 |         0.912 |       0.104 |            0.471 |                    0.764 |          0.912 |        0.104 |                        0.597 |
|   1001 |           20 |               12 |                      0.605 |                    0.614 |                       0.447 |                         0.492 |                         0.455 |                          0.394 |           0.447 |                   0.439 |         0.98  |       0.055 |            0.477 |                    0.378 |          0.932 |        0.123 |                        0.563 |
|   1002 |           20 |                4 |                      0.615 |                    0.494 |                       0.422 |                         0.412 |                         0.452 |                          0.402 |           0.422 |                   0.682 |         0.991 |       0.038 |            0.476 |                    0.23  |          0.947 |        0.106 |                        0.568 |
|   1003 |           20 |               20 |                      0.691 |                    0.545 |                       0.502 |                         0.534 |                         0.437 |                          0.535 |           0.502 |                   0.804 |         0.92  |       0.1   |            0.502 |                    0.804 |          0.92  |        0.1   |                        0.594 |
|   1004 |           20 |               16 |                      0.6   |                    0.571 |                       0.411 |                         0.461 |                         0.396 |                          0.375 |           0.411 |                   0.581 |         0.963 |       0.088 |            0.539 |                    0.236 |          0.949 |        0.091 |                        0.585 |

## Seed-averaged probabilities, grouped bootstrap over examinations (2000 resamples)

- DenseNet-121: macro AUC 0.613 [95% CI 0.500, 0.727], bootstrap P(macro AUC < 0.5) = 0.025, mean between-seed correlation of p_partial 0.63
- RegNetY-400MF: macro AUC 0.557 [95% CI 0.460, 0.660], bootstrap P(macro AUC < 0.5) = 0.132, mean between-seed correlation of p_partial 0.71
- ConvMixer-256/8: macro AUC 0.656 [95% CI 0.547, 0.759], bootstrap P(macro AUC < 0.5) = 0.002, mean between-seed correlation of p_partial 0.72
- ViT-Tiny/8: macro AUC 0.528 [95% CI 0.437, 0.617], bootstrap P(macro AUC < 0.5) = 0.266, mean between-seed correlation of p_partial 0.38
- PVTv2-B0: macro AUC 0.452 [95% CI 0.362, 0.547], bootstrap P(macro AUC < 0.5) = 0.850, mean between-seed correlation of p_partial 0.66
- MobileViT-XS: macro AUC 0.479 [95% CI 0.376, 0.586], bootstrap P(macro AUC < 0.5) = 0.662, mean between-seed correlation of p_partial 0.53

