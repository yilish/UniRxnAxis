# Adaptive Alpha Selector Summary

Selector features are GT-free: they use decoder scores, predicted candidates, source equality, validity, consensus across alpha, edit-count jumps, and distance from alpha=1. Evaluation metrics below use GT only after selection.

| selector | official | edit F1 | center F1 | formed F1 | rescued | broken | net |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oracle_alpha | 0.6870 | 0.9151 | 0.9538 | 0.9160 | 215 | 0 | 215 |
| hybrid_default | 0.6475 | 0.8863 | 0.9412 | 0.8863 | 18 | 1 | 17 |
| hybrid_tuned_sensitivity512 | 0.6471 | 0.8863 | 0.9413 | 0.8865 | 15 | 0 | 15 |
| consensus_plateau | 0.6457 | 0.8873 | 0.9421 | 0.8872 | 10 | 2 | 8 |
| fixed_alpha_1 | 0.6441 | 0.8868 | 0.9418 | 0.8868 | 0 | 0 | 0 |
| fixed_alpha_0.75 | 0.6419 | 0.8883 | 0.9428 | 0.8878 | 22 | 33 | -11 |
| fixed_alpha_0.5 | 0.6369 | 0.8881 | 0.9420 | 0.8868 | 62 | 98 | -36 |
| hybrid_low_distance_penalty | 0.6285 | 0.8771 | 0.9328 | 0.8701 | 48 | 126 | -78 |
| max_reconstruction_score_validity_penalty | 0.6239 | 0.8811 | 0.9393 | 0.8605 | 78 | 179 | -101 |
| max_reconstruction_score | 0.6153 | 0.8736 | 0.9299 | 0.8572 | 69 | 213 | -144 |
| max_margin | 0.5496 | 0.8326 | 0.8890 | 0.7859 | 102 | 575 | -473 |

## Selected Alpha Distribution

| selector | alpha | samples | fraction |
| --- | --- | --- | --- |
| consensus_plateau | 0.25 | 3 | 0.0006 |
| consensus_plateau | 0.5 | 3 | 0.0006 |
| consensus_plateau | 0.75 | 55 | 0.0110 |
| consensus_plateau | 1 | 4848 | 0.9682 |
| consensus_plateau | 1.25 | 84 | 0.0168 |
| consensus_plateau | 1.5 | 14 | 0.0028 |
| fixed_alpha_1 | 1 | 5007 | 1.0000 |
| hybrid_tuned_sensitivity512 | 0 | 7 | 0.0014 |
| hybrid_tuned_sensitivity512 | 0.25 | 15 | 0.0030 |
| hybrid_tuned_sensitivity512 | 0.5 | 9 | 0.0018 |
| hybrid_tuned_sensitivity512 | 0.75 | 18 | 0.0036 |
| hybrid_tuned_sensitivity512 | 1 | 4936 | 0.9858 |
| hybrid_tuned_sensitivity512 | 1.25 | 13 | 0.0026 |
| hybrid_tuned_sensitivity512 | 1.5 | 6 | 0.0012 |
| hybrid_tuned_sensitivity512 | 2 | 3 | 0.0006 |
| max_reconstruction_score | 0 | 295 | 0.0589 |
| max_reconstruction_score | 0.25 | 982 | 0.1961 |
| max_reconstruction_score | 0.5 | 1826 | 0.3647 |
| max_reconstruction_score | 0.75 | 505 | 0.1009 |
| max_reconstruction_score | 1 | 256 | 0.0511 |
| max_reconstruction_score | 1.25 | 194 | 0.0387 |
| max_reconstruction_score | 1.5 | 234 | 0.0467 |
| max_reconstruction_score | 2 | 715 | 0.1428 |
| oracle_alpha | 0 | 102 | 0.0204 |
| oracle_alpha | 0.25 | 160 | 0.0320 |
| oracle_alpha | 0.5 | 70 | 0.0140 |
| oracle_alpha | 0.75 | 38 | 0.0076 |
| oracle_alpha | 1 | 4521 | 0.9029 |
| oracle_alpha | 1.25 | 28 | 0.0056 |
| oracle_alpha | 1.5 | 29 | 0.0058 |
| oracle_alpha | 2 | 59 | 0.0118 |
