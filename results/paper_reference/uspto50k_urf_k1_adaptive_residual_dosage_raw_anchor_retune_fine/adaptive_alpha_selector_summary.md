# Adaptive Alpha Selector Summary

Selector features are GT-free: they use decoder scores, predicted candidates, source equality, validity, consensus across alpha, edit-count jumps, and distance from alpha=1. Evaluation metrics below use GT only after selection.

| selector | official | edit F1 | center F1 | formed F1 | rescued | broken | net |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oracle_alpha | 0.6934 | 0.9191 | 0.9548 | 0.9202 | 247 | 0 | 247 |
| hybrid_default | 0.6473 | 0.8866 | 0.9413 | 0.8865 | 17 | 1 | 16 |
| hybrid_tuned_sensitivity512 | 0.6467 | 0.8862 | 0.9412 | 0.8865 | 13 | 0 | 13 |
| consensus_plateau | 0.6453 | 0.8878 | 0.9425 | 0.8877 | 7 | 1 | 6 |
| fixed_alpha_1 | 0.6441 | 0.8868 | 0.9418 | 0.8868 | 0 | 0 | 0 |
| fixed_alpha_0.75 | 0.6419 | 0.8883 | 0.9428 | 0.8878 | 22 | 33 | -11 |
| fixed_alpha_0.5 | 0.6369 | 0.8881 | 0.9420 | 0.8868 | 62 | 98 | -36 |
| hybrid_low_distance_penalty | 0.6213 | 0.8741 | 0.9307 | 0.8645 | 56 | 170 | -114 |
| max_reconstruction_score_validity_penalty | 0.6189 | 0.8805 | 0.9388 | 0.8556 | 94 | 220 | -126 |
| max_reconstruction_score | 0.6083 | 0.8708 | 0.9268 | 0.8501 | 83 | 262 | -179 |
| max_margin | 0.5263 | 0.8168 | 0.8730 | 0.7650 | 113 | 703 | -590 |

## Selected Alpha Distribution

| selector | alpha | samples | fraction |
| --- | --- | --- | --- |
| consensus_plateau | 0.25 | 1 | 0.0002 |
| consensus_plateau | 0.5 | 3 | 0.0006 |
| consensus_plateau | 0.625 | 2 | 0.0004 |
| consensus_plateau | 0.75 | 8 | 0.0016 |
| consensus_plateau | 0.875 | 23 | 0.0046 |
| consensus_plateau | 1 | 4895 | 0.9776 |
| consensus_plateau | 1.125 | 42 | 0.0084 |
| consensus_plateau | 1.25 | 17 | 0.0034 |
| consensus_plateau | 1.375 | 11 | 0.0022 |
| consensus_plateau | 1.5 | 3 | 0.0006 |
| consensus_plateau | 1.75 | 2 | 0.0004 |
| fixed_alpha_1 | 1 | 5007 | 1.0000 |
| hybrid_tuned_sensitivity512 | 0 | 3 | 0.0006 |
| hybrid_tuned_sensitivity512 | 0.125 | 5 | 0.0010 |
| hybrid_tuned_sensitivity512 | 0.25 | 9 | 0.0018 |
| hybrid_tuned_sensitivity512 | 0.375 | 6 | 0.0012 |
| hybrid_tuned_sensitivity512 | 0.5 | 1 | 0.0002 |
| hybrid_tuned_sensitivity512 | 0.625 | 7 | 0.0014 |
| hybrid_tuned_sensitivity512 | 0.75 | 9 | 0.0018 |
| hybrid_tuned_sensitivity512 | 0.875 | 9 | 0.0018 |
| hybrid_tuned_sensitivity512 | 1 | 4936 | 0.9858 |
| hybrid_tuned_sensitivity512 | 1.125 | 8 | 0.0016 |
| hybrid_tuned_sensitivity512 | 1.25 | 5 | 0.0010 |
| hybrid_tuned_sensitivity512 | 1.375 | 5 | 0.0010 |
| hybrid_tuned_sensitivity512 | 1.5 | 2 | 0.0004 |
| hybrid_tuned_sensitivity512 | 1.75 | 1 | 0.0002 |
| hybrid_tuned_sensitivity512 | 2 | 1 | 0.0002 |
| max_reconstruction_score | 0 | 256 | 0.0511 |
| max_reconstruction_score | 0.125 | 126 | 0.0252 |
| max_reconstruction_score | 0.25 | 850 | 0.1698 |
| max_reconstruction_score | 0.375 | 1405 | 0.2806 |
| max_reconstruction_score | 0.5 | 551 | 0.1100 |
| max_reconstruction_score | 0.625 | 321 | 0.0641 |
| max_reconstruction_score | 0.75 | 184 | 0.0367 |
| max_reconstruction_score | 0.875 | 144 | 0.0288 |
| max_reconstruction_score | 1 | 118 | 0.0236 |
| max_reconstruction_score | 1.125 | 75 | 0.0150 |
| max_reconstruction_score | 1.25 | 91 | 0.0182 |
| max_reconstruction_score | 1.375 | 90 | 0.0180 |
| max_reconstruction_score | 1.5 | 102 | 0.0204 |
| max_reconstruction_score | 1.75 | 125 | 0.0250 |
| max_reconstruction_score | 2 | 569 | 0.1136 |
| oracle_alpha | 0 | 35 | 0.0070 |
| oracle_alpha | 0.125 | 118 | 0.0236 |
| oracle_alpha | 0.25 | 127 | 0.0254 |
| oracle_alpha | 0.375 | 52 | 0.0104 |
| oracle_alpha | 0.5 | 35 | 0.0070 |
| oracle_alpha | 0.625 | 26 | 0.0052 |
| oracle_alpha | 0.75 | 15 | 0.0030 |
| oracle_alpha | 0.875 | 23 | 0.0046 |
| oracle_alpha | 1 | 4457 | 0.8902 |
| oracle_alpha | 1.125 | 19 | 0.0038 |
| oracle_alpha | 1.25 | 9 | 0.0018 |
| oracle_alpha | 1.375 | 22 | 0.0044 |
| oracle_alpha | 1.5 | 8 | 0.0016 |
| oracle_alpha | 1.75 | 26 | 0.0052 |
| oracle_alpha | 2 | 35 | 0.0070 |
