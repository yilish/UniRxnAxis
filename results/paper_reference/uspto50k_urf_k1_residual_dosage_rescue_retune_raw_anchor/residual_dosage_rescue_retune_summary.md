# Residual Dosage Rescue Retune

## Setup

- Inputs are the raw-anchor rerun adaptive dosage v2 feature table and the retro delta-z geometry table.

- This is a diagnostic retuning experiment: rule parameters are selected using the same test alpha sweep labels used for rescue/break evaluation. Treat the full-test best rows as search diagnostics, not deployable validation performance.

- Oracle-correctable alpha=1 wrong cases in the saved sweep: `215`.

## Headline Metrics

| selector | official | rescued | broken | net | weighted b2 | changed | mean alpha |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_alpha_1 | 0.6441 | 0 | 0 | 0 | 0 | 0.0000 | 1.0000 |
| best full-test weighted | 0.6521 | 56 | 16 | 40 | 24 | 0.9832 | 1.0503 |
| best full-test accuracy | 0.6531 | 72 | 27 | 45 | 18 | 0.7895 | 1.0425 |
| 5-fold retuned policy | 0.6513 | 52 | 16 | 36 | 20 | 0.9497 | 1.0498 |

## Best Full-Test Weighted Rule Parameters

- `score_threshold`: `-0.001`
- `margin_threshold`: `0.1`
- `min_consensus`: `1.0`
- `min_stability`: `0.25`
- `max_abs_edit_jump`: `2.0`
- `max_explosion`: `2.0`
- `max_program_atypicality_z`: `10.0`
- `max_latent_distance_q`: `1.0`
- `distance_penalty`: `0.2`
- `consensus_bonus`: `0.002`
- `margin_bonus`: `0.005`
- `geometry_bonus`: `0.0`
- `allow_down`: `1.0`
- `allow_up`: `1.0`

## Constraint Frontier

| constraint | official | rescued | broken | net | changed | precision |
| --- | --- | --- | --- | --- | --- | --- |
| broken_eq_0 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |
| broken_le_2 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |
| broken_le_5 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |
| changed_le_0.10 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |
| changed_le_0.20 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |
| changed_le_0.50 | 0.6477 | 27 | 9 | 18 | 0.4382 | 0.7500 |
| precision_ge_0.80 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |
| precision_ge_0.90 | 0.6455 | 7 | 0 | 7 | 0.0316 | 1.0000 |

## Top Groups for the 5-fold Retuned Policy

| group | value | n | official | rescued | broken | net | changed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bond_edit_count_bucket | 1 | 539 | 0.6976 | 28 | 1 | 27 | 0.8664 |
| response_type | overshoot | 228 | 0.3158 | 24 | 0 | 24 | 0.8728 |
| reaction_class | 6 | 824 | 0.5716 | 21 | 0 | 21 | 0.8447 |
| response_type | wrong_direction | 95 | 0.1474 | 13 | 0 | 13 | 0.8316 |
| bond_edit_count_bucket | 3+ | 1394 | 0.5265 | 13 | 3 | 10 | 0.8788 |
| reaction_class | 7 | 462 | 0.6883 | 7 | 1 | 6 | 0.9286 |
| reaction_class | 8 | 82 | 0.8049 | 5 | 0 | 5 | 0.9146 |
| reaction_class | 2 | 1190 | 0.7664 | 4 | 1 | 3 | 0.9924 |
| reaction_class | 9 | 184 | 0.6196 | 4 | 1 | 3 | 0.9728 |
| reaction_class | 4 | 91 | 0.6813 | 3 | 0 | 3 | 0.9670 |
| response_type | monotonic_improver | 53 | 0.0566 | 3 | 0 | 3 | 0.9057 |
| response_type | nonresponsive | 862 | 0.6601 | 3 | 0 | 3 | 0.9629 |

## Interpretation

- Retuning can recover a small additional set of alpha-sensitive failures, but the rescue signal remains weak relative to the oracle-correctable pool.

- The conservative number to discuss in the paper is the 5-fold retuned policy, while the full-test best rows should be described as diagnostic headroom from retuning on this embedding.
