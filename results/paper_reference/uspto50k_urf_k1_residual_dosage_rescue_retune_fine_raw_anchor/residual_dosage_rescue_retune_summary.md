# Residual Dosage Rescue Retune

## Setup

- Inputs are the raw-anchor rerun adaptive dosage v2 feature table and the retro delta-z geometry table.

- This is a diagnostic retuning experiment: rule parameters are selected using the same test alpha sweep labels used for rescue/break evaluation. Treat the full-test best rows as search diagnostics, not deployable validation performance.

- Oracle-correctable alpha=1 wrong cases in the saved sweep: `247`.

## Headline Metrics

| selector | official | rescued | broken | net | weighted b2 | changed | mean alpha |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_alpha_1 | 0.6441 | 0 | 0 | 0 | 0 | 0.0000 | 1.0000 |
| best full-test weighted | 0.6535 | 57 | 10 | 47 | 37 | 0.6781 | 0.8972 |
| best full-test accuracy | 0.6535 | 57 | 10 | 47 | 37 | 0.6781 | 0.8972 |
| 5-fold retuned policy | 0.6535 | 57 | 10 | 47 | 37 | 0.6781 | 0.8972 |

## Best Full-Test Weighted Rule Parameters

- `score_threshold`: `0.02`
- `margin_threshold`: `0.3`
- `min_consensus`: `1.0`
- `min_stability`: `0.0`
- `max_abs_edit_jump`: `4.0`
- `max_explosion`: `4.0`
- `max_program_atypicality_z`: `1.5`
- `max_latent_distance_q`: `0.95`
- `distance_penalty`: `0.2`
- `consensus_bonus`: `0.01`
- `margin_bonus`: `0.005`
- `geometry_bonus`: `0.05`
- `allow_down`: `1.0`
- `allow_up`: `0.0`

## Constraint Frontier

| constraint | official | rescued | broken | net | changed | precision |
| --- | --- | --- | --- | --- | --- | --- |
| broken_eq_0 | 0.6467 | 13 | 0 | 13 | 0.0493 | 1.0000 |
| broken_le_2 | 0.6467 | 13 | 0 | 13 | 0.0493 | 1.0000 |
| broken_le_5 | 0.6495 | 31 | 4 | 27 | 0.0447 | 0.8857 |
| changed_le_0.10 | 0.6495 | 31 | 4 | 27 | 0.0447 | 0.8857 |
| changed_le_0.20 | 0.6495 | 31 | 4 | 27 | 0.0447 | 0.8857 |
| changed_le_0.50 | 0.6495 | 31 | 4 | 27 | 0.0447 | 0.8857 |
| precision_ge_0.80 | 0.6535 | 57 | 10 | 47 | 0.6781 | 0.8507 |
| precision_ge_0.90 | 0.6467 | 13 | 0 | 13 | 0.0493 | 1.0000 |

## Top Groups for the 5-fold Retuned Policy

| group | value | n | official | rescued | broken | net | changed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bond_edit_count_bucket | 1 | 539 | 0.7347 | 47 | 0 | 47 | 0.5622 |
| reaction_class | 6 | 824 | 0.5971 | 42 | 0 | 42 | 0.4248 |
| response_type | overshoot | 228 | 0.3158 | 25 | 1 | 24 | 0.5219 |
| response_type | wrong_direction | 95 | 0.1684 | 15 | 0 | 15 | 0.6947 |
| response_type | saturating_improver | 3769 | 0.6943 | 15 | 8 | 7 | 0.6941 |
| reaction_class | 7 | 462 | 0.6840 | 4 | 0 | 4 | 0.4481 |
| reaction_class | 9 | 184 | 0.6141 | 2 | 0 | 2 | 0.6359 |
| bond_edit_count_bucket | 2 | 3069 | 0.7009 | 8 | 7 | 1 | 0.9166 |
| reaction_class | 2 | 1190 | 0.7647 | 3 | 2 | 1 | 0.8933 |
| response_type | nonresponsive | 862 | 0.6578 | 2 | 1 | 1 | 0.6740 |
| reaction_class | 4 | 91 | 0.6593 | 1 | 0 | 1 | 0.6044 |
| reaction_class | 1 | 1516 | 0.6135 | 4 | 4 | 0 | 0.9294 |

## Interpretation

- Retuning can recover a small additional set of alpha-sensitive failures, but the rescue signal remains weak relative to the oracle-correctable pool.

- The conservative number to discuss in the paper is the 5-fold retuned policy, while the full-test best rows should be described as diagnostic headroom from retuning on this embedding.
