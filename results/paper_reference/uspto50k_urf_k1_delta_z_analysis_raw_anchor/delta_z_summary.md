# Delta-z Summary

## Setup

- Full USPTO-50K test split (`5007` samples), frozen K=1 URF checkpoint.

- `z_target` is defined exactly from the current URF endpoint-alignment objective: pooled `target_enc`, with the same `flow_mask = (~target_mask) & active_mask` used in `flow_loss`.

- `S0` is the pooled raw unadapted `anchor_enc`; `S1` is the pooled task-adapted URF endpoint. Thus `Δz = S1 - S0` matches the decoder-facing endpoint displacement convention.

- Linear probes reuse the existing analysis style: 5-fold CV with a linear ridge classifier on frozen features.

## Alignment Statistics

`r_perp_i` is computed per sample as `||Δz_perp_i|| / ||Δz_i||`. The identity `cos_i^2 + r_perp_i^2 = 1` holds per sample; it should not be applied to `mean(cos_i)^2 + (mean ||Δz_perp|| / mean ||Δz||)^2`, which is a different aggregation.

| direction | mean cos(Δz,g) | mean r_perp_i | ratio mean norms | mean cos_i^2 + mean r_perp_i^2 |
| --- | --- | --- | --- | --- |
| forward | 0.3282 | 0.9322 | 0.9307 | 1.0000 |
| retro | 0.6273 | 0.7405 | 0.6859 | 1.0000 |

## Probe Summary

| direction | task | Δz | Δz_perp |
| --- | --- | --- | --- |
| forward | reaction_class | 0.7884 | 0.7774 |
| forward | bond_edit_count | 0.8861 | 0.8685 |
| forward | final_correctness | 0.5262 | 0.5336 |
| retro | reaction_class | 0.7150 | 0.7880 |
| retro | bond_edit_count | 0.8526 | 0.9148 |
| retro | final_correctness | 0.6027 | 0.6077 |

## Interpretation

- `Δz` alignment under the raw-anchor S0 convention: `forward 0.3282`, `retro 0.6273`.

- `Δz` itself still carries readable reaction-specific structure. For `reaction_class`, macro-F1 is `forward 0.7884` and `retro 0.7150`.

- The orthogonal residual `Δz_perp` is the more reaction-specific component if it outperforms `Δz` on a task. Here that comparison is `forward 0.7774` vs `Δz 0.7884`, `retro 0.7880` vs `Δz 0.7150` for `reaction_class`.

- This analysis does not prove that the update encodes chemically causal semantics. It only shows how much of the frozen latent update is linearly explained by endpoint-directed motion versus residual task-correlated structure.