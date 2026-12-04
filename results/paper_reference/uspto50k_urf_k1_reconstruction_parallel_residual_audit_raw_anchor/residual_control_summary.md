# Residual Control Summary

- Scope: full trusted RETRO test split; random repeats per stochastic control: `3`.

- All controls start from the same `Smid = S0 + Delta z_parallel`; only the residual added to Smid changes.

- Random/global controls are norm-matched to true `Delta z_perp`; per-token controls also match token residual mass; token/sample shuffles preserve real residual vectors but break localization or sample identity.

| residual kind | variants | official | edit F1 | edit target-error reduction | edit crossing | wrong crossing | suppression |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero | 1 | 0.0997 | 0.4998 | +0.0000 | 0.0000 | 0.00000 | 0.0000 |
| true | 1 | 0.6441 | 0.8868 | +0.5143 | 0.5217 | 0.00041 | 0.8525 |
| random_global_norm | 3 | 0.1007 | 0.5020 | +0.0033 | 0.0163 | 0.00010 | 0.5923 |
| random_per_token_norm | 3 | 0.1022 | 0.5071 | +0.0061 | 0.0288 | 0.00019 | 0.6221 |
| token_shuffle | 3 | 0.0855 | 0.4793 | -0.0096 | 0.0623 | 0.00245 | 0.7712 |
| sample_shuffle_any | 3 | 0.1162 | 0.5191 | +0.0259 | 0.0844 | 0.00084 | 0.7115 |
| sample_shuffle_same_class_bucket | 3 | 0.1188 | 0.5217 | +0.0266 | 0.0860 | 0.00094 | 0.7086 |

## Interpretation

- Smid baseline official accuracy is `0.0997`; true residual reaches `0.6441`.

- Best non-true control official accuracy is `0.1188`.

- True residual edit target-error reduction is `+0.5143` versus best non-true control `+0.0266`.

- True residual edit crossing rate is `0.5217` versus best non-true control `0.0860`.

- If the true residual dominates norm-matched and shuffled controls, the useful effect is not explained by adding residual-length noise; it depends on structured hidden direction, atom localization, and sample-specific residual content.
