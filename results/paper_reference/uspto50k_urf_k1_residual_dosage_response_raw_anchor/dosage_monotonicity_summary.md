# Dosage Monotonicity Summary

| sample metric, alpha 0->1 | mean Spearman | positive rho frac | nondecreasing frac |
| --- | --- | --- | --- |
| official_correct | 0.7017 | 0.5560 | 0.9650 |
| edit_pair_f1 | 0.6856 | 0.7685 | 0.9359 |
| formed_f1 | 0.7094 | 0.7611 | 0.9531 |
| center_atom_f1 | 0.7117 | 0.8099 | 0.9491 |

- Best-alpha distribution by edit/center composite: `<1` `0.9772`, `=1` `0.0048`, `>1` `0.0180`.
- Mean proxy gain 0->1: `+0.3621`.
- Mean proxy drop 1->2: `+0.0011`.
