# Family/Program Centroid Audit

- Directions: `retro`.
- Centroids are fit on trusted original USPTO-50K train split and evaluated on the trusted original test split.
- Object geometry uses pooled endpoint-space vectors from the unified K=1 checkpoint; no retraining is performed.

## Centroid Geometry

| Direction | Object | NC acc | Own-other margin | Intra/inter | Silhouette | Fisher |
| --- | --- | --- | --- | --- | --- | --- |
| retro | delta_z_perp | 0.5199 | -0.0248 | 1.1107 | -0.0761 | 40.52 |
| retro | delta_z_parallel | 0.5197 | -0.0096 | 1.0547 | -0.0266 | 35.19 |
| retro | delta_z | 0.4228 | -0.0298 | 1.1177 | -0.0676 | 36.02 |
| retro | smid | 0.2437 | -0.0000 | 1.1453 | -0.1159 | 26.67 |
| retro | s0 | 0.2225 | -0.0000 | 1.1546 | -0.1542 | 37.09 |
| retro | s1 | 0.1959 | -0.0000 | 1.2876 | -0.1926 | 42.73 |

## Key Spearman Correlations

| Direction | Target | N | rho | p |
| --- | --- | --- | --- | --- |
| retro | delta_z_perp_norm | 5007 | 0.1405 | 1.69e-23 |
| retro | s1_minus_smid_edit_pair_f1 | 5007 | -0.0906 | 1.36e-10 |
| retro | s1_official_correct | 5007 | -0.0098 | 4.89e-01 |
| retro | smid_edit_pair_f1 | 5007 | 0.0576 | 4.54e-05 |

## Group Slices

| Dir | Group | Value | N | Atyp | Perp norm | Smid edit F1 |
| --- | --- | --- | --- | --- | --- | --- |
| retro | reaction_class_focus | 3 | 567 | 0.4480 | 0.0320 | 0.3830 |
| retro | reaction_class_focus | 6 | 824 | 0.3808 | 0.0337 | 0.0491 |
| retro | bond_edit_3plus | 3+ | 1394 | 0.4217 | 0.0342 | 0.2403 |
| retro | s1_correctness | correct | 3225 | 0.4377 | 0.0291 | 0.5350 |
| retro | s1_correctness | wrong | 1782 | 0.4383 | 0.0308 | 0.4361 |
| retro | residual_norm | high_residual_norm | 2504 | 0.4615 | 0.0350 | 0.3825 |
| retro | residual_norm | low_residual_norm | 2503 | 0.4143 | 0.0245 | 0.6172 |
