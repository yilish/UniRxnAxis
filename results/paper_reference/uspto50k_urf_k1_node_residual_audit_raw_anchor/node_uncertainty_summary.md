# Node Uncertainty Summary

Feature AUROC/AUPRC predicts official wrong labels. Spearman columns compare feature values to existing S1 structural proxy errors where available.

| direction | feature | wrong AUROC | wrong AUPRC | edit err rho | center err rho |
| --- | --- | --- | --- | --- | --- |
| forward | total_norm_sum | 0.591 | 0.163 | -0.227 | -0.233 |
| forward | perp_norm_sum | 0.586 | 0.157 | -0.178 | -0.183 |
| forward | perp_parallel_norm_ratio | 0.578 | 0.144 | 0.545 | 0.545 |
| forward | perp_norm_max | 0.573 | 0.177 | -0.220 | -0.232 |
| forward | parallel_changed_order_atom_mass_ratio | 0.549 | 0.136 | -0.329 | -0.328 |
| forward | perp_changed_order_atom_mass_ratio | 0.548 | 0.139 | -0.334 | -0.333 |
| forward | total_changed_order_atom_mass_ratio | 0.548 | 0.137 | -0.335 | -0.334 |
| forward | perp_gini | 0.545 | 0.153 | -0.283 | -0.295 |
| retro | perp_norm_mean | 0.580 | 0.431 | 0.364 | 0.346 |
| retro | total_norm_mean | 0.572 | 0.425 | 0.303 | 0.282 |
| retro | perp_broken_atom_mass_ratio | 0.572 | 0.425 | 0.264 | 0.240 |
| retro | perp_norm_sum | 0.566 | 0.416 | 0.240 | 0.225 |
| retro | perp_norm_max | 0.566 | 0.420 | 0.318 | 0.296 |
| retro | parallel_broken_atom_mass_ratio | 0.565 | 0.422 | 0.285 | 0.259 |
| retro | total_norm_sum | 0.562 | 0.414 | 0.216 | 0.198 |
| retro | perp_gini | 0.561 | 0.416 | 0.254 | 0.236 |