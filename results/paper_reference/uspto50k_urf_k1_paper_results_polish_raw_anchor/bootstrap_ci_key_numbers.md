# Bootstrap CI Key Numbers

| table | slice | metric | n | mean | 95% CI |
| --- | --- | --- | --- | --- | --- |
| stage_hierarchy_ci | direction=retro, stage=s1 | official_correct | 5007 | 0.6441 | [0.6305, 0.6571] |
| stage_hierarchy_ci | direction=retro, stage=smid | official_correct | 5007 | 0.0997 | [0.0913, 0.1075] |
| stage_hierarchy_ci | direction=forward, stage=s1 | official_correct | 5007 | 0.8832 | [0.8744, 0.8926] |
| functional_split_ci | direction=retro, variant=full | official_correct | 5007 | 0.6441 | [0.6321, 0.6567] |
| functional_split_ci | direction=retro, variant=residual_only | official_correct | 5007 | 0.6303 | [0.6171, 0.6437] |
| node_center_mass_ci | direction=retro, component=perp | center_mass_ratio | 5007 | 0.3255 | [0.3210, 0.3300] |
| dosage_alpha_grid_ci | alpha=1.0 | official_correct | 5007 | 0.6441 | [0.6303, 0.6561] |
| adaptive_alpha_selector_ci | selector=oracle_alpha | official_correct | 5007 | 0.6870 | [0.6737, 0.6998] |
| adaptive_alpha_selector_ci | selector=hybrid_tuned_sensitivity512 | official_correct | 5007 | 0.6471 | [0.6341, 0.6611] |
