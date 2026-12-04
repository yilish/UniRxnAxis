# Adaptive Alpha v2 Rule Selector Summary

Thresholds were swept on the first 512-sample sensitivity subset; full-test rows report several conservative settings, not only the best one.

| selector | class | official | rescued | broken | net | weighted net b2 | changed frac |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_s-0.001_c1_q0.4_p10_e2_m-0.2 | deployable_gt_free_rule | 0.6529 | 46 | 2 | 44 | 42 | 0.0342 |
| rule_s-0.001_c1_q0.4_p10_e2_m0 | deployable_gt_free_rule | 0.6529 | 46 | 2 | 44 | 42 | 0.0336 |
| rule_s-0.001_c1_q0.4_p10_e2_m0.1 | deployable_gt_free_rule | 0.6529 | 46 | 2 | 44 | 42 | 0.0336 |
| rule_s-0.001_c2_q0.4_p10_e2_m-0.2 | deployable_gt_free_rule | 0.6529 | 46 | 2 | 44 | 42 | 0.0328 |
| rule_s-0.001_c2_q0.4_p10_e2_m0 | deployable_gt_free_rule | 0.6529 | 46 | 2 | 44 | 42 | 0.0322 |
| rule_s-0.001_c2_q0.4_p10_e2_m0.1 | deployable_gt_free_rule | 0.6529 | 46 | 2 | 44 | 42 | 0.0322 |
| rule_s0_c1_q0.4_p10_e2_m-0.2 | deployable_gt_free_rule | 0.6527 | 45 | 2 | 43 | 41 | 0.0314 |
| rule_s-0.001_c1_q0.4_p10_e1_m-0.2 | deployable_gt_free_rule | 0.6525 | 44 | 2 | 42 | 40 | 0.0340 |
| rule_s-0.001_c1_q0.4_p10_e1_m0 | deployable_gt_free_rule | 0.6525 | 44 | 2 | 42 | 40 | 0.0336 |
| rule_s-0.001_c1_q0.4_p10_e1_m0.1 | deployable_gt_free_rule | 0.6525 | 44 | 2 | 42 | 40 | 0.0336 |
| rule_s-0.001_c2_q0.4_p10_e1_m-0.2 | deployable_gt_free_rule | 0.6525 | 44 | 2 | 42 | 40 | 0.0326 |
| rule_s-0.001_c2_q0.4_p10_e1_m0 | deployable_gt_free_rule | 0.6525 | 44 | 2 | 42 | 40 | 0.0322 |
| rule_s-0.001_c2_q0.4_p10_e1_m0.1 | deployable_gt_free_rule | 0.6525 | 44 | 2 | 42 | 40 | 0.0322 |
| rule_s0.00025_c1_q0.4_p10_e0_m-0.2 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0290 |
| rule_s0.00025_c1_q0.4_p10_e0_m0 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0284 |
| rule_s0.00025_c1_q0.4_p10_e0_m0.1 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0284 |
| rule_s0.00025_c2_q0.4_p10_e0_m-0.2 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0278 |
| rule_s0.00025_c2_q0.4_p10_e0_m0 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0272 |
| rule_s0.00025_c2_q0.4_p10_e0_m0.1 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0272 |
| rule_s0.0005_c1_q0.4_p10_e0_m-0.2 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0286 |
| rule_s0.0005_c1_q0.4_p10_e0_m0 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0280 |
| rule_s0.0005_c1_q0.4_p10_e0_m0.1 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0280 |
| rule_s0.0005_c2_q0.4_p10_e0_m-0.2 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0274 |
| rule_s0.0005_c2_q0.4_p10_e0_m0 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0268 |
| rule_s0.0005_c2_q0.4_p10_e0_m0.1 | deployable_gt_free_rule | 0.6523 | 42 | 1 | 41 | 40 | 0.0268 |
