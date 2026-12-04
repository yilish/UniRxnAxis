# Adaptive Alpha v2 Rule Selector Summary

Thresholds were swept on the first 512-sample sensitivity subset; full-test rows report several conservative settings, not only the best one.

| selector | class | official | rescued | broken | net | weighted net b2 | changed frac |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_s0.0005_c2_q0.55_p10_e1_m0 | deployable_gt_free_rule | 0.6473 | 16 | 0 | 16 | 16 | 0.0172 |
| rule_s0.001_c2_q0.6_p10_e1_m0 | deployable_gt_free_rule | 0.6473 | 16 | 0 | 16 | 16 | 0.0160 |
| rule_s0.001_c3_q0.6_p1.5_e1_m0 | deployable_gt_free_rule | 0.6457 | 8 | 0 | 8 | 8 | 0.0102 |
| rule_s0.002_c3_q0.7_p1.5_e1_m0 | deployable_gt_free_rule | 0.6451 | 5 | 0 | 5 | 5 | 0.0072 |
| rule_s0.002_c4_q0.7_p1.5_e1_m0 | deployable_gt_free_rule | 0.6447 | 3 | 0 | 3 | 3 | 0.0048 |
| rule_s0.005_c4_q0.8_p1_e1_m0 | deployable_gt_free_rule | 0.6445 | 2 | 0 | 2 | 2 | 0.0028 |
| rule_s0.005_c5_q0.85_p1_e1_m0 | deployable_gt_free_rule | 0.6441 | 0 | 0 | 0 | 0 | 0.0018 |
| rule_s0.01_c5_q0.9_p1_e1_m0 | deployable_gt_free_rule | 0.6441 | 0 | 0 | 0 | 0 | 0.0012 |
