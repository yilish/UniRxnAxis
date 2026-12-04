# Adaptive Alpha v2 Supervised Selector Summary

These models use only deployable GT-free features, but labels are from the RETRO test alpha sweep. Results are 5-fold out-of-fold diagnostics, not deployable validation performance.

| selector | class | official | rescued | broken | net | weighted net b2 | changed frac |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oof_logistic_peralpha_t0.02_d0 | gt_free_features_test_oof_diagnostic | 0.6529 | 49 | 5 | 44 | 39 | 0.1156 |
| oof_logistic_peralpha_t0.02_d0.03 | gt_free_features_test_oof_diagnostic | 0.6525 | 47 | 5 | 42 | 37 | 0.1013 |
| oof_logistic_peralpha_t0.02_d0.05 | gt_free_features_test_oof_diagnostic | 0.6521 | 43 | 3 | 40 | 37 | 0.0937 |
| oof_gb_peralpha_t0.05_d0.03 | gt_free_features_test_oof_diagnostic | 0.6519 | 41 | 2 | 39 | 37 | 0.0751 |
| oof_gb_peralpha_t0.05_d0.05 | gt_free_features_test_oof_diagnostic | 0.6519 | 41 | 2 | 39 | 37 | 0.0741 |
| oof_gb_peralpha_t0.05_d0 | gt_free_features_test_oof_diagnostic | 0.6517 | 41 | 3 | 38 | 35 | 0.0761 |
| oof_logistic_peralpha_t0.05_d0 | gt_free_features_test_oof_diagnostic | 0.6515 | 41 | 4 | 37 | 33 | 0.0651 |
| oof_gb_peralpha_t0.08_d0 | gt_free_features_test_oof_diagnostic | 0.6513 | 37 | 1 | 36 | 35 | 0.0565 |
| oof_gb_peralpha_t0.08_d0.03 | gt_free_features_test_oof_diagnostic | 0.6513 | 37 | 1 | 36 | 35 | 0.0563 |
| oof_gb_peralpha_t0.08_d0.05 | gt_free_features_test_oof_diagnostic | 0.6513 | 37 | 1 | 36 | 35 | 0.0563 |
| oof_logistic_peralpha_t0.05_d0.05 | gt_free_features_test_oof_diagnostic | 0.6513 | 38 | 2 | 36 | 34 | 0.0607 |
| oof_logistic_peralpha_t0.05_d0.03 | gt_free_features_test_oof_diagnostic | 0.6513 | 40 | 4 | 36 | 32 | 0.0641 |
| oof_gb_peralpha_t0.02_d0.05 | gt_free_features_test_oof_diagnostic | 0.6511 | 42 | 7 | 35 | 28 | 0.1256 |
| oof_logistic_peralpha_t0.08_d0 | gt_free_features_test_oof_diagnostic | 0.6509 | 35 | 1 | 34 | 33 | 0.0495 |
| oof_gb_peralpha_t0.02_d0.03 | gt_free_features_test_oof_diagnostic | 0.6509 | 45 | 11 | 34 | 23 | 0.1694 |
| oof_logistic_peralpha_t0.08_d0.03 | gt_free_features_test_oof_diagnostic | 0.6507 | 34 | 1 | 33 | 32 | 0.0491 |
| oof_logistic_peralpha_t0.08_d0.05 | gt_free_features_test_oof_diagnostic | 0.6505 | 33 | 1 | 32 | 31 | 0.0479 |
| oof_gb_peralpha_t0.02_d0 | gt_free_features_test_oof_diagnostic | 0.6505 | 47 | 15 | 32 | 17 | 0.1831 |
| oof_logistic_direction_t0.55_bp2 | gt_free_features_test_oof_diagnostic | 0.6481 | 37 | 17 | 20 | 3 | 0.1009 |
| oof_logistic_direction_t0.55_bp3 | gt_free_features_test_oof_diagnostic | 0.6481 | 37 | 17 | 20 | 3 | 0.1009 |
| oof_gb_direction_t0.55_bp2 | gt_free_features_test_oof_diagnostic | 0.6479 | 22 | 3 | 19 | 16 | 0.0286 |
| oof_gb_direction_t0.55_bp3 | gt_free_features_test_oof_diagnostic | 0.6479 | 22 | 3 | 19 | 16 | 0.0286 |
| oof_gb_direction_t0.6_bp2 | gt_free_features_test_oof_diagnostic | 0.6475 | 20 | 3 | 17 | 14 | 0.0224 |
| oof_gb_direction_t0.6_bp3 | gt_free_features_test_oof_diagnostic | 0.6475 | 20 | 3 | 17 | 14 | 0.0224 |
| oof_logistic_direction_t0.6_bp2 | gt_free_features_test_oof_diagnostic | 0.6475 | 34 | 17 | 17 | 0 | 0.0865 |
