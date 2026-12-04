# Adaptive Alpha v2 Supervised Selector Summary

These models use only deployable GT-free features, but labels are from the RETRO test alpha sweep. Results are 5-fold out-of-fold diagnostics, not deployable validation performance.

| selector | class | official | rescued | broken | net | weighted net b2 | changed frac |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oof_logistic_direction_t0.8_bp2 | gt_free_features_test_oof_diagnostic | 0.6535 | 55 | 8 | 47 | 39 | 0.0469 |
| oof_logistic_direction_t0.8_bp3 | gt_free_features_test_oof_diagnostic | 0.6535 | 55 | 8 | 47 | 39 | 0.0469 |
| oof_gb_direction_t0.55_bp2 | gt_free_features_test_oof_diagnostic | 0.6533 | 50 | 4 | 46 | 42 | 0.0328 |
| oof_gb_direction_t0.55_bp3 | gt_free_features_test_oof_diagnostic | 0.6533 | 50 | 4 | 46 | 42 | 0.0328 |
| oof_logistic_peralpha_t0.02_d0.03 | gt_free_features_test_oof_diagnostic | 0.6531 | 49 | 4 | 45 | 41 | 0.1005 |
| oof_rf_direction_t0.55_bp2 | gt_free_features_test_oof_diagnostic | 0.6531 | 54 | 9 | 45 | 36 | 0.0655 |
| oof_rf_direction_t0.55_bp3 | gt_free_features_test_oof_diagnostic | 0.6531 | 54 | 9 | 45 | 36 | 0.0653 |
| oof_logistic_direction_t0.6_bp2 | gt_free_features_test_oof_diagnostic | 0.6531 | 65 | 20 | 45 | 25 | 0.0869 |
| oof_logistic_direction_t0.6_bp3 | gt_free_features_test_oof_diagnostic | 0.6531 | 65 | 20 | 45 | 25 | 0.0869 |
| oof_logistic_peralpha_t0.02_d0 | gt_free_features_test_oof_diagnostic | 0.6529 | 49 | 5 | 44 | 39 | 0.1298 |
| oof_logistic_direction_t0.7_bp2 | gt_free_features_test_oof_diagnostic | 0.6527 | 58 | 15 | 43 | 28 | 0.0635 |
| oof_logistic_direction_t0.7_bp3 | gt_free_features_test_oof_diagnostic | 0.6527 | 58 | 15 | 43 | 28 | 0.0635 |
| oof_gb_direction_t0.6_bp2 | gt_free_features_test_oof_diagnostic | 0.6525 | 46 | 4 | 42 | 38 | 0.0268 |
| oof_gb_direction_t0.6_bp3 | gt_free_features_test_oof_diagnostic | 0.6525 | 46 | 4 | 42 | 38 | 0.0268 |
| oof_logistic_peralpha_t0.02_d0.05 | gt_free_features_test_oof_diagnostic | 0.6525 | 46 | 4 | 42 | 38 | 0.0873 |
| oof_logistic_peralpha_t0.05_d0.03 | gt_free_features_test_oof_diagnostic | 0.6525 | 46 | 4 | 42 | 38 | 0.0735 |
| oof_gb_peralpha_t0.05_d0.03 | gt_free_features_test_oof_diagnostic | 0.6525 | 46 | 4 | 42 | 38 | 0.0837 |
| oof_logistic_peralpha_t0.05_d0 | gt_free_features_test_oof_diagnostic | 0.6523 | 45 | 4 | 41 | 37 | 0.0745 |
| oof_logistic_peralpha_t0.05_d0.05 | gt_free_features_test_oof_diagnostic | 0.6523 | 45 | 4 | 41 | 37 | 0.0703 |
| oof_gb_peralpha_t0.05_d0 | gt_free_features_test_oof_diagnostic | 0.6523 | 45 | 4 | 41 | 37 | 0.0839 |
| oof_rf_direction_t0.6_bp2 | gt_free_features_test_oof_diagnostic | 0.6523 | 46 | 5 | 41 | 36 | 0.0409 |
| oof_rf_direction_t0.6_bp3 | gt_free_features_test_oof_diagnostic | 0.6523 | 46 | 5 | 41 | 36 | 0.0409 |
| oof_gb_peralpha_t0.02_d0.03 | gt_free_features_test_oof_diagnostic | 0.6523 | 51 | 10 | 41 | 31 | 0.1780 |
| oof_gb_peralpha_t0.02_d0 | gt_free_features_test_oof_diagnostic | 0.6523 | 52 | 11 | 41 | 30 | 0.1907 |
| oof_logistic_direction_t0.55_bp2 | gt_free_features_test_oof_diagnostic | 0.6523 | 65 | 24 | 41 | 17 | 0.1041 |
