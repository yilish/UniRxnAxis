# Adaptive Alpha v2 Feature Summary

- Per-sample/alpha rows: `40056`.
- Samples: `5007`.
- Deployable features exclude official correctness, edit F1, center F1, GT edge overlap, oracle alpha, and true failure labels.
- Diagnostic features are saved for analysis only and are not fed to deployable/rule selectors.

| feature class | count | examples |
| --- | --- | --- |
| deployable_gt_free | 41 | reconstruction_score, predicted_edge_margin, invalid_penalty, valence_penalty, source_equal_penalty, zero_edit_penalty, edit_count_predicted, number_changed_edges |
| diagnostic_gt_dependent_or_proxy | 23 | center_mass_ratio, edit_mass_ratio, formed_mass_ratio, broken_mass_ratio, off_center_mass_ratio, top3_center_hit, top5_center_hit, mislocalized_residual_score |
