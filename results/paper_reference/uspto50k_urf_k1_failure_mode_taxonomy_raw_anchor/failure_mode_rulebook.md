# Failure Mode Rulebook

This taxonomy is model-side diagnostic error typing. It is not a human chemical mechanism adjudication.

Threshold convention: low = bottom 25%, very_low = bottom 10%, high = top 25%, very_high = top 10% of available retro test sample values.
Tie handling: when the low cutoff equals the observed maximum, `low` uses `< q25` so perfect F1 values are not treated as low merely because the distribution is saturated.

## Quantile Thresholds

| feature | n | q10 | q25 low | q75 high | q90 very high |
| --- | --- | --- | --- | --- | --- |
| smid_edit_pair_f1 | 5007 | 0.0000 | 0.1292 | 0.6667 | 1.0000 |
| smid_center_atom_f1 | 5007 | 0.0000 | 0.3077 | 0.8000 | 1.0000 |
| s1_edit_pair_f1 | 5007 | 0.4000 | 1.0000 | 1.0000 | 1.0000 |
| s1_center_atom_f1 | 5007 | 0.8000 | 1.0000 | 1.0000 | 1.0000 |
| s1_formed_f1 | 5007 | 0.4000 | 1.0000 | 1.0000 | 1.0000 |
| s1_minus_smid_edit_pair_f1 | 5007 | 0.0000 | 0.1818 | 0.6000 | 1.0000 |
| s1_minus_smid_center_atom_f1 | 5007 | 0.0000 | 0.2000 | 0.5000 | 1.0000 |
| residual_edit_center_gain | 5007 | 0.0000 | 0.2667 | 0.5303 | 1.0000 |
| center_mass_ratio | 5007 | 0.1730 | 0.2038 | 0.4000 | 0.5896 |
| off_center_mass_ratio | 5007 | 0.4104 | 0.6000 | 0.7962 | 0.8270 |
| residual_entropy | 5007 | 0.9342 | 0.9501 | 0.9741 | 0.9794 |
| mislocalized_residual_score | 5007 | 0.3838 | 0.5699 | 0.7752 | 0.8081 |
| combined_residual_instability_score | 5007 | 1.7549 | 2.1491 | 2.5664 | 2.6317 |
| competing_edge_suppression_rate | 686 | -0.1608 | 0.2962 | 0.7595 | 0.9319 |
| wrong_edge_residual_crossing_rate | 686 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| s1_edit_score_margin | 5002 | -1.0034 | -0.0128 | -0.0067 | -0.0061 |
| s1_top_non_gt_edit_magnitude | 5007 | 0.0026 | 0.0027 | 0.0033 | 0.6106 |
| proxy_alpha1 | 5007 | 0.5833 | 1.0000 | 1.0000 | 1.0000 |
| alpha1_vs_best_proxy_gap | 5007 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| residual_norm | 5007 | 0.2571 | 0.2840 | 0.4059 | 0.5779 |
| delta_z_perp_norm | 5007 | 0.0228 | 0.0246 | 0.0321 | 0.0391 |
| delta_z_perp_parallel_norm_ratio | 5007 | 0.6215 | 1.0383 | 1.7260 | 2.2976 |
| program_atypicality | 5007 | 0.3055 | 0.3586 | 0.5584 | 0.7023 |
| family_program_centroid_distance | 5007 | 0.3055 | 0.3586 | 0.5584 | 0.7023 |
| true_perp_control_edit_pair_f1 | 5007 | 0.4000 | 1.0000 | 1.0000 | 1.0000 |
| same_class_bucket_control_edit_pair_f1 | 5007 | 0.0000 | 0.2222 | 0.7778 | 0.8889 |
| true_minus_same_class_bucket_edit_pair_f1 | 5007 | 0.0000 | 0.1111 | 0.5556 | 0.9394 |
| true_perp_control_center_atom_f1 | 5007 | 0.8000 | 1.0000 | 1.0000 | 1.0000 |
| same_class_bucket_control_center_atom_f1 | 5007 | 0.0000 | 0.4444 | 0.8667 | 0.9333 |
| true_minus_same_class_bucket_center_atom_f1 | 5007 | 0.0000 | 0.1333 | 0.4286 | 0.8000 |

## Multi-label Rules

1. `program_level_failure`: S1/full is wrong, Smid edit or center F1 is low, and program atypicality/centroid distance is high.
2. `refinement_level_failure`: S1/full is wrong, Smid edit and center quality are not low, but S1 quality or Smid-to-S1 gain is low.
3. `center_mislocalization`: S1/full is wrong and residual mass/top-k atoms point away from the true center.
4. `competing_edge_failure`: S1/full is wrong and at least two edge-competition proxies fire: weak suppression, high wrong-edge crossing, high wrong-edge score, or low edit margin.
5. `under_refinement`: S1/full is wrong, alpha=1 quality remains low, and higher dose or monotonic response suggests the residual did not push far enough.
6. `overshoot`: S1/full is wrong, dosage response is overshoot, and best alpha is below 1 or alpha=1 is worse than a lower dose.
7. `nonresponsive`: S1/full is wrong, dosage response is nonresponsive, and the stage/alpha path is low or flat.
8. `template_or_prototype_insufficiency`: S1/full is wrong, true sample residual controls are strong, but same-class/bucket residual controls are weak.
9. `program_atypical_hard_case`: S1/full is wrong, program atypicality is very high, residual norm is high, and Smid quality is low.
10. `residual_instability_high_risk`: S1/full is wrong and at least two instability proxies fire: high entropy, high off-center mass, low margin, high mislocalized score, or high combined instability proxy.

Correct samples can receive card warnings: `correct_but_diffuse`, `correct_but_program_atypical`, or `correct_but_low_margin`. These are not failure labels.