# Merged Failure Input Summary

- Samples: 5007 RETRO test rows.
- Wrong samples: 1782.
- Inputs are existing trusted USPTO-50K audit CSV outputs only.
- No retraining, Schneider/TPL baseline, or heavy decode was run.
- Labels are model-side proxy diagnostics, not human chemistry labels.

## Artifact Manifest

| artifact | rows | columns | note |
| --- | --- | --- | --- |
| analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor/failure_mode_assignments.csv | 5007 | 13 | output-side endpoint failure labels |
| analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor/failure_mode_sample_features.csv | 5007 | 194 | endpoint aggregate features |
| analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_two_layer_failure_mode_taxonomy_raw_anchor/two_layer_failure_assignments.csv | 5007 | 18 | latent failure labels |
| analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_two_layer_failure_mode_taxonomy_raw_anchor/two_layer_sample_features.csv | 5007 | 219 | latent and endpoint aggregate features |

## Field Coverage

| field | nonnull | missing |
| --- | --- | --- |
| sample_id | 5007 | 0 |
| official_correct | 5007 | 0 |
| reaction_class | 5007 | 0 |
| bond_edit_count | 5007 | 0 |
| bond_edit_count_bucket | 5007 | 0 |
| primary_failure_mode | 1782 | 3225 |
| all_failure_modes | 1782 | 3225 |
| confidence_of_assignment | 5007 | 0 |
| primary_latent_failure_mode | 1782 | 3225 |
| all_latent_failure_modes | 1782 | 3225 |
| latent_assignment_confidence | 5007 | 0 |
| s0_edit_pair_f1 | 5007 | 0 |
| smid_edit_pair_f1 | 5007 | 0 |
| s1_edit_pair_f1 | 5007 | 0 |
| s0_center_atom_f1 | 5007 | 0 |
| smid_center_atom_f1 | 5007 | 0 |
| s1_center_atom_f1 | 5007 | 0 |
| s0_formed_f1 | 5007 | 0 |
| smid_formed_f1 | 5007 | 0 |
| s1_formed_f1 | 5007 | 0 |
| program_atypicality | 5007 | 0 |
| residual_norm | 5007 | 0 |
| center_mass_ratio | 5007 | 0 |
| residual_entropy | 5007 | 0 |
| response_type | 5007 | 0 |
| best_alpha | 5007 | 0 |
| alpha1_vs_best_proxy_gap | 5007 | 0 |
| invalid_output | 5007 | 0 |
| source_equal_output | 5007 | 0 |
| zero_edit_output | 5007 | 0 |
| decoder_confidence_margin | 0 | 5007 |
| s1_edit_score_margin | 5002 | 5 |
| wrong_edge_crossing_proxy | 686 | 4321 |
| residual_edit_target_error_reduction | 5002 | 5 |
