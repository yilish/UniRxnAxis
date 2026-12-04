# Two-Layer Grouped Summary

- Group rows with at least 15 samples: 44.
- Distributions are computed on wrong samples and are multilabel.

## Focus Groups

| group type | group | n | acc | dominant endpoint | dominant latent |
| --- | --- | --- | --- | --- | --- |
| reaction_class | 3 | 567 | 0.563 | competing_edge_failure | decoder_realization_failure |
| reaction_class | 6 | 824 | 0.546 | competing_edge_failure | anchor_mislocalization |
| bond_edit_count_bucket | 3+ | 1394 | 0.519 | competing_edge_failure | anchor_mislocalization |
| class_3 | class_3 | 567 | 0.563 | competing_edge_failure | decoder_realization_failure |
| class_6 | class_6 | 824 | 0.546 | competing_edge_failure | anchor_mislocalization |
| bond_edit_count_3plus | bond_edit_count_3plus | 1394 | 0.519 | competing_edge_failure | anchor_mislocalization |
| program_atypicality_group | high_program_atypicality | 1252 | 0.650 | refinement_level_failure | program_atypicality |
| program_atypicality_group | low_or_mid_program_atypicality | 3755 | 0.642 | refinement_level_failure | anchor_mislocalization |
| residual_norm_group | high_residual_norm | 1909 | 0.584 | competing_edge_failure | anchor_mislocalization |
| residual_norm_group | low_or_mid_residual_norm | 3098 | 0.681 | refinement_level_failure | residual_insufficiency |
| residual_locality_group | diffuse_or_offcenter_residual | 1665 | 0.685 | residual_instability_high_risk | residual_mislocalization |
| residual_locality_group | localized_or_mid_residual | 3342 | 0.624 | refinement_level_failure | anchor_mislocalization |
