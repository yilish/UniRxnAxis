# Endpoint x Latent Failure Crosstab

Counts are multilabel: a sample contributes to every endpoint-latent pair assigned to it.

## Key Correspondences

| endpoint mode | top latent modes |
| --- | --- |
| competing_edge_failure | anchor_mislocalization=473; program_undercommitment=467; wrong_program_commitment=200; program_atypicality=188; residual_overdrive=123 |
| center_mislocalization | residual_mislocalization=396; program_undercommitment=206; residual_insufficiency=183; anchor_mislocalization=162; program_atypicality=137 |
| program_level_failure | program_undercommitment=183; program_atypicality=183; anchor_mislocalization=179; wrong_program_commitment=135; residual_mislocalization=92 |
| nonresponsive | latent_nonresponsive=279; residual_template_like_failure=164; residual_insufficiency=145; residual_mislocalization=115; anchor_mislocalization=112 |
| under_refinement | anchor_mislocalization=77; program_undercommitment=76; wrong_program_commitment=39; program_atypicality=33; latent_nonresponsive=26 |
| refinement_level_failure | residual_insufficiency=622; decoder_realization_failure=403; residual_template_like_failure=365; residual_mislocalization=286; anchor_mislocalization=220 |

The heatmap is row-normalized so each endpoint mode shows its latent-mode composition.
