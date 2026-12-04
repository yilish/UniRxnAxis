# Endpoint x Latent Failure Aligned View

Rows and columns are reordered so the conceptual endpoint -> latent correspondence sits on the marked diagonal.

This diagonal is a diagnostic alignment, not a claim that the diagonal cell is always the largest cell. Off-diagonal mass is informative: it means an endpoint failure is often produced by a different internal failure locus.

## Diagonal Mapping

| endpoint mode | diagonal latent mode | count | row frac | rank in row | top latent mode |
| --- | --- | --- | --- | --- | --- |
| program_level_failure | program_atypicality | 183 | 0.197 | 1 | program_atypicality (183) |
| program_atypical_hard_case | wrong_program_commitment | 58 | 0.162 | 4 | program_atypicality (60) |
| center_mislocalization | residual_mislocalization | 396 | 0.269 | 1 | residual_mislocalization (396) |
| competing_edge_failure | residual_misdirection | 99 | 0.052 | 7 | anchor_mislocalization (473) |
| under_refinement | residual_insufficiency | 17 | 0.056 | 6 | anchor_mislocalization (77) |
| refinement_level_failure | decoder_realization_failure | 403 | 0.153 | 2 | residual_insufficiency (622) |
| overshoot | residual_overdrive | 177 | 0.316 | 1 | residual_overdrive (177) |
| nonresponsive | latent_nonresponsive | 279 | 0.227 | 1 | latent_nonresponsive (279) |
| template_or_prototype_insufficiency | residual_template_like_failure | 0 | 0.000 | 12 | program_undercommitment (102) |
| residual_instability_high_risk | latent_high_risk_untyped | 0 | 0.000 | 12 | residual_mislocalization (394) |
| untyped_proxy_insufficient | latent_high_risk_untyped | 0 | 0.000 | 12 | decoder_realization_failure (53) |

Files:

- `endpoint_latent_failure_aligned_crosstab.csv`: aligned multilabel counts.
- `endpoint_latent_failure_aligned_row_normalized.csv`: aligned row-normalized fractions.
- `endpoint_latent_failure_aligned_diagonal_metrics.csv`: diagonal count/fraction/rank summary.
- `endpoint_latent_failure_aligned_heatmap.png`: row-normalized heatmap with diagonal cells marked.
