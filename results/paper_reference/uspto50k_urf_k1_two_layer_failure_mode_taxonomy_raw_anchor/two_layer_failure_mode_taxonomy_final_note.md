# Two-Layer Failure Mode Taxonomy Final Note

Conclusion strength: **Moderate**.

1. Feasibility: The two-layer taxonomy is feasible as a model-side proxy audit. It assigns endpoint failures from the existing output-side taxonomy and latent failures from S0/Smid/S1 trajectory, program, residual localization, reconstruction, dosage, and gradient proxies.
2. Endpoint-latent correspondence: yes. The crosstab and joint view give a concrete map from output-side failure labels to transformation-side labels; it should be interpreted as diagnostic association, not chemistry causality.
3. Most common latent modes: anchor_mislocalization (784); residual_insufficiency (256); program_atypicality (154); decoder_realization_failure (148); program_undercommitment (145).
4. Reaction class and bond-bucket differences are summarized in `two_layer_grouped_metrics.csv`; focus groups are shown below when large enough.
5. Chemist-facing modes: residual_mislocalization, residual_misdirection, residual_insufficiency, latent_nonresponsive, and decoder_realization_failure are the most interpretable because they can be tied to centers, competing edges, dosage cards, or reconstruction cards.
6. This supports the claim: the audit records not only whether the model is wrong, but how it is wrong at the endpoint and where the internal S0 -> Smid -> S1 transformation appears to fail.

## Focus Group Snapshot

| group type | group | n | acc | dominant endpoint | dominant latent |
| --- | --- | --- | --- | --- | --- |
| class_3 | class_3 | 567 | 0.563 | competing_edge_failure | decoder_realization_failure |
| class_6 | class_6 | 824 | 0.546 | competing_edge_failure | anchor_mislocalization |
| bond_edit_count_3plus | bond_edit_count_3plus | 1394 | 0.519 | competing_edge_failure | anchor_mislocalization |
| reaction_class | 3 | 567 | 0.563 | competing_edge_failure | decoder_realization_failure |
| reaction_class | 6 | 824 | 0.546 | competing_edge_failure | anchor_mislocalization |
| bond_edit_count_bucket | 3+ | 1394 | 0.519 | competing_edge_failure | anchor_mislocalization |

## Caveats

- Rules are proxy-based automatic diagnostics, not human chemistry labels.
- Assignments are multilabel and overlapping by design.
- Some features, especially S0-specific neighborhood readout and per-sample gradient fields, may be unavailable for subsets.
- Latent failure mode means model-side transformation diagnosis, not real chemical causal mechanism.
- Representative samples should be manually reviewed before using the labels as paper examples.
