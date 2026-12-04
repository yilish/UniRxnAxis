# Merged Endpoint Taxonomy Rulebook

Endpoint mode is an output-side diagnosis: what kind of wrong final RETRO output the model produced.

| merged endpoint mode | compression rule |
| --- | --- |
| Endpoint Program Error | program_level_failure, program_atypical_hard_case, template_or_prototype_insufficiency; untyped_proxy_insufficient only when latent evidence is program-related. |
| Endpoint Refinement / Edge-Selection Error | competing_edge_failure, refinement_level_failure, center_mislocalization; residual_instability_high_risk when local/refinement-related. |
| Endpoint Dosage Error | under_refinement, overshoot, or residual_instability_high_risk with explicit dosage evidence. |
| Endpoint Nonresponsive / Collapse | nonresponsive, invalid/source_equal/zero_edit flags, or severe residual instability with a flat/nonresponsive path. |
| Endpoint Decoder / Exact-Realization Error | decoder_realization_failure if present, or untyped_proxy_insufficient with high latent/proxy quality but exact output miss. |
| Endpoint Mixed / Ambiguous | Retained when endpoint labels do not identify a reliable stage-level class. |

Primary mode is chosen by evidence count with a fixed priority for ties; all merged modes are retained.
