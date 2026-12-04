# Failure Mode Taxonomy Final Note
Conclusion strength: **Moderate for model-side error typing; proxy caveats remain**.

1. We can decompose wrong RETRO predictions into interpretable model-side failure modes using existing transformation, node residual, reconstruction, dosage, and program-atypicality outputs. This supports the phrasing: **not just that the model is wrong, but how it is wrong**.
2. Wrong samples analyzed: `1782`. Untyped proxy-insufficient primary assignments: `70` (`0.0393`). High-confidence assignments: `1405` (`0.7884`).
3. Most common multi-label failure modes among wrong samples:

| mode | count | fraction of wrong |
| --- | --- | --- |
| refinement_level_failure | 1106 | 0.6207 |
| competing_edge_failure | 699 | 0.3923 |
| residual_instability_high_risk | 435 | 0.2441 |
| center_mislocalization | 396 | 0.2222 |
| nonresponsive | 279 | 0.1566 |

4. Most common primary labels among wrong samples:

| primary mode | count | fraction of wrong |
| --- | --- | --- |
| competing_edge_failure | 558 | 0.3131 |
| refinement_level_failure | 483 | 0.2710 |
| center_mislocalization | 304 | 0.1706 |
| program_level_failure | 183 | 0.1027 |
| nonresponsive | 108 | 0.0606 |

5. Reaction class and bond-bucket differences are visible in grouped diagnostics. Dominant per-class modes among the largest wrong-count classes:

| class | n | wrong | accuracy | dominant failure |
| --- | --- | --- | --- | --- |
| 1 | 1516 | 586 | 0.6135 | refinement_level_failure |
| 6 | 824 | 374 | 0.5461 | competing_edge_failure |
| 2 | 1190 | 281 | 0.7639 | center_mislocalization |
| 3 | 567 | 248 | 0.5626 | competing_edge_failure |
| 7 | 462 | 150 | 0.6753 | program_level_failure |
| 9 | 184 | 73 | 0.6033 | competing_edge_failure |
| 4 | 91 | 32 | 0.6484 | competing_edge_failure |
| 8 | 82 | 21 | 0.7439 | competing_edge_failure |
| 5 | 68 | 12 | 0.8235 | untyped_proxy_insufficient |
| 10 | 23 | 5 | 0.7826 | competing_edge_failure |

6. Bond bucket summary:

| bucket | n | wrong | accuracy | dominant failure | edge rate | under-refinement rate |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 539 | 190 | 0.6475 | program_level_failure | 0.4632 | 0.0526 |
| 2 | 3069 | 919 | 0.7006 | refinement_level_failure | 0.0892 | 0.0185 |
| 3+ | 1394 | 670 | 0.5194 | competing_edge_failure | 0.7881 | 0.1194 |

7. Chemist-facing utility is highest for `center_mislocalization`, `competing_edge_failure`, `under_refinement`, `overshoot`, and `nonresponsive`, because these map directly to where the model put residual mass, which edge competition it failed to suppress, or whether the residual dose was too weak/too strong/ineffective.
8. The taxonomy strengthens Residual Mechanism Cards by adding a short diagnostic label and warning layer on top of residual atom, edge, reconstruction, and dosage evidence. The card can now say whether an error is program-level, center-level, edge-competition-level, or dose-response-level.
9. Caveats: labels are automatic proxy rules, not human chemical adjudication; modes overlap; missing fields lower confidence; and representative examples should be reviewed by chemists before being used as final scientific claims.
10. Recommended interpretation: **Moderate** unless examples are manually validated. The taxonomy is useful diagnostic error typing, but assignments remain proxy-based card annotations rather than ground-truth chemical failure classes.