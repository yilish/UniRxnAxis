# Failure Mode Assignment Summary

- Retro samples: 5007.
- Official wrong samples: 1782.
- Official correct samples: 3225.

## Multi-label Failure Mode Rates Among Wrong Samples

| failure mode | wrong count | wrong fraction |
| --- | --- | --- |
| program_level_failure | 183 | 0.1027 |
| center_mislocalization | 396 | 0.2222 |
| competing_edge_failure | 699 | 0.3923 |
| under_refinement | 107 | 0.0600 |
| overshoot | 177 | 0.0993 |
| nonresponsive | 279 | 0.1566 |
| refinement_level_failure | 1106 | 0.6207 |
| template_or_prototype_insufficiency | 116 | 0.0651 |
| program_atypical_hard_case | 60 | 0.0337 |
| residual_instability_high_risk | 435 | 0.2441 |
| untyped_proxy_insufficient | 70 | 0.0393 |

## Primary Failure Mode Distribution

| primary failure mode | count | fraction of wrong |
| --- | --- | --- |
| competing_edge_failure | 558 | 0.3131 |
| refinement_level_failure | 483 | 0.2710 |
| center_mislocalization | 304 | 0.1706 |
| program_level_failure | 183 | 0.1027 |
| nonresponsive | 108 | 0.0606 |
| untyped_proxy_insufficient | 70 | 0.0393 |
| template_or_prototype_insufficiency | 37 | 0.0208 |
| overshoot | 29 | 0.0163 |
| under_refinement | 9 | 0.0051 |
| residual_instability_high_risk | 1 | 0.0006 |

## Correct-Sample Diagnostic Warnings

| warning | correct count | correct fraction |
| --- | --- | --- |
| correct_but_diffuse | 1140 | 0.3535 |
| correct_but_program_atypical | 814 | 0.2524 |
| correct_but_low_margin | 317 | 0.0983 |

## Notes

Assignments are multi-label and proxy-based. `primary_failure_mode` is only a priority-ordered summary; `all_failure_modes` should be used for mechanism-card warnings and overlap analysis.