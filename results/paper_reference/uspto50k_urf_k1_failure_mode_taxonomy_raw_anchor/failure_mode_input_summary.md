# Failure Mode Input Summary

- Samples: 5007 retro test rows.
- Expected fields available: 65/74; unavailable: 9.
- All inputs are read from existing audit CSV outputs; no retraining, Schneider/TPL, or heavy decode is used.

## Artifact Manifest

| artifact | status | rows |
| --- | --- | --- |
| retro labels | loaded | 5007 |
| official fulltest retro correctness | loaded | 5007 |
| intermediate-state stage_sample_metrics | loaded | 5007 |
| node residual audit features | loaded | 5007 |
| mechanism-card causal k=3 features | missing | 0 |
| reconstruction residual/margin features | loaded | 5007 |
| dosage response features | loaded | 5007 |
| family-program centroid features | loaded | 5007 |

## Unavailable Or Empty Fields

| field | expected source | impact |
| --- | --- | --- |
| node_geometry_risk | node residual audit | optional precomputed risk score |
| suppress_topk_official_drop | mechanism-card causal audit | necessity proxy |
| suppress_topk_edit_drop | mechanism-card causal audit | necessity proxy |
| suppress_topk_formed_drop | mechanism-card causal audit | necessity proxy |
| suppress_topk_center_drop | mechanism-card causal audit | necessity proxy |
| rescue_topk_official_gain | mechanism-card causal audit | sufficiency proxy |
| rescue_topk_edit_gain | mechanism-card causal audit | sufficiency proxy |
| rescue_topk_formed_gain | mechanism-card causal audit | sufficiency proxy |
| rescue_topk_center_gain | mechanism-card causal audit | sufficiency proxy |

## Interpretation

Unavailable fields are retained as NaN in `failure_mode_sample_features.csv`. Rules that require missing fields do not fire from those fields, which lowers assignment confidence instead of forcing a chemical interpretation.