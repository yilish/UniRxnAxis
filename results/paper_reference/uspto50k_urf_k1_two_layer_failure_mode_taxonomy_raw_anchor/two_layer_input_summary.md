# Two-Layer Input Summary

- Samples: 5007 retro rows from existing endpoint taxonomy features.
- Available expected fields: 34/35.
- Inputs are existing trusted audit CSV outputs only; no retraining, Schneider/TPL, or heavy decode was run.
- Gradient fields are per-edge outputs aggregated per sample where available; missing gradient support is treated as unavailable.

## Artifact Manifest

| artifact | status | rows | columns_added |
| --- | --- | --- | --- |
| /home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor/failure_mode_sample_features.csv | loaded | 5007 | 194 |
| /home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor/failure_mode_assignments.csv | loaded | 5007 | 9 |
| gradient per-sample aggregates | loaded | 1024 | 12 |
| cycle consistency features | missing_or_empty | 0 | 0 |

## Unavailable Fields

| field | meaning |
| --- | --- |
| cycle_reactant_s1_closure_distance | optional cycle consistency feature |
