# USPTO-50K URF K=1 Full-Test Readout Summary

## Setup

- Checkpoint: `20260313-164030_urf_joint_v1.1_adapter`, URF `K=1` with adapter.
- Hidden source: frozen pooled graph embeddings from the existing full-test hidden dumps (`5007` samples).
- `step 0` = direction-conditioned encoder representation; `step 1` = post-URF representation after one rollout step.
- Linear probe: 5-fold cross-validated logistic regression on pooled graph embeddings.

## Reaction Class Probe

| Direction | Step | Accuracy | Balanced Acc | Macro-F1 |
| --- | --- | --- | --- | --- |
| forward | step 0 | 0.8698 | 0.7828 | 0.7944 |
| forward | step 1 | 0.8280 | 0.7021 | 0.7266 |
| retro | step 0 | 0.8222 | 0.7059 | 0.7304 |
| retro | step 1 | 0.7647 | 0.6176 | 0.6539 |

## Interpretation

Across both directions, reaction-class linear separability is lower after the URF step than at the encoder stage. A plausible reading is that the rollout reorganizes features toward task execution and transformation-relevant structure, not toward preserving a linearly separable class code.

## Caution

Lower linear reaction-class probe accuracy does not imply that class information is erased. It only shows that the information is less accessible to a simple linear readout from the pooled representation.