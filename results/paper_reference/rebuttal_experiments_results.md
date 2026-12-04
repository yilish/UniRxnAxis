# Rebuttal Experiment Results

## Run identity

- Audited checkpoint: `/home/yshen7/dev/FlowNERF/experiments/20260313-164030_urf_joint_v1.1_adapter/flow_nerf_baseline_epoch_1809.pt`
- Checkpoint SHA-256: `47c8800d85374ef0d6b6f02e7ad30872869b3f7f1eef313dbc7b27de7b91f392`
- Test data: `/home/yshen7/dev/FlowNERF/data/uspto_50k/unirxnflow_50k_test.h5`
- Test data SHA-256: `e381e92bd62f6a6a27ff9198d763ffddb3e5a5659f89235799a1d04d523958b3`
- Split and direction: USPTO-50K test, retro
- Number of test samples: `5007`
- S0 convention: raw unadapted anchor encoder state
- Decoder: frozen
- Bootstrap: `1000` sample-level resamples with replacement, seed `42`; metrics are first reduced to one row per sample.

## Experiment 1 - Decoder-executable reference axis

### Reproduction gate: original z_target axis

All values are means with percentile 95% bootstrap CIs.

| State | Top-1 | Edit F1 | Formed F1 | Center F1 |
| --- | --- | --- | --- | --- |
| `S0` | 0.0405 [0.0352, 0.0455] | 0.3832 [0.3735, 0.3918] | 0.0684 [0.0615, 0.0753] | 0.4674 [0.4568, 0.4772] |
| `Smid` | 0.0997 [0.0915, 0.1083] | 0.4998 [0.4900, 0.5093] | 0.1927 [0.1821, 0.2037] | 0.6046 [0.5947, 0.6141] |
| `S0 + Delta z_perp` | 0.6303 [0.6173, 0.6423] | 0.8799 [0.8716, 0.8874] | 0.8761 [0.8681, 0.8839] | 0.9371 [0.9322, 0.9422] |
| `S1` | 0.6441 [0.6311, 0.6573] | 0.8868 [0.8793, 0.8953] | 0.8868 [0.8784, 0.8943] | 0.9418 [0.9370, 0.9465] |
| `z_target` | 0.1110 [0.1025, 0.1194] | 0.5082 [0.4990, 0.5175] | 0.2071 [0.1962, 0.2176] | 0.6138 [0.6029, 0.6238] |

Gate verdict: **PASS**. The new full-split run reproduces all five specified Table 4 top-1 values to the displayed precision.

Raw outputs:

- `reproduction_gate/target_encoder_oracle_sample_metrics.csv`
- `reproduction_gate/target_encoder_oracle_metrics.csv`
- `reproduction_gate/target_encoder_oracle_summary.md`

### A1 - S1_oracle

Status: **STOP - anchor definition is not instantiated by this checkpoint's computation graph.**

The audited `URFModel` has these relevant paths:

1. The normal decoder endpoint `S1` is computed from the anchor alone by `_run_urf(anchor)` followed by the direction-specific task adapter. Ground truth is not an input to this computation.
2. The ground-truth target encoding is used as the endpoint-alignment loss target.
3. The model's explicit teacher-forced decoder path (`delta_source == "tf"`) sets the endpoint directly to `target_enc`. This is exactly the already-tested `z_target` baseline, which decodes at 0.1110 top-1.

Therefore the phrase "`S1` the model produces under teacher forcing / with GT available" has no distinct tensor definition for this checkpoint:

- If A1 means `target_enc`, A1 duplicates the baseline `z_target` axis.
- If A1 means the normal executable `S1`, then `g' = S1 - S0 = Delta z`; `Smid'` is identically `S1`, residual-only is identically `S0`, and the anchor diagnostic is identically `||anchor-S1|| = 0`, making the control algebraically degenerate.
- Any other A1 (for example, applying the task adapter to `target_enc`) would be a new, author-unspecified state not used by the decoder training path.

Required author clarification: provide the exact tensor construction for A1 in this `URFModel` (including whether the task adapter is applied and what source/target masks are used), or explicitly authorize the algebraically degenerate `anchor = S1` control.

A2 status: skipped as permitted by the specification because no intermediate executable anchor was defined.

A3 status: not run; A1 must be resolved first.

Cross-anchor verdict: unavailable because no distinct decoder-executable anchor was defined.

## Experiment 2 - Decoder-extrapolation control

Status: **NOT RUN**. The hard STOP in Experiment 1 was triggered before decoder fine-tuning.

## Experiment 3 - lambda_align sensitivity

Status: **NOT RUN**. The hard STOP in Experiment 1 was triggered before retraining.

## Experiment 4 - Top-k accuracy

Status: **NOT RUN**. The required candidate enumeration and ranking procedure remains unfilled.

