# Parallel Control Summary

| Variant | N | Official | Edit F1 | Formed F1 | Center F1 |
| --- | --- | --- | --- | --- | --- |
| true_parallel | 5007 | 0.6441 | 0.8868 | 0.8868 | 0.9418 |
| residual_only | 5007 | 0.6303 | 0.8799 | 0.8761 | 0.9371 |
| anti_parallel | 5007 | 0.3843 | 0.4346 | 0.2219 | 0.6276 |
| random_global_norm_parallel | 5007 | 0.6275 | 0.8782 | 0.8733 | 0.9358 |
| random_per_token_norm_parallel | 5007 | 0.6209 | 0.8694 | 0.8598 | 0.9303 |
| sample_shuffle_parallel | 5007 | 0.6089 | 0.8670 | 0.8593 | 0.9302 |
| same_class_shuffle_parallel | 5007 | 0.5990 | 0.8660 | 0.8579 | 0.9293 |
| token_shuffle_parallel | 5007 | 0.5690 | 0.8528 | 0.8436 | 0.9254 |

## Control Availability

- same_class_shuffle_parallel: available_within_batch.
- same-class within-batch replaced/unchanged/singleton: 4682 / 325 / 39.

## Interpretation

Result supports the parallel-as-calibrated-preconditioner hypothesis: true-residual official gain=+0.0138; true-minus-best-control=+0.0166.

## Full Run Command

```bash
python analysis/readout/parallel_preconditioner_audit.py \
  --checkpoint /home/yshen7/dev/FlowNERF/experiments/20260313-164030_urf_joint_v1.1_adapter/flow_nerf_baseline_epoch_1809.pt \
  --config /home/yshen7/dev/FlowNERF/experiments/20260313-164030_urf_joint_v1.1_adapter/config.yaml \
  --split test \
  --direction retro \
  --output_dir analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_parallel_preconditioner_raw_anchor \
  --batch_size 128 \
  --seed 0 \
  --device cuda \
  --betas -1.0,-0.5,0.0,0.25,0.5,1.0,1.5,2.0
```
