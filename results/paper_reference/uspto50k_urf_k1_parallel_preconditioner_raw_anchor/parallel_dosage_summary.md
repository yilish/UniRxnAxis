# Fixed-Residual Parallel Dosage Summary

| beta | N | Official | Edit F1 | Formed F1 | Center F1 |
| --- | --- | --- | --- | --- | --- |
| -1.0 | 5007 | 0.3843 | 0.4346 | 0.2219 | 0.6276 |
| -0.5 | 5007 | 0.5482 | 0.7101 | 0.5816 | 0.8242 |
| 0.0 | 5007 | 0.6303 | 0.8799 | 0.8761 | 0.9371 |
| 0.25 | 5007 | 0.6415 | 0.8867 | 0.8879 | 0.9416 |
| 0.5 | 5007 | 0.6423 | 0.8870 | 0.8877 | 0.9413 |
| 1.0 | 5007 | 0.6441 | 0.8868 | 0.8868 | 0.9418 |
| 1.5 | 5007 | 0.6425 | 0.8885 | 0.8879 | 0.9429 |
| 2.0 | 5007 | 0.6431 | 0.8880 | 0.8872 | 0.9428 |

## Acceptance Checks

- beta=0 residual-only official=0.6303; previous reference=0.6149; diff=+0.0154.
- beta=1 full-S1 official=0.6441; previous reference=0.6441; diff=-0.0000.
- Smid official=0.0997; previous reference=0.1242; diff=-0.0245.
- Evaluated samples: 5007; skipped samples: 0; degenerate g count: 0.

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
