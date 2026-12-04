# Parallel Preconditioning Summary

## Decoded Stages

| Stage | N | Official | Edit F1 | Formed F1 | Center F1 |
| --- | --- | --- | --- | --- | --- |
| s0 | 5007 | 0.0405 | 0.3832 | 0.0684 | 0.4674 |
| smid | 5007 | 0.0997 | 0.4998 | 0.1927 | 0.6046 |
| s1 | 5007 | 0.6441 | 0.8868 | 0.8868 | 0.9418 |

## Edge Scores

| Edge Group | Edges | Samples | S0 Score | Smid Score | S1 Score | TER Parallel | TER Residual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gt_edit_edges | 16457 | 5002 | 0.2391 | 0.4317 | 0.8057 | 0.1611 | 0.5143 |
| gt_formed_edges | 12242 | 4681 | 0.1634 | 0.4922 | 1.0051 | 0.1425 | 0.6721 |
| false_positive_high_score_edges_at_smid | 1241 | 686 | 0.2517 | 0.8049 | 0.2622 | -0.5542 | 0.5423 |

## Rank Metrics

| Edge Group | Stage | Samples | MRR | Top-5 Recall |
| --- | --- | --- | --- | --- |
| gt_edit_edges | s0 | 5002 | 0.0127 | 0.0112 |
| gt_formed_edges | s0 | 4681 | 0.0039 | 0.0000 |
| gt_edit_edges | smid | 5002 | 0.0281 | 0.0330 |
| gt_formed_edges | smid | 4681 | 0.0040 | 0.0003 |
| gt_edit_edges | s1 | 5002 | 0.1941 | 0.2118 |
| gt_formed_edges | s1 | 4681 | 0.3412 | 0.3634 |

## Missing Metrics

- Explicit classifier-threshold margin is not separately available; this script reports target-error reduction as the threshold-consistent margin proxy used by existing reconstruction audits.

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
