# Gradient Input Summary

- Direction: RETRO only.
- Split/source: trusted original USPTO-50K H5 test split at `/home/yshen7/dev/FlowNERF/data/uspto_50k`.
- Checkpoint: `/home/yshen7/dev/FlowNERF/experiments/20260313-164030_urf_joint_v1.1_adapter/flow_nerf_baseline_epoch_1809.pt`.
- Samples analyzed: `1024` representative stratified samples.
- Primary state: `Smid = S0 + Delta z_parallel`; gradient target is decoder-facing endpoint latent `H=Smid`.
- Decoder score: continuous bond reconstruction score from `bond_decoder(..., return_logits=True)`, not a calibrated probability.

| state | tensor | shape | dtype | requires_grad | meaning |
| --- | --- | --- | --- | --- | --- |
| Smid | endpoint_latent_H | 1x128x256 | torch.float32 | True | decoder-facing endpoint latent H = S0 + Delta z_parallel; gradients are d continuous bond score / dH |
| Smid | bond_score | 1x128x128 | torch.float32 | True | continuous decoder bond score from bond_decoder(return_logits=True), not a calibrated probability |
