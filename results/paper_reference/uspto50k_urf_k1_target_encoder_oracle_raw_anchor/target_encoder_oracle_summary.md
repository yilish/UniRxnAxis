# Target Encoder Oracle Summary

## Setup

- Command: `analysis/readout/target_encoder_oracle_audit.py --output-dir analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_target_encoder_oracle_raw_anchor --s0-source raw_anchor --device cuda --eval-batch-size 128`
- Split: USPTO-50K test; directions: forward and retro.
- S0 convention: `raw_anchor`.
- Variants: `no_update = S0`, `parallel_only = S0 + Delta z_parallel`, `residual_only = S0 + Delta z_perp`, `full = S1`, `target_encoder_oracle = Enc(G_target)`.
- `target_delta_oracle = S0 + (z_target - S0)` is algebraically identical to `target_encoder_oracle`, so it is omitted from the table.

## Metrics

| direction | variant | official | edit F1 | formed F1 | broken F1 | center F1 | delta vs full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| forward | no_update | 0.8694 | 0.4553 | 0.9636 | 0.0644 | 0.5568 | -0.0138 |
| forward | parallel_only | 0.8816 | 0.4611 | 0.9707 | 0.0643 | 0.5617 | -0.0016 |
| forward | residual_only | 0.8802 | 0.4629 | 0.9654 | 0.0651 | 0.5664 | -0.0030 |
| forward | full | 0.8832 | 0.4650 | 0.9692 | 0.0656 | 0.5677 | +0.0000 |
| forward | target_encoder_oracle | 0.8890 | 0.4660 | 0.9781 | 0.0646 | 0.5663 | +0.0058 |
| retro | no_update | 0.0405 | 0.3832 | 0.0684 | 0.8276 | 0.4674 | -0.6036 |
| retro | parallel_only | 0.0997 | 0.4998 | 0.1927 | 0.9690 | 0.6046 | -0.5444 |
| retro | residual_only | 0.6303 | 0.8799 | 0.8761 | 0.9819 | 0.9371 | -0.0138 |
| retro | full | 0.6441 | 0.8868 | 0.8868 | 0.9844 | 0.9418 | +0.0000 |
| retro | target_encoder_oracle | 0.1110 | 0.5082 | 0.2071 | 0.9737 | 0.6138 | -0.5331 |

## Direct Answer

- Forward `full` vs `target_encoder_oracle`: `0.8832` vs `0.8890` (`target - full = +0.0058`).
- Retro `full` vs `target_encoder_oracle`: `0.6441` vs `0.1110` (`target - full = -0.5331`).
- Verdict: `z_target` oracle is not close to `full S1`. This supports the interpretation that `Enc(G_target)` is an alignment/audit reference, not a decoder-executable endpoint program; executable content comes from the learned source-conditioned transformation `T_theta,d(Enc(x))`.

## Interpretation

- If `z_target` oracle is low, the decoder interface should not be described as a general auto-decoder over arbitrary encoder latents.
- If `z_target` oracle is high, the endpoint-parallel weakness is better explained by weak learned progress in the target-reference direction.
