# Dosage Reconstruction Score Summary

- `score` is the continuous decoder reconstruction score, not a calibrated probability.
- Crossing is only a boundary proxy under the official rounded/clamped bond-order decode rule.

| edge group | alpha | mean score | target-error reduction | crossing/suppression | edges |
| --- | --- | --- | --- | --- | --- |
| gt_formed_edges | 0 | +0.4922 | +0.0000 | 0.3136 | 12242 |
| gt_formed_edges | 1 | +1.0051 | +0.6721 | 0.9114 | 12242 |
| gt_formed_edges | 2 | +1.0002 | +0.6646 | 0.9083 | 12242 |
| gt_edit_edges | 0 | +0.6111 | +0.0000 | 0.3872 | 16457 |
| gt_edit_edges | 1 | +1.0061 | +0.5143 | 0.9017 | 16457 |
| gt_edit_edges | 2 | +1.0016 | +0.5077 | 0.8971 | 16457 |
| competing_edges | 0 | -0.7734 | +0.0000 | 0.0008 | 1242 |
| competing_edges | 1 | -0.2315 | +0.5419 | 0.8535 | 1242 |
| competing_edges | 2 | -0.2218 | +0.5516 | 0.8639 | 1242 |
| conserved_non_edit_edges | 0 | -0.0030 | +0.0000 | 0.9994 | 135314 |
| conserved_non_edit_edges | 1 | -0.0032 | -0.0001 | 0.9993 | 135314 |
| conserved_non_edit_edges | 2 | -0.0033 | -0.0003 | 0.9991 | 135314 |
