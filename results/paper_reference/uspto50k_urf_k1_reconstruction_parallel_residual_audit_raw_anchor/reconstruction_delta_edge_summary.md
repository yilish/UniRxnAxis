# Reconstruction Delta Edge Summary

- Raw deltas are differences in continuous decoder bond score, not probabilities.

- `residual_target_error_reduction` is positive when Smid->S1 moves the score closer to the decoder reconstruction target bond order.

| edge group | parallel raw delta | residual raw delta | residual target-error reduction |
| --- | --- | --- | --- |
| decoder_formed_edge | +0.3288 | +0.5129 | +0.6721 |
| decoder_edit_edge | +0.1926 | +0.3740 | +0.5143 |
| non_edit_active_pair | +0.0009 | -0.0015 | +0.0011 |
| false_positive_high_score_pair_at_smid | +0.5532 | -0.5427 | +0.5423 |
