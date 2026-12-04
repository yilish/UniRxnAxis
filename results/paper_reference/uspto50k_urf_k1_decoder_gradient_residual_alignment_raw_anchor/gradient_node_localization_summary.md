# Gradient Node Localization Summary

| metric | mean | median |
| --- | --- | --- |
| gradient mass on center | 0.5897 | 0.5888 |
| Spearman grad_norm vs residual_norm | 0.4549 | 0.4883 |
| top1 grad hit center | 0.9883 |  |
| top3 grad hit center | 1.0000 |  |
| top5 grad hit center | 1.0000 |  |
| top3 grad/residual overlap | 0.6491 |  |

- Node-level gradient is computed for the sum of target-aligned GT edit-edge scores at Smid.
