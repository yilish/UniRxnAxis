# Geometry Summary

## Setup

- Objects analyzed: forward/retro `S0`, `S1`, `Δz`, `Δz_perp` on the full USPTO-50K test split (`5007` samples).

- Global geometry uses the covariance spectrum of centered features.

- Effective rank: `exp(H(p))`, where `p_i = λ_i / sum_j λ_j`.

- Participation ratio: `(sum_i λ_i)^2 / sum_i λ_i^2`.

- Local intrinsic dimension uses the Levina-Bickel kNN MLE estimator with `k=20`: `m(x)^-1 = (1/(k-1)) * sum_j log(T_k(x)/T_j(x))`.

## Core Metrics

| object | eff_rank | participation_ratio | top1/trace | top10/trace | mean_local_ID |
| --- | --- | --- | --- | --- | --- |
| forward S0 | 26.94 | 8.15 | 0.3271 | 0.6265 | 18.79 |
| forward S1 | 8.21 | 3.07 | 0.5585 | 0.8653 | 12.60 |
| retro S0 | 21.63 | 9.98 | 0.2088 | 0.7486 | 17.73 |
| retro S1 | 11.25 | 5.66 | 0.2996 | 0.8603 | 13.22 |
| forward Δz | 58.69 | 33.16 | 0.0964 | 0.4469 | 21.17 |
| forward Δz_perp | 62.56 | 36.21 | 0.0902 | 0.4216 | 24.10 |
| retro Δz | 21.76 | 8.78 | 0.2632 | 0.7336 | 19.23 |
| retro Δz_perp | 38.00 | 14.31 | 0.2040 | 0.5718 | 20.59 |

## Answers

- `forward S1` shows geometric compaction/collapse. From `S0 -> S1`, effective rank changes `26.94 -> 8.21`, participation ratio `8.15 -> 3.07`, and top-1 variance share `0.3271 -> 0.5585`; mean local ID drops `18.79 -> 12.60`. That is a strong collapse-like endpoint geometry.

- `retro S1` shows geometric compaction/collapse. From `S0 -> S1`, effective rank changes `21.63 -> 11.25`, participation ratio `9.98 -> 5.66`, and top-1 variance share `0.2088 -> 0.2996`; mean local ID drops `17.73 -> 13.22`. That is a strong collapse-like endpoint geometry.

- `Δz_perp` occupies a much richer subspace than the full `Δz` in both directions. Forward: effective rank `58.69 -> 62.56`, mean local ID `21.17 -> 24.10`. Retro: effective rank `21.76 -> 38.00`, mean local ID `19.23 -> 20.59`. This supports the idea that the parallel update is low-dimensional commitment, while the residual carries higher-dimensional steering structure.

- The geometry therefore supports `commitment + steering` better than either a pure collapse story or a pure isotropic reorganization story. The shared update direction is low-rank and anisotropic; the residual is much broader.

- The retro geometry only partially explains why the residual is more functionally important there. Retro does **not** have the larger residual subspace globally; forward `Δz_perp` is actually broader by these rank-like metrics. What retro does show is that `S1` itself stays less collapsed than forward `S1`, which is consistent with a decode path that remains more sensitive to structured residual steering.

- Grouped local-ID summaries by final correctness are not especially clean. For `Δz_perp`, wrong samples have slightly higher local ID than correct samples in both directions (forward `26.20` vs `23.82`, retro `21.80` vs `19.92`), so local dimensionality alone should not be read as a success signal.

- Geometry should be treated as supporting evidence only: higher effective dimension does not by itself imply more semantic richness or better chemistry.