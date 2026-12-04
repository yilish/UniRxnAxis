# Gradient Finite-Difference Summary

- Finite differences use `Smid + eps * normalized(direction)`.
- Correlations compare local gradient unit directional derivative against finite-difference delta divided by epsilon.

| direction | eps | raw corr GT | target-aligned corr GT | suppression corr competitor |
| --- | --- | --- | --- | --- |
| parallel | 0.05 | 0.9215 | 0.9197 | 0.9113 |
| parallel | 0.1 | 0.8071 | 0.8036 | 0.8385 |
| perp | 0.05 | 0.6319 | 0.6217 | 0.5550 |
| perp | 0.1 | 0.4282 | 0.4092 | 0.3988 |
| random | 0.05 | 0.9927 | 0.9927 | 0.9783 |
| random | 0.1 | 0.9533 | 0.9533 | 0.9323 |
