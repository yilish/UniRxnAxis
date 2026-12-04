# Merged Failure Pattern Analysis

All statements below are model-side proxy diagnostics, not human chemistry labels.

## Direct Questions

- Program endpoint errors -> latent program failures: 0.858 row fraction, rank 1.
- Center/refinement/edge endpoint errors -> latent residual/refinement failures: 0.356 row fraction, rank 2.
- Dosage endpoint errors -> latent dosage failures: 0.886 row fraction, rank 1.
- Nonresponsive endpoint errors -> latent nonresponsive/off-manifold: 0.180 row fraction, rank 3.
- Decoder endpoint errors -> latent decoder realization failures: 0.969 row fraction, rank 1.

## Clean Correspondences

| endpoint | conceptual latent | diagonal frac | top latent | top frac |
| --- | --- | --- | --- | --- |
| Endpoint Program Error | Latent Program / Parallel Failure | 0.858 | Latent Program / Parallel Failure | 0.858 |
| Endpoint Dosage Error | Latent Dosage Failure | 0.886 | Latent Dosage Failure | 0.886 |
| Endpoint Decoder / Exact-Realization Error | Latent Decoder Realization Failure | 0.969 | Latent Decoder Realization Failure | 0.969 |

## Informative Off-Diagonal Correspondences

| endpoint | conceptual latent | diagonal frac | top latent | top frac |
| --- | --- | --- | --- | --- |
| Endpoint Refinement / Edge-Selection Error | Latent Refinement / Residual Failure | 0.356 | Latent Program / Parallel Failure | 0.413 |
| Endpoint Nonresponsive / Collapse | Latent Nonresponsive / Off-Manifold | 0.180 | Latent Refinement / Residual Failure | 0.504 |

## Ambiguous / Mixed Cases

No residual ambiguous cases under the current thresholds.

Interpretation: off-diagonal mass is not a failure of the taxonomy. It is the useful part of the two-layer audit: a local-looking endpoint error can originate upstream in program/anchor formation, while an endpoint mixed case can still have a clear latent-stage explanation.
