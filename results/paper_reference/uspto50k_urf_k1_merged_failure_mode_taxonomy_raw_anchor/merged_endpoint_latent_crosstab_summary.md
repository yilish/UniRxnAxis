# Merged Endpoint x Latent Crosstab Summary

Rows are merged endpoint modes; columns are merged latent modes. The heatmap is row-normalized and marks the conceptual diagonal.

## Top Latent Modes Per Endpoint

| endpoint mode | row n | top latent modes | diagonal row frac | diagonal rank |
| --- | --- | --- | --- | --- |
| Endpoint Program Error | 226 | Latent Program / Parallel Failure (194, 0.858); Latent Dosage Failure (29, 0.128); Latent Decoder Realization Failure (3, 0.013) | 0.858 | 1 |
| Endpoint Refinement / Edge-Selection Error | 1217 | Latent Program / Parallel Failure (503, 0.413); Latent Refinement / Residual Failure (433, 0.356); Latent Dosage Failure (124, 0.102) | 0.356 | 2 |
| Endpoint Dosage Error | 35 | Latent Dosage Failure (31, 0.886); Latent Program / Parallel Failure (4, 0.114) | 0.886 | 1 |
| Endpoint Nonresponsive / Collapse | 272 | Latent Refinement / Residual Failure (137, 0.504); Latent Program / Parallel Failure (80, 0.294); Latent Nonresponsive / Off-Manifold (49, 0.180) | 0.180 | 3 |
| Endpoint Decoder / Exact-Realization Error | 32 | Latent Decoder Realization Failure (31, 0.969); Latent Refinement / Residual Failure (1, 0.031) | 0.969 | 1 |
| Endpoint Mixed / Ambiguous | 0 |  | NA | NA |

## Dominant Off-Diagonal Patterns

| endpoint mode | top off-diagonal latent mode | count | row fraction |
| --- | --- | --- | --- |
| Endpoint Program Error | Latent Dosage Failure | 29 | 0.128 |
| Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure | 503 | 0.413 |
| Endpoint Dosage Error | Latent Program / Parallel Failure | 4 | 0.114 |
| Endpoint Nonresponsive / Collapse | Latent Refinement / Residual Failure | 137 | 0.504 |
| Endpoint Decoder / Exact-Realization Error | Latent Refinement / Residual Failure | 1 | 0.031 |
