# Delta Decomposition Space Visualization Summary

- Objects: `delta_z`, `delta_z_parallel`, `delta_z_perp` from the task-adapted endpoint-space cache.
- Each object is embedded separately, so PCA/t-SNE coordinates are comparable within an object, not across objects.
- PCA: direct 2D PCA. t-SNE: PCA(50) -> t-SNE(perplexity=35.0). Generated: `True`.

| Object | Norm Mean | Norm Std | Cos To Mean Mean | Cos To Mean Std / Quantile | PCA PC1 | PCA PC2 |
| --- | --- | --- | --- | --- | --- | --- |
| Delta z | 0.0426 | 0.0198 | 0.5686 | 0.1225 | 0.2632 | 0.1423 |
| Delta z parallel | 0.0290 | 0.0212 | 0.4405 | 0.1438 | 0.2739 | 0.1847 |
| Delta z perp | 0.0292 | 0.0077 | 0.5692 | 0.1786 | 0.2040 | 0.1310 |
| cos(parallel, perp) | mean -0.0000 | std 0.0000 | q05 -0.0000 | q95 0.0000 |  |  |
