# Delta Decomposition Space Visualization Summary

- Objects: `delta_z`, `delta_z_parallel`, `delta_z_perp` from the task-adapted endpoint-space cache.
- Each object is embedded separately, so PCA/t-SNE coordinates are comparable within an object, not across objects.
- PCA: direct 2D PCA. t-SNE: PCA(50) -> t-SNE(perplexity=35.0). Generated: `True`.
- Plot titles report full-dimensional 5-fold logistic probe metrics for the label used in that panel. These are computed on the original 256-d vectors, not on the 2D visualization coordinates.

| Object | Norm Mean | Norm Std | Cos To Mean Mean | Cos To Mean Std / Quantile | PCA PC1 | PCA PC2 |
| --- | --- | --- | --- | --- | --- | --- |
| Delta z | 0.0426 | 0.0198 | 0.5686 | 0.1225 | 0.2632 | 0.1423 |
| Delta z parallel | 0.0290 | 0.0212 | 0.4405 | 0.1438 | 0.2739 | 0.1847 |
| Delta z perp | 0.0292 | 0.0077 | 0.5692 | 0.1786 | 0.2040 | 0.1310 |
| cos(parallel, perp) | mean -0.0000 | std 0.0000 | q05 -0.0000 | q95 0.0000 |  |  |

## Full-Dimensional Classification Metrics

| object | label | classes | dim | accuracy | balanced acc | macro-F1 | weighted-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Delta z | bond-edit bucket | 4 | 256 | 0.9237 | 0.6812 | 0.6697 | 0.9251 |
| Delta z parallel | bond-edit bucket | 4 | 256 | 0.9497 | 0.8534 | 0.7469 | 0.9517 |
| Delta z perp | bond-edit bucket | 4 | 256 | 0.9363 | 0.6892 | 0.6848 | 0.9371 |
| Delta z | correctness | 2 | 256 | 0.9892 | 0.8217 | 0.7518 | 0.9904 |
| Delta z parallel | correctness | 2 | 256 | 0.9832 | 0.7840 | 0.6823 | 0.9862 |
| Delta z perp | correctness | 2 | 256 | 0.9870 | 0.7860 | 0.7141 | 0.9886 |
| Delta z | reaction class | 10 | 256 | 0.8382 | 0.7698 | 0.7500 | 0.8412 |
| Delta z parallel | reaction class | 10 | 256 | 0.8949 | 0.8391 | 0.8199 | 0.8966 |
| Delta z perp | reaction class | 10 | 256 | 0.8832 | 0.8209 | 0.8162 | 0.8843 |
