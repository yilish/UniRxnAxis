# Joint Forward/Retro Delta Decomposition Visualization Summary

- Coordinates are fit jointly on forward+retro vectors for each object, so forward/retro positions are comparable within the same object panel.
- Objects: `delta_z`, `delta_z_parallel = delta_z - delta_z_perp`, and `delta_z_perp`.
- PCA: direct joint 2D PCA. t-SNE: joint PCA(50) -> t-SNE(perplexity=35.0). Generated: `True`.
- Paired-line plots connect the same `sample_id` across forward and retro for up to `350` sampled pairs per object.
- Probe metrics are computed on original full-dimensional 256-d vectors, not on 2D coordinates.

## Full-Dimensional Probe Metrics

| object | label | classes | accuracy | balanced acc | macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Delta z | bond-edit bucket | 4 | 0.8582 | 0.6641 | 0.6251 |
| Delta z parallel | bond-edit bucket | 4 | 0.6258 | 0.4803 | 0.4510 |
| Delta z perp | bond-edit bucket | 4 | 0.8746 | 0.7288 | 0.6872 |
| Delta z | direction | 2 | 1.0000 | 1.0000 | 1.0000 |
| Delta z parallel | direction | 2 | 0.9709 | 0.9709 | 0.9709 |
| Delta z perp | direction | 2 | 1.0000 | 1.0000 | 1.0000 |
| Delta z | correctness | 2 | 0.6910 | 0.6895 | 0.6431 |
| Delta z parallel | correctness | 2 | 0.6921 | 0.6517 | 0.6261 |
| Delta z perp | correctness | 2 | 0.6930 | 0.6944 | 0.6463 |
| Delta z | reaction class | 10 | 0.7723 | 0.7779 | 0.6751 |
| Delta z parallel | reaction class | 10 | 0.3682 | 0.3921 | 0.2880 |
| Delta z perp | reaction class | 10 | 0.8294 | 0.8402 | 0.7619 |

## Forward/Retro Pair Distances

| object | forward norm | retro norm | F/R L2 mean | F/R cosine mean |
| --- | --- | --- | --- | --- |
| Delta z | 0.0258 | 0.0426 | 0.0467 | 0.1582 |
| Delta z parallel | 0.0086 | 0.0290 | 0.0357 | -0.6815 |
| Delta z perp | 0.0240 | 0.0292 | 0.0305 | 0.3568 |
