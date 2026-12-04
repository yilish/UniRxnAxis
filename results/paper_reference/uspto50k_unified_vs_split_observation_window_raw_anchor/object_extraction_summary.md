# Object Extraction Summary

## Comparable objects

| model family | direction/split | parallel/perp available | note | tensor shape |
| --- | --- | --- | --- | --- |
| unified | forward/test | True | Target-based decomposition is defined via g = z_target - S0. S0 source: raw_anchor. | (5007, 256) |
| unified | retro/test | True | Target-based decomposition is defined via g = z_target - S0. S0 source: raw_anchor. | (5007, 256) |
| split-forward-only | forward/test | True | Target-based decomposition is defined via g = z_target - S0. S0 source: raw_anchor. | (5007, 256) |
| split-retro-only | retro/test | True | Target-based decomposition is defined via g = z_target - S0. S0 source: raw_anchor. | (5007, 256) |

## Split-label summary

| split | num samples | num reaction classes | bond bucket counts |
| --- | --- | --- | --- |
| train | 40008 | 10 | {'0': 86, '1': 4299, '2': 24612, '3+': 11011} |
| test | 5007 | 10 | {'0': 5, '1': 539, '2': 3069, '3+': 1394} |

## Test-label verification against legacy unified analysis

| check | value |
| --- | --- |
| matched_legacy_forward_reaction_class | True |
| matched_legacy_forward_bond_edit_count | True |
| matched_legacy_forward_bond_edit_bucket | True |

## Notes

- Unified and split checkpoints all expose the same endpoint-space `S0`, `S1`, `z_target`, and hence `Δz`, `Δz_parallel`, `Δz_perp` can all be computed cleanly.

- The asymmetry is not in object definition but in coordinate comparability: unified forward/retro come from one jointly trained latent space, while split forward/retro come from separately trained directional spaces.

- Pairing uses the native H5 ordering on USPTO-50K train/test, so forward and retro objects are matched by the same reaction index within each split.