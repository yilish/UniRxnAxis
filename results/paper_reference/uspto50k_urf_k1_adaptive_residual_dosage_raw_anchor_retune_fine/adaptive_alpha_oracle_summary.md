# Adaptive Alpha Oracle Summary

This is a GT-based diagnostic upper bound. It uses official correctness and GT-derived edit/center F1 for tie-breaking, so it is not an deployable selection method.

- Fixed alpha=1 official: `0.6441`.
- Oracle-alpha official: `0.6934`.
- Oracle gain: `+0.0493`.
- Alpha=1 wrong but oracle correct: `247`.
- Alpha=1 correct but at least one other alpha wrong: `2812`.

| best alpha | samples | fraction |
| --- | --- | --- |
| 0 | 35 | 0.0070 |
| 0.125 | 118 | 0.0236 |
| 0.25 | 127 | 0.0254 |
| 0.375 | 52 | 0.0104 |
| 0.5 | 35 | 0.0070 |
| 0.625 | 26 | 0.0052 |
| 0.75 | 15 | 0.0030 |
| 0.875 | 23 | 0.0046 |
| 1 | 4457 | 0.8902 |
| 1.125 | 19 | 0.0038 |
| 1.25 | 9 | 0.0018 |
| 1.375 | 22 | 0.0044 |
| 1.5 | 8 | 0.0016 |
| 1.75 | 26 | 0.0052 |
| 2 | 35 | 0.0070 |

## Oracle Gain By Failure Mode

| failure mode | n | rescued | broken | net |
| --- | --- | --- | --- | --- |
| overshoot | 177 | 54 | 0 | 54 |
| under_refinement | 715 | 132 | 0 | 132 |
| nonresponsive | 292 | 23 | 0 | 23 |
| residual_misdirection | 721 | 73 | 0 | 73 |
| program_level_failure | 369 | 65 | 0 | 65 |
| center_mislocalization | 396 | 79 | 0 | 79 |
