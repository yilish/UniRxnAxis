# Adaptive Alpha Oracle Summary

This is a GT-based diagnostic upper bound. It uses official correctness and GT-derived edit/center F1 for tie-breaking, so it is not an deployable selection method.

- Fixed alpha=1 official: `0.6441`.
- Oracle-alpha official: `0.6870`.
- Oracle gain: `+0.0429`.
- Alpha=1 wrong but oracle correct: `215`.
- Alpha=1 correct but at least one other alpha wrong: `2798`.

| best alpha | samples | fraction |
| --- | --- | --- |
| 0 | 102 | 0.0204 |
| 0.25 | 160 | 0.0320 |
| 0.5 | 70 | 0.0140 |
| 0.75 | 38 | 0.0076 |
| 1 | 4521 | 0.9029 |
| 1.25 | 28 | 0.0056 |
| 1.5 | 29 | 0.0058 |
| 2 | 59 | 0.0118 |

## Oracle Gain By Failure Mode

| failure mode | n | rescued | broken | net |
| --- | --- | --- | --- | --- |
| overshoot | 194 | 46 | 0 | 46 |
| under_refinement | 417 | 85 | 0 | 85 |
| nonresponsive | 360 | 32 | 0 | 32 |
| residual_misdirection | 717 | 67 | 0 | 67 |
| program_level_failure | 511 | 42 | 0 | 42 |
| center_mislocalization | 386 | 64 | 0 | 64 |
