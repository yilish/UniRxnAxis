# Adaptive Alpha Failure Mode Analysis

- Overshoot is alpha-correctable when lower dosage removes residual overdrive.
- Under-refinement is alpha-correctable when higher dosage completes an otherwise plausible local edit.
- Nonresponsive, program-level, center-mislocalized, and residual-misdirected cases are expected to have lower rescue because changing scalar magnitude does not change the latent program or residual direction.
- Directional check: oracle rescues `52` overshoot samples with `alpha < 1`, and `45` under-refinement samples with `alpha > 1`.
- Directional check for tuned hybrid: `5` overshoot rescues with `alpha < 1`, `2` under-refinement rescues with `alpha > 1`.

| failure mode | n | oracle rescued | oracle net | hybrid rescued | hybrid net |
| --- | --- | --- | --- | --- | --- |
| overshoot | 177 | 54 | 54 | 6 | 6 |
| under_refinement | 715 | 132 | 132 | 4 | 4 |
| nonresponsive | 292 | 23 | 23 | 1 | 1 |
| residual_misdirection | 721 | 73 | 73 | 8 | 8 |
| program_level_failure | 369 | 65 | 65 | 4 | 4 |
| center_mislocalization | 396 | 79 | 79 | 4 | 4 |
