# Adaptive Alpha Failure Mode Analysis

- Overshoot is alpha-correctable when lower dosage removes residual overdrive.
- Under-refinement is alpha-correctable when higher dosage completes an otherwise plausible local edit.
- Nonresponsive, program-level, center-mislocalized, and residual-misdirected cases are expected to have lower rescue because changing scalar magnitude does not change the latent program or residual direction.
- Directional check: oracle rescues `44` overshoot samples with `alpha < 1`, and `33` under-refinement samples with `alpha > 1`.
- Directional check for tuned hybrid: `4` overshoot rescues with `alpha < 1`, `2` under-refinement rescues with `alpha > 1`.

| failure mode | n | oracle rescued | oracle net | hybrid rescued | hybrid net |
| --- | --- | --- | --- | --- | --- |
| overshoot | 194 | 46 | 46 | 5 | 5 |
| under_refinement | 417 | 85 | 85 | 5 | 5 |
| nonresponsive | 360 | 32 | 32 | 2 | 2 |
| residual_misdirection | 717 | 67 | 67 | 10 | 10 |
| program_level_failure | 511 | 42 | 42 | 6 | 6 |
| center_mislocalization | 386 | 64 | 64 | 5 | 5 |
