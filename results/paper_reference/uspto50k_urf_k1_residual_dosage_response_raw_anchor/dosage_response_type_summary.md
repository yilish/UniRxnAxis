# Dosage Response Type Summary

Rules use the edit/center composite proxy `0.5*edit_pair_f1 + 0.5*center_atom_f1`.

- `monotonic_improver`: clear 0->1 gain, approximately nondecreasing through 0->1, and no meaningful degradation after 1.
- `saturating_improver`: clear 0->1 gain, approximately nondecreasing through 0->1, and alpha 2 stays within a small tolerance of alpha 1.
- `overshoot`: clear 0->1 gain followed by a meaningful 1->2 drop, or best proxy before alpha 1 after an initial gain.
- `nonresponsive`: proxy range is small or no rule above applies cleanly.
- `wrong_direction`: alpha 0->1 decreases the proxy by at least 0.05.

| response type | samples | fraction | gain 0->1 | drop 1->2 |
| --- | --- | --- | --- | --- |
| monotonic_improver | 53 | 0.0106 | +0.4031 | -0.3003 |
| nonresponsive | 862 | 0.1722 | +0.0054 | -0.0026 |
| overshoot | 228 | 0.0455 | +0.4657 | +0.1074 |
| saturating_improver | 3769 | 0.7527 | +0.4566 | +0.0000 |
| wrong_direction | 95 | 0.0190 | -0.4221 | -0.0067 |
