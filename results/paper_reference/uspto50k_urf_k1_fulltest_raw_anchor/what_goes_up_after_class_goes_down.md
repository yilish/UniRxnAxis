# What Goes Up After Class Goes Down?

## Reaction Class

- `forward` reaction-class macro-F1 changes from `0.7944` to `0.7266`.
- `retro` reaction-class macro-F1 changes from `0.7304` to `0.6539`.

## Which Signals Go Up?

- No probed signal shows a clear step-1 increase in macro-F1 on this K=1 checkpoint.

## Bond-Edit / Correctness Alignment

- Bond-edit label balance (`1/2/3+`, edit-only): `{'1': 539, '2': 3069, '3+': 1394}`.
- Forward final-correctness balance (`oracle-target-support`): `{0: 585, 1: 4422}`.
- Retro final-correctness balance (`official blind retro`): `{0: 1782, 1: 3225}`.
- `formed_broken_signature`: skipped: least-populated signature class has <2 samples.
- `forward`: bond-edit probe goes down (-0.0641), final-correctness balanced accuracy goes down (-0.0367).
- `retro`: bond-edit probe goes down (-0.0342), final-correctness balanced accuracy goes down (-0.0197).

## Takeaway

On this K=1 checkpoint, step 1 clearly reduces linear reaction-class accessibility. Whether it becomes more aligned with edit or correctness depends on the label: this needs to be read from the probe deltas above, not assumed from the class drop alone.