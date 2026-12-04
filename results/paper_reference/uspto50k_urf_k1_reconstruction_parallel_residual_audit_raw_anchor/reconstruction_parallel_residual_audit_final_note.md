# Reconstruction Parallel/Residual Audit Final Note

## Scope

- Dataset scope: full trusted RETRO test split. Frozen checkpoint, official decoder/eval path, trusted original USPTO-50K H5 only.

- Main evidence is RETRO reconstruction. No Schneider/TPL and no retraining.

## Answers

1. Parallel stage: on decoder-facing edit edges, mean raw score delta is `+0.1926` and target-error reduction is `+0.1611`. This is the reconstruction-level pre-activation/program signal.

2. Residual stage: on decoder-facing edit edges, mean raw score delta is `+0.3740` and target-error reduction is `+0.5143`. Decoder-formed residual crossing rate is `0.6054`; decoder-edit crossing rate is `0.5217`.

3. Correct vs wrong: `reconstruction_correct_wrong_metrics.csv` separates whether residual target-error reduction concentrates on GT decoder edits or on non-GT high-score candidates. Wrong-edge residual crossing rate is `0.0004` and competing-edge suppression rate is `0.8525`.

4. Program/refinement story: if Smid improves broad decoder edit/center scores while S1 further reduces target error or crosses rounded decode boundaries, the latent decomposition is visible at reconstruction score level. The CSVs keep both raw-score deltas and target-error reductions so this can be checked without treating scores as calibrated probabilities.

5. Chemist-facing readout: cards list which bonds were pre-activated at Smid, which bonds crossed or moved closest to target order in the residual stage, which competing edges were suppressed, and which wrong local structures residual pushed in failed predictions.

## Caveats

- Decoder bond score is a continuous reconstruction score, not a calibrated probability or softmax bond-class logit.

- Crossing depends on the official rounded/clamped decode logic used here as a decision-boundary proxy.

- This is model-internal reconstruction causality, not a wet-lab chemical mechanism claim.

- If class logits are unavailable, this remains a continuous-score/proxy-level audit.
