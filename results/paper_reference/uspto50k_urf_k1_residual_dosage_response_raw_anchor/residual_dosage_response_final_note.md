# Residual Dosage Response Final Note

1. From alpha=0 to alpha=1, the residual moves reconstruction toward GT overall: official `0.0997 -> 0.6441`, edit F1 `0.4998 -> 0.8868`, center F1 `0.6046 -> 0.9418`.
2. Beyond alpha=1, alpha=2 gives official `0.6345` and edit/center F1 `0.8852` / `0.9410`. The 1->2 proxy change is `+0.0011` as alpha=1 minus alpha=2.
3. The most sensitive dosage indicators are official accuracy, edit-pair F1, center-atom F1, GT edit target-error reduction, and edit-edge margin. GT edit target-error reduction changes `+0.0000 -> +0.5143 -> +0.5077` for alpha 0/1/2.
4. Response taxonomy fractions: monotonic `0.0106`, saturating `0.7527`, overshoot `0.0455`, nonresponsive `0.1722`, wrong-direction `0.0190`.
5. Interpretation: Delta z_perp acts as a calibrated local refinement displacement, not a globally amplifiable steering force.
6. Chemistry-facing implication: the natural residual magnitude is best treated as the model-selected refinement dose for the current reaction instance. Scaling it beyond that can move the decoder off its calibrated local path, so oversized residual responses should be treated as less trustworthy model extrapolations rather than stronger chemical evidence.

Caveat: this is a decoder-behavior audit on trusted original USPTO-50K H5 tensors. It should not be over-read as a direct claim about true chemical mechanism.
