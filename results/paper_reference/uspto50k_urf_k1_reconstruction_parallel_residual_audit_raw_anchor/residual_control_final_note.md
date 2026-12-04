# Residual Control Final Note

## What This Control Tests

The control asks whether `Delta z_perp` works because it is the right structured residual, or whether any same-length perturbation around Smid can produce similar reconstruction gains.

## Result

True `Delta z_perp` improves official accuracy from Smid `0.0997` to `0.6441`. The strongest non-true control reaches `0.1188`.

On decoder-facing edit edges, true residual target-error reduction is `+0.5143` and edit crossing is `0.5217`; best non-true controls are `+0.0266` and `0.0860` respectively.

## Interpretation

This supports the claim that `Delta z_perp` is effective because of structured refinement information, not merely because it adds a vector of similar length to Smid.

The per-token norm control tests hidden-channel direction after matching node residual mass; token shuffle tests atom localization; sample shuffle tests sample-specificity.

## Caveats

These are model-internal decoder reconstruction controls. Decoder bond score remains a continuous reconstruction score, not a calibrated probability, and crossing is tied to official round/clamp decode behavior.
