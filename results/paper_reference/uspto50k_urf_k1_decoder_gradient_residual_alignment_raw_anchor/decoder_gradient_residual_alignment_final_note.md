# Decoder Gradient Residual Alignment Final Note

- Scope: RETRO only, trusted USPTO-50K H5, `1024` representative subset samples.
- Score definition: continuous decoder bond reconstruction score from `bond_decoder(..., return_logits=True)`, not a calibrated probability.

1. GT edit-edge target-aligned unit directional derivative at Smid: perp `+0.8826`, parallel `+0.1611`, random `+0.0003`.
2. GT formed-edge perp derivative `+1.0401`; GT broken-edge target-aligned perp derivative `+0.4740`.
3. Competing non-GT edge suppression-aligned perp derivative `-0.4104`.
4. Mean cosine grad/perp on GT edit edges: `+0.0538`; grad/parallel `+0.0088`; grad/random `+0.0003`.
5. Finite-difference sanity for perp on GT edit edges: correlation between target-aligned gradient derivative and FD/eps `0.5202`.
6. Node localization: mean GT-edit gradient mass on reaction-center atoms `0.5897`; mean Spearman between node grad norm and Delta z_perp norm `0.4549`.

Interpretation: At Smid, Delta z_perp has positive local decoder-gradient alignment for GT edit scores and is stronger than a random norm-matched direction.

Caveat: this is model-internal gradient causality at the decoder-facing latent, not a wet-lab mechanism claim.
