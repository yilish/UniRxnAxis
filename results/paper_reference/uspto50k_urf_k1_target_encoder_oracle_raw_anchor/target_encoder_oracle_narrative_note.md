# Target Encoder Oracle Narrative Note

## Narrative Risk

The target encoder oracle is below the learned endpoint, so the main narrative risk is treating `Enc(G_target)` as an executable endpoint. The safer account is that it is an alignment reference for decomposing the learned update, while the decoder is calibrated to states produced by the source-conditioned transformation.

## Section 4.2 Replacement Prose

We decompose the learned update using the encoded target only as a reference. Specifically, with raw-anchor `S0 = Enc(G_source)`, we write `g = Enc(G_target) - S0` and split the learned endpoint update `Delta z = S1 - S0` into a component aligned with `g` and a residual component. This construction does not assume that `Enc(G_target)` is itself a decoder-executable endpoint. In a direct oracle audit, decoding `Enc(G_target)` gives forward/retro exact match `0.8890`/`0.1110`, compared with `0.8832`/`0.6441` for the learned endpoint `S1`. Thus the target encoder latent is best interpreted as an alignment reference for measuring update geometry. The executable state is produced by the learned source-conditioned transformation and its task adapter; the residual term captures update content that is not explained by simple alignment with the target-reference direction.

## Appendix Protocol Update

Add this audit to the appendix protocol: decode `S0`, `S0 + Delta z_parallel`, `S0 + Delta z_perp`, `S1`, and `Enc(G_target)` under the raw-anchor convention on the same USPTO-50K test split, reporting official exact match and edit/formed/broken/center proxy metrics for forward and retro.
