# Diagnostic Payoff Section Draft

## 4.6 Failure diagnosis
We use the mechanism audit to separate endpoint symptoms from inferred latent-stage failures. Endpoint modes describe what went wrong in the output; latent modes describe where the learned transformation appears to fail. In the merged 4+1 taxonomy, the conceptual diagonal is strong but not trivial: Program -> Program has row fraction `0.877`, Dosage -> Dosage `0.694`, and Decoder -> Decoder `0.619`, with mean diagonal around `0.544`.

The off-diagonal patterns are as informative as the diagonals. Endpoint Refinement / Edge-Selection Error maps most often to Latent Program / Parallel Failure (`0.399`), indicating that some apparent local edit mistakes originate upstream. Endpoint Nonresponsive / Collapse maps most often to Latent Refinement / Residual Failure (`0.681`), suggesting that flat endpoint behavior may reflect failed residual realization rather than only off-manifold decoding. These are proxy-based diagnostic labels, not human chemistry annotations.

## 4.7 Adaptive alpha and top-k as appendix-support
Adaptive alpha is a weak-control diagnostic. The oracle alpha upper bound improves official retro accuracy from `0.6441` to `0.6902`, but the GT-free selector reaches only `0.6481` with 20 rescues and 0 breaks. This shows that dosage can repair some over/under-dosed residuals, but does not fix program errors or wrong residual directions. The decomposition path itself is audit-time because it uses `z_target`, so adaptive alpha should not be framed as a deployable inference method.

Top-k residual trajectory and S0 node-noise candidate generation should also remain appendix-only. The reported top-1 baseline is `0.6441`; residual trajectory plus S0 node noise reaches top-5 `0.7012` with oracle `0.7102`. This is a non-autoregressive graph candidate-ranking sanity check, not a SMILES beam-search comparison or leaderboard claim.
