# Reviewer Defense Notes

1. **Are the interventions deployable?** No. Decomposition interventions use `z_target` to define the endpoint direction and are audit-time counterfactuals, not inference-time procedures.

2. **Is this just probing?** No. The evidence includes counterfactual decoding, component ablation, rescue/suppress interventions, residual controls, boundary crossing, decoder-gradient alignment, and dosage response, in addition to readouts.

3. **Why unified?** Update-level audits require a shared movement geometry. Split models can align endpoint states, but they do not provide the same common displacement field for studying `Delta z_parallel` and `Delta z_perp`.

4. **Why focus on retro?** The audit geometry is bidirectional, but the bottleneck is asymmetric. Forward is saturated/source-supported and serves as a control; retro exposes inverse ambiguity and residual refinement.

5. **Is residual just class/template?** No. Prototype, same-class/bucket, random norm, token-shuffle, and sample-shuffle controls do not reproduce the true residual effect.

6. **Is this real chemical mechanism?** No. It is a model-side mechanism audit of learned transformations and decoder realization, not a claim about wet-lab mechanism.

7. **Are failure modes ground truth?** No. They are automatic proxy-based diagnostic labels. They are useful for aggregate audit and example selection, but individual examples require manual review.

8. **Is top-k fair versus SMILES beam?** No. It is a non-autoregressive graph candidate-ranking sanity check and belongs in the appendix, not as a beam-search or leaderboard comparison.
