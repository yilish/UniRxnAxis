# Revised Section 4 Structure

## 4.0 Audit states, metrics, and counterfactual intervention protocol
- Opening claim: Section 4 audits a trained model with label-available counterfactual states; it does not propose a deployable inference-time algorithm.
- Key numbers: none; definitions and caveats.
- Interpretation: fixes the denominator/protocol ambiguity before the results.
- Caveat: `z_target` is used for decomposition.
- Placement: main text.

## 4.1 URF provides a bidirectional observation substrate
- Opening claim: URF creates a shared movement geometry suitable for update-level audits.
- Key evidence: unified vs split, endpoint alignment, bidirectional cycle/readout signatures.
- Interpretation: unified observation is required for mechanism-level update analysis.
- Caveat: state alignment alone is not the same as update-mechanism alignment.
- Placement: concise main text, details appendix.

## 4.2 Endpoint-aligned decomposition reveals program and refinement
- Opening claim: projecting the learned update onto the endpoint direction separates a coarse program component from residual refinement.
- Key numbers: retro `S0/Smid/S1` official `0.0455/0.1242/0.6441`; retro formed F1 `0.0714/0.2342/0.8868`.
- Interpretation: `Delta z_parallel` is program-like but insufficient; `Delta z_perp` realizes local refinement.
- Caveat: decomposition is audit-time.
- Placement: main text.

## 4.3 The residual is structured and sample-specific
- Opening claim: the residual is not explained by norm, class prototype, or random perturbation controls.
- Key evidence: true residual controls outperform random global norm, per-token norm, token shuffle, sample shuffle, and same-class/bucket controls.
- Interpretation: direction, localization, and sample-specific content matter.
- Caveat: controls are decoder-behavior audits.
- Placement: main text with control table; extended variants appendix.

## 4.4 Residual refinement is atom/bond grounded
- Opening claim: residual refinement is localized to reaction-center atoms and has direct decoder-facing bond-score effects.
- Key evidence: center mass ratio, top-k suppress/rescue, reconstruction boundary crossing, dBond/dz alignment.
- Interpretation: this is the strongest mechanistic evidence for local residual refinement.
- Caveat: gradients are local model sensitivities, not physical causality.
- Placement: main text.

## 4.5 Residual is calibrated and context-bound
- Opening claim: residual dosage behaves like a calibrated local correction rather than a freely amplifiable steering vector.
- Key evidence: dosage response, program atypicality, forward/retro asymmetry.
- Interpretation: retro exposes the bottleneck; forward is a saturation/control direction.
- Caveat: not a strong steering method.
- Placement: main text but compact.

## 4.6 Failure-mode diagnosis as audit payoff
- Opening claim: endpoint symptoms can be mapped to latent-stage failure hypotheses.
- Key numbers: merged diagonal mean about `0.544`; Program->Program `0.877`, Dosage->Dosage `0.694`, Decoder->Decoder `0.619`.
- Interpretation: clean diagonals plus informative off-diagonals show the audit is diagnostically useful.
- Caveat: proxy labels, not human chemistry labels.
- Placement: compact main text or main+appendix split.

## 4.7 Appendix-support / optional consequence
- Opening claim: weak-control experiments show diagnostic payoff but are not core mechanism claims.
- Key numbers: adaptive alpha oracle `0.6441 -> 0.6902`; GT-free selector `0.6481`, rescue 20/break 0; steering-knot margin-only PoC `0.6559`, rescue 59/break 0; top-k residual/S0-noise appendix top5 `0.7012`, oracle `0.7102`.
- Interpretation: residual dosage and graph candidates can exploit some headroom, but remain audit/appendix tools.
- Caveat: not deployable main inference; not a SMILES beam comparison.
- Placement: appendix-support or short diagnostic payoff subsection.
