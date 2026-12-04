# Section 4 Results Paragraph Drafts

## 4.0 Protocol
Throughout Section 4 we use label-available counterfactual interventions to audit the learned update of a trained URF model. The projection direction `g = z_target - S0` uses the encoded ground-truth endpoint, so `Smid`, residual-only, and dosage states are analysis-time counterfactuals rather than deployable inference procedures. All states are decoded through the same decoder and evaluated with the same official top-1 and H5 tensor edit metrics.

## 4.1 Bidirectional substrate
URF supplies a shared bidirectional observation substrate in which update geometry can be compared across forward and retro directions. This motivates the unified audit: split encoders may align endpoint states, but update-level mechanism claims require a common displacement geometry.

## 4.2 Program and refinement
In retrosynthesis, the decomposition exposes a large refinement bottleneck. Official accuracy moves from `0.0455` at `S0` to `0.1242` at `Smid`, then to `0.6441` at `S1`; formed F1 moves `0.0714 -> 0.2342 -> 0.8868`. We therefore interpret the endpoint-aligned component as a coarse program commitment and the orthogonal residual as local refinement required for decoder realization.

## 4.3 Structured residual
Residual controls show that the effect is not explained by norm alone or class-level templates. True residual directions outperform random, shuffled, sample-swapped, and same-class/bucket controls, indicating that sample-specific residual content and localization are needed.

## 4.4 Atom/bond grounding
The residual is grounded at the atom and bond level: its token-norm mass concentrates on reaction-center atoms, suppress/rescue top-k interventions change edit reconstruction, reconstruction scores cross rounded/clamped bond boundaries, and local decoder gradients align with residual directions. These audits form the core evidence that `Delta z_perp` is a local reconstruction/refinement component.

## 4.5 Calibration and asymmetry
Residual dosage is calibrated and context-bound. Scaling alpha shows headroom but not arbitrary controllability; forward is already saturated (`S0/Smid/S1` official `0.8834/0.8890/0.8832`), while retro exposes the inverse-problem bottleneck (`0.0455/0.1242/0.6441`). We therefore use forward as a control and retro as the main microscope for refinement.

## 4.6 Diagnostic payoff
The merged failure taxonomy converts output symptoms into latent-stage hypotheses. Program, dosage, and decoder errors have clean conceptual diagonals, while off-diagonal patterns reveal hidden causes such as endpoint refinement errors that are actually program-level failures. These labels are automatic proxies, but they demonstrate the audit's diagnostic value.

## 4.7 Weak-control consequences
Adaptive alpha and top-k graph candidates are diagnostic consequences, not main methods. Oracle alpha improves `0.6441 -> 0.6902`, but GT-free selection recovers only part of this headroom. A simple steering-knot margin policy reaches `0.6559` with 59 rescues and 0 breaks, showing weak local controllability while preserving the main claim that fixed alpha=1 remains the mechanistic reference point.
