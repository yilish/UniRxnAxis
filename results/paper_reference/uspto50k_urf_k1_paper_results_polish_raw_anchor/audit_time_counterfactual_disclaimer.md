# Audit-Time Counterfactual Disclaimer

Throughout this section, decomposition-based interventions are analysis-time counterfactuals. They are used to audit a trained model after the ground-truth endpoint is known, not to define a deployable prediction algorithm.

The decomposition uses the endpoint direction `g = z_target - S0`, where `z_target` is the encoded ground-truth endpoint latent. This label-available direction is only available in the audit setting. Consequently, `Delta z_parallel`, `Delta z_perp`, `Smid = S0 + Delta z_parallel`, residual-only states, alpha-dosage states `S(alpha) = Smid + alpha Delta z_perp`, and related intervention states are not proposed as inference-time decoding procedures.

The GT-free alpha selector uses only decoder/internal features after the audit path has been defined, but the decomposition that creates the path remains label-available and audit-time. Likewise, top-k residual trajectory and S0-node-noise candidates are internal appendix sanity checks rather than the main inference method. The main claims in Section 4 are model-side mechanistic diagnoses of learned transformations, not claims of deployable accuracy improvement.
