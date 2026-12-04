On 5007 retro test samples, fixed-residual parallel dosage showed official accuracy 0.6303 at beta=0, 0.6441 at beta=1, 0.6431 at beta=2, and 0.3843 at beta=-1. Thus the audit directly compares residual-only steering against the full endpoint-parallel component while keeping the true residual fixed.

Under fixed true residual steering, true_parallel reached 0.6441 official accuracy versus residual_only 0.6303 and anti_parallel 0.3843. The best non-true control was random_global_norm_parallel at 0.6275. This supports the calibrated-preconditioner hypothesis for this run (true-residual official gain=+0.0138; true-minus-best-control=+0.0166).

At the decoder-score level, the S0 -> Smid parallel step changed GT edit-edge target error by +0.1611, while the Smid -> S1 residual step changed it by +0.5143. These quantities use the frozen decoder score path and should be read as latent-intervention evidence, not as a human mechanism.

Concise claim: The endpoint-parallel component is not sufficient for retrosynthesis, but it is not inert. It acts as a calibrated endpoint-anchored preconditioner on which residual steering performs instance-specific bond-edit refinement. This claim is limited to frozen-decoder latent-intervention causality and should not be read as identifying a human chemical mechanism.

