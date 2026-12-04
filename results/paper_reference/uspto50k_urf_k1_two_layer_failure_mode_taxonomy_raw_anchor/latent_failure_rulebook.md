# Latent Failure Rulebook

This taxonomy is a model-side S0 -> Smid -> S1 transformation diagnosis. It is not a human reaction mechanism classification.

All numeric cutoffs are quantile-based over available per-sample fields: bottom 25% = low, bottom 10% = very_low, top 25% = high, top 10% = very_high.

| latent mode | rule summary |
| --- | --- |
| anchor_mislocalization | S0 edit/center bottom decile; optional program-neighborhood support. Marked limited_support because S0-specific readout fields are sparse. |
| program_atypicality | Program atypicality or family centroid distance in top quartile, plus low Smid edit/center or high residual demand. |
| program_undercommitment | Smid-S0 gains low across at least two edit/formed/center metrics, with low parallel norm or low Smid quality. |
| wrong_program_commitment | Low Smid quality, competing/wrong-edge signal, high/atypical parallel program, and low residual gain. |
| residual_insufficiency | Smid not very low, S1 wrong, residual gain low, and dosage/crossing suggests alpha=1 is too weak. |
| residual_misdirection | Low/negative GT edit derivative or weak target-error reduction, wrong-edge crossing, or weak competing-edge suppression plus low/negative gain. |
| residual_mislocalization | At least two of low center mass, high off-center mass, top-k center miss, or high entropy; paired with wrong/low center endpoint. |
| residual_overdrive | Overshoot dosage response with best alpha below 1, alpha=1 worse than lower dose, or negative residual gain. |
| latent_nonresponsive | Nonresponsive dosage response plus flat alpha path, persistently low stage proxies, or low residual gain. |
| decoder_realization_failure | Residual localization/proxy looks plausible, but exact S1 official output is wrong with moderate edit/center proxy. |
| residual_template_like_failure | Same-class/bucket residual control is close to true residual and relatively strong; only assigned when control fields are available. |
| latent_high_risk_untyped | Wrong sample with multiple latent risk proxies but insufficient support for a specific mode, or no specific rule fired. |

Primary mode is chosen by a fixed priority order, but all latent modes are retained as multilabel assignments.
