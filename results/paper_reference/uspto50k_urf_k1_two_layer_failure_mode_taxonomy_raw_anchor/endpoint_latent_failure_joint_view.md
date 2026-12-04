# Endpoint + Latent Joint Failure View

Use this as the paired readout: endpoint mode says what is wrong in the final output; latent mode says where the S0 -> Smid -> S1 transformation appears to fail.

Two views are provided:

- `endpoint_latent_failure_crosstab.csv`: multilabel correspondence, useful for coverage.
- `endpoint_latent_primary_crosstab.csv`: one primary endpoint and one primary latent mode per wrong sample, useful for cleaner headline statements.

## Primary-Primary Correspondence

| endpoint primary mode | top primary latent modes |
| --- | --- |
| center_mislocalization | residual_mislocalization=134; anchor_mislocalization=70; program_undercommitment=63; program_atypicality=37 |
| competing_edge_failure | anchor_mislocalization=343; latent_high_risk_untyped=51; program_atypicality=41; program_undercommitment=33; residual_misdirection=23 |
| nonresponsive | residual_insufficiency=65; latent_nonresponsive=22; anchor_mislocalization=12; program_atypicality=7; program_undercommitment=1 |
| overshoot | anchor_mislocalization=15; residual_insufficiency=6; program_atypicality=4; residual_overdrive=4 |
| program_level_failure | anchor_mislocalization=179; program_atypicality=4 |
| refinement_level_failure | residual_insufficiency=176; anchor_mislocalization=100; decoder_realization_failure=100; program_atypicality=50; program_undercommitment=43 |
| residual_instability_high_risk | anchor_mislocalization=1 |
| template_or_prototype_insufficiency | anchor_mislocalization=33; program_undercommitment=2; program_atypicality=1; decoder_realization_failure=1 |
| under_refinement | anchor_mislocalization=3; latent_high_risk_untyped=3; program_atypicality=2; program_undercommitment=1 |
| untyped_proxy_insufficient | decoder_realization_failure=32; anchor_mislocalization=28; program_atypicality=8; program_undercommitment=2 |

## Top Multilabel Pairs By Endpoint

### center_mislocalization

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| residual_mislocalization | 396 | 0.269 | 134 | final output is wrong around the reaction center; likely internal locus: Delta_z_perp mass is off-center or diffuse. |
| program_undercommitment | 206 | 0.140 | 63 | final output is wrong around the reaction center; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| residual_insufficiency | 183 | 0.124 | 0 | final output is wrong around the reaction center; likely internal locus: Delta_z_perp is directionally useful but too weak at alpha=1. |
| anchor_mislocalization | 162 | 0.110 | 70 | final output is wrong around the reaction center; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_atypicality | 137 | 0.093 | 37 | final output is wrong around the reaction center; likely internal locus: Delta_z_parallel is atypical for its family. |

### competing_edge_failure

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| anchor_mislocalization | 473 | 0.248 | 343 | final output chooses or preserves a competing edge; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_undercommitment | 467 | 0.245 | 33 | final output chooses or preserves a competing edge; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| wrong_program_commitment | 200 | 0.105 | 16 | final output chooses or preserves a competing edge; likely internal locus: Smid commits to a wrong broad program. |
| program_atypicality | 188 | 0.099 | 41 | final output chooses or preserves a competing edge; likely internal locus: Delta_z_parallel is atypical for its family. |
| residual_overdrive | 123 | 0.065 | 18 | final output chooses or preserves a competing edge; likely internal locus: Delta_z_perp pushes too far. |

### nonresponsive

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| latent_nonresponsive | 279 | 0.227 | 22 | final output barely responds to refinement; likely internal locus: residual dosage has little decoded effect. |
| residual_template_like_failure | 164 | 0.133 | 0 | final output barely responds to refinement; likely internal locus: residual behavior looks insufficiently sample-specific. |
| residual_insufficiency | 145 | 0.118 | 65 | final output barely responds to refinement; likely internal locus: Delta_z_perp is directionally useful but too weak at alpha=1. |
| residual_mislocalization | 115 | 0.094 | 0 | final output barely responds to refinement; likely internal locus: Delta_z_perp mass is off-center or diffuse. |
| anchor_mislocalization | 112 | 0.091 | 12 | final output barely responds to refinement; likely internal locus: S0 anchor/local neighborhood is already weak. |

### overshoot

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| residual_overdrive | 177 | 0.316 | 4 | final output is over-corrected; likely internal locus: Delta_z_perp pushes too far. |
| anchor_mislocalization | 121 | 0.216 | 15 | final output is over-corrected; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_undercommitment | 114 | 0.204 | 0 | final output is over-corrected; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| program_atypicality | 48 | 0.086 | 4 | final output is over-corrected; likely internal locus: Delta_z_parallel is atypical for its family. |
| wrong_program_commitment | 34 | 0.061 | 0 | final output is over-corrected; likely internal locus: Smid commits to a wrong broad program. |

### program_atypical_hard_case

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| anchor_mislocalization | 60 | 0.168 | 0 | final output is hard under atypical program geometry; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_atypicality | 60 | 0.168 | 0 | final output is hard under atypical program geometry; likely internal locus: Delta_z_parallel is atypical for its family. |
| program_undercommitment | 60 | 0.168 | 0 | final output is hard under atypical program geometry; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| wrong_program_commitment | 58 | 0.162 | 0 | final output is hard under atypical program geometry; likely internal locus: Smid commits to a wrong broad program. |
| latent_nonresponsive | 47 | 0.132 | 0 | final output is hard under atypical program geometry; likely internal locus: residual dosage has little decoded effect. |

### program_level_failure

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| program_atypicality | 183 | 0.197 | 4 | final output reflects a wrong broad transformation program; likely internal locus: Delta_z_parallel is atypical for its family. |
| program_undercommitment | 183 | 0.197 | 0 | final output reflects a wrong broad transformation program; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| anchor_mislocalization | 179 | 0.193 | 179 | final output reflects a wrong broad transformation program; likely internal locus: S0 anchor/local neighborhood is already weak. |
| wrong_program_commitment | 135 | 0.145 | 0 | final output reflects a wrong broad transformation program; likely internal locus: Smid commits to a wrong broad program. |
| residual_mislocalization | 92 | 0.099 | 0 | final output reflects a wrong broad transformation program; likely internal locus: Delta_z_perp mass is off-center or diffuse. |

### refinement_level_failure

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| residual_insufficiency | 622 | 0.236 | 176 | broad state is partly plausible but final refinement fails; likely internal locus: Delta_z_perp is directionally useful but too weak at alpha=1. |
| decoder_realization_failure | 403 | 0.153 | 100 | broad state is partly plausible but final refinement fails; likely internal locus: latent proxies look plausible but decoder realization misses exact graph output. |
| residual_template_like_failure | 365 | 0.138 | 1 | broad state is partly plausible but final refinement fails; likely internal locus: residual behavior looks insufficiently sample-specific. |
| residual_mislocalization | 286 | 0.108 | 0 | broad state is partly plausible but final refinement fails; likely internal locus: Delta_z_perp mass is off-center or diffuse. |
| anchor_mislocalization | 220 | 0.083 | 100 | broad state is partly plausible but final refinement fails; likely internal locus: S0 anchor/local neighborhood is already weak. |

### residual_instability_high_risk

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| residual_mislocalization | 394 | 0.251 | 0 | final output has high residual-instability risk; likely internal locus: Delta_z_perp mass is off-center or diffuse. |
| program_undercommitment | 222 | 0.141 | 0 | final output has high residual-instability risk; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| residual_insufficiency | 199 | 0.127 | 0 | final output has high residual-instability risk; likely internal locus: Delta_z_perp is directionally useful but too weak at alpha=1. |
| anchor_mislocalization | 184 | 0.117 | 1 | final output has high residual-instability risk; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_atypicality | 148 | 0.094 | 0 | final output has high residual-instability risk; likely internal locus: Delta_z_parallel is atypical for its family. |

### template_or_prototype_insufficiency

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| program_undercommitment | 102 | 0.313 | 2 | final output looks too class/template-like; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| anchor_mislocalization | 96 | 0.294 | 33 | final output looks too class/template-like; likely internal locus: S0 anchor/local neighborhood is already weak. |
| decoder_realization_failure | 71 | 0.218 | 1 | final output looks too class/template-like; likely internal locus: latent proxies look plausible but decoder realization misses exact graph output. |
| program_atypicality | 26 | 0.080 | 1 | final output looks too class/template-like; likely internal locus: Delta_z_parallel is atypical for its family. |
| residual_mislocalization | 12 | 0.037 | 0 | final output looks too class/template-like; likely internal locus: Delta_z_perp mass is off-center or diffuse. |

### under_refinement

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| anchor_mislocalization | 77 | 0.252 | 3 | final output looks insufficiently refined; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_undercommitment | 76 | 0.248 | 1 | final output looks insufficiently refined; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| wrong_program_commitment | 39 | 0.127 | 0 | final output looks insufficiently refined; likely internal locus: Smid commits to a wrong broad program. |
| program_atypicality | 33 | 0.108 | 2 | final output looks insufficiently refined; likely internal locus: Delta_z_parallel is atypical for its family. |
| latent_nonresponsive | 26 | 0.085 | 0 | final output looks insufficiently refined; likely internal locus: residual dosage has little decoded effect. |

### untyped_proxy_insufficient

| latent mode | multilabel count | row frac | primary count | reading |
| --- | --- | --- | --- | --- |
| decoder_realization_failure | 53 | 0.465 | 32 | endpoint proxies do not identify a clean output-side mode; likely internal locus: latent proxies look plausible but decoder realization misses exact graph output. |
| anchor_mislocalization | 28 | 0.246 | 28 | endpoint proxies do not identify a clean output-side mode; likely internal locus: S0 anchor/local neighborhood is already weak. |
| program_undercommitment | 22 | 0.193 | 2 | endpoint proxies do not identify a clean output-side mode; likely internal locus: Delta_z_parallel does not move S0 enough toward a broad edit state. |
| program_atypicality | 9 | 0.079 | 8 | endpoint proxies do not identify a clean output-side mode; likely internal locus: Delta_z_parallel is atypical for its family. |
| residual_template_like_failure | 2 | 0.018 | 0 | endpoint proxies do not identify a clean output-side mode; likely internal locus: residual behavior looks insufficiently sample-specific. |

