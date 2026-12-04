# Delta-z Aggregation Audit

The projection is internally consistent per sample. The apparent Figure 1 mismatch comes from mixing `mean(cos_i)` with `mean(||Delta z_perp||) / mean(||Delta z||)`. The identity applies to each sample or to compatible second-moment aggregations, not to that mixed aggregation.

| direction | mean cos_i | mean r_perp_i | ratio mean norms | mean cos_i^2 + mean r_perp_i^2 | mixed square sum | corr(||Delta z||, r_perp_i) |
| --- | --- | --- | --- | --- | --- | --- |
| forward | 0.3282 | 0.9322 | 0.9307 | 1.0000 | 0.9738 | -0.1750 |
| retro | 0.6273 | 0.7405 | 0.6859 | 1.0000 | 0.8639 | -0.7534 |

Recommended paper wording: report `mean cos_i` and `mean r_perp_i` as per-sample means, with a note that `r_perp_i = ||Delta z_perp_i|| / ||Delta z_i||`. If a norm-budget statement is desired, report `mean(||Delta z_perp||) / mean(||Delta z||)` separately as a norm-ratio aggregate and do not pair it with `mean(cos_i)` in the Pythagorean identity.
