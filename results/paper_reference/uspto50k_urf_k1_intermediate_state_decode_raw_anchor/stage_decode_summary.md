# Stage Decode Summary

- `Smid = S0 + Δz_parallel` 是 decomposition-based counterfactual intermediate，不是训练中自然访问的显式状态。

| Direction | Stage | Official Acc | Invalid Rate | Source-Equal Rate | Zero-Edit Rate |
| --- | --- | --- | --- | --- | --- |
| forward | S0 | 0.8694 | 0.0833 | 0.0078 | 0.2363 |
| forward | Smid | 0.8816 | 0.0805 | 0.0062 | 0.2335 |
| forward | S1 | 0.8832 | 0.0807 | 0.0028 | 0.2229 |
| retro | S0 | 0.0405 | 0.1386 | 0.3124 | 0.3571 |
| retro | Smid | 0.0997 | 0.1430 | 0.1897 | 0.2169 |
| retro | S1 | 0.6441 | 0.1166 | 0.0046 | 0.0078 |
