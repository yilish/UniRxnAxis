# Stage Hierarchy Note

1. `S0` 已经包含一部分 coarse anchor structure，但单独 decode 的 official accuracy 还低（retro `0.0405`），而且更容易退回 source-equal / zero-edit 输出。
2. `Smid = S0 + Δz_parallel` 明显推进了 broad edit pattern：retro official 提升到 `0.0997`，同时 edit-pair F1 / center-atom F1 到 `0.4998` / `0.6046`。
3. `Δz_perp` 从 `Smid -> S1` 继续补上 instance-specific completion：retro official 到 `0.6441`，edit-pair F1 / center-atom F1 到 `0.8868` / `0.9418`；沿 `Δz_perp` 路径的全局指标也从 alpha=0 的 `0.0997` / `0.4998` 逐步到 alpha=1 的 `0.6441` / `0.8868`。
4. 当前最干净的解释仍然是：`S0` 更像 coarse taxonomy / anchor state，`Smid` 更像 family/program-level update state，而 `S1` 则更接近加入 instance-specific refinement 后的 completed decision state；但 `Smid` 仍是 decomposition-based counterfactual intermediate，而不是训练中显式访问的真实 mechanistic state。
