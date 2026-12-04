# Unified vs Split Summary

## Comparison table

| row | best AUC | best R@1 | best R@5 | best MRR | reaction_class transfer acc / macro-F1 | note |
| --- | --- | --- | --- | --- | --- | --- |
| unified direct | 0.9796 | 0.4907 | 0.6187 | 0.5539 | 0.1268 / 0.0730 | AUC:Δz_perp (none); R@1:Δz_perp; MRR:Δz_perp |
| split direct | 0.5131 | 0.0006 | 0.0018 | 0.0022 | 0.2516 / 0.0673 | AUC:Δz_perp (none); R@1:Δz_parallel; MRR:Δz_parallel |
| split aligned | 0.9857 | 0.5574 | 0.7551 | 0.6484 | 0.4000 / 0.2553 | AUC:Δz (linear_regression); R@1:S0; MRR:S0 |

## Answers

1. Unified 在不做任何对齐时，paired transport 明显强于 split direct：最佳 AUC 从 `split direct 0.5131` 提升到 `unified 0.9796`，差值 `0.4665`。

2. 简单线性对齐可以把 split 的 anchor state 拉到很可比，最佳 aligned 结果来自 `S1` 并达到 AUC `0.9437`；但这并没有恢复 update 结构。对 update-only 对象，split 从 direct 到 aligned 的最佳 AUC 增益只有 `0.4725`，最佳 Retrieval@1 增益只有 `0.4809`，仍然基本停在 chance。

3. Unified 下最强共享对象仍然是 `Δz_perp`，它拿到了 unified 行里的最佳配对指标。

4. Unified 的优势在于它把 forward/retro 更新直接放进同一个原生可比坐标系里；split 即使在 post-hoc 线性对齐后，真正的更新对象 `Δz/Δz_parallel/Δz_perp` 仍没有显出可比结构，可见的主要是 anchor-state 的可对齐性，而不是共享更新机制。

- 轻量 cross-direction transfer 也支持这个结论：在共享候选对象 `Δz_perp` 上，最强设置是 `split_aligned`，reaction_class macro-F1 为 `0.2553`。

- update-only 视角下，unified 最强对象 `Δz_perp` 的 AUC 为 `0.9796`；split direct / aligned 的最强 update 对象都只有 `0.5131` / `0.9857`。

## One-paragraph answer

Unified 是更好的 observation window，因为 forward 和 retro 的内部对象在训练时就被约束到同一个共享坐标系里，所以不需要额外后处理就能直接看到 matched-vs-shuffled 分离、retrieval 和跨方向 probe transfer。相对地，split 模型虽然在各自方向内也能定义 `S0/S1/Δz/Δz_perp`，但这些对象默认落在两个彼此独立训练的空间里，因此 shared structure 只有在事后学一个 Procrustes 或线性回归映射后才会部分显现。更关键的是，这种恢复主要落在 `S0/S1` 这样的 anchor state 上，而 split 的更新对象在这次最小实验里仍基本停在 chance 水平，说明 shared forward/retro update 不是天然可见的。换句话说，unified 不是单纯“更强”，而是更少依赖 alignment 和 post-processing，就能把真正与机制更新相关的共同结构暴露出来。