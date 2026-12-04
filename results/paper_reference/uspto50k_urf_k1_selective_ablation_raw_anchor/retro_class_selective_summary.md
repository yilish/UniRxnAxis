# Retro Class-Selective Ablation

## Setup

- 在 train split 的 pooled `Δz_perp` 上学习 rank-1 one-vs-rest 线性方向。

- 在 test split 的 sequence-level `Δz_perp` 上，仅在 `flow_mask` 支持集内删除该方向的投影。

- 重构 `S1^(-c) = S0 + Δz_parallel + Δz_perp^(-c)`，再走原始官方 retro 解码路径。

- `num_target < 50` 的分组标为不稳定，不做强解释。

## Stable Learned Ablations

| target | n | full_overall | ablated_overall | drop_target | drop_others | selective_drop |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1516 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 1190 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 3 | 567 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 4 | 91 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 68 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 6 | 824 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 7 | 462 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 8 | 82 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |
| 9 | 184 | 0.6441 | 0.6441 | 0.0000 | 0.0000 | 0.0000 |

## Interpretation

最强的稳定选择性损伤来自目标 `1`，`drop_on_target=0.0000`，`drop_on_others=0.0000`，`selective_drop=0.0000`。

- `selective_drop > 0` 说明删除该方向后，对目标 chemistry 的伤害大于对其它 chemistry 的平均伤害。

- 这仍然是表征层面的因果干预，不等于证明该方向就是唯一的化学语义轴。