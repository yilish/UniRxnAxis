# Cross-Direction Class Ablation

## Setup

- 在 forward train `Δz_perp` 上学习 reaction-class rank-1 方向。

- 将这些 forward-learned 方向应用到 retro test 的 `Δz_perp` 上做投影删除。

- 这里只报告 forward→retro；retro→forward 没有单独跑，因为 forward 官方 oracle-target-support 指标对这种微扰不够敏感，容易给出含糊结果。

## Stable Learned Transfer

| target | n | drop_target | drop_others | selective_drop |
| --- | --- | --- | --- | --- |
| 1 | 1516 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 1190 | 0.0000 | 0.0000 | 0.0000 |
| 3 | 567 | 0.0000 | 0.0000 | 0.0000 |
| 4 | 91 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 68 | 0.0000 | 0.0000 | 0.0000 |
| 6 | 824 | 0.0000 | 0.0000 | 0.0000 |
| 7 | 462 | 0.0000 | 0.0000 | 0.0000 |
| 8 | 82 | 0.0000 | 0.0000 | 0.0000 |
| 9 | 184 | 0.0000 | 0.0000 | 0.0000 |

## Interpretation

- 若 forward 学到的方向在 retro 上仍产生正的 selective drop，说明该 steering 子空间具有跨方向可迁移的因果相关性。

- 若 selective drop 明显弱于 retro→retro，同样有价值：这说明共享结构存在，但方向特有的参数化仍然重要。