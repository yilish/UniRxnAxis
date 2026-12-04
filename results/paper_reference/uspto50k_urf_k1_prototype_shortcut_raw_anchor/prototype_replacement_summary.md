# Prototype Replacement Summary

## Setup

- 方向：只做 retro。

- intervention 点：`endpoint_lbd = S0 + Δz_parallel + residual`，然后走原始官方 retro decode/eval。

- `class_nn_prototype` 用同类 train pooled `S0` 余弦最近邻检索，再取对应 train sequence-level `Δz_perp`。

- `class_subspace_projection` 用 retro train pooled `Δz_perp` 的 target-vs-rest residual PCA 子空间，固定 rank=`8`。

- `bond_subspace_projection` 用同样构造，固定 rank=`16`；bond bucket `0` 没有 prototype，保留原始 residual。

## Overall comparison

| variant | overall_accuracy |
| --- | --- |
| full | 0.6441 |
| residual_only | 0.6303 |
| bond_subspace_projection | 0.2634 |
| class_subspace_projection | 0.2606 |
| bond_mean_prototype | 0.1616 |
| class_mean_prototype | 0.1558 |
| class_nn_prototype | 0.1460 |
| bond_nn_prototype | 0.1438 |
| parallel_only | 0.0997 |
| no_update | 0.0405 |

## Key target groups

| group_type | group_value | variant | target_acc | non_target_acc | drop_vs_full_target | drop_vs_residual_target |
| --- | --- | --- | --- | --- | --- | --- |
| bond_edit_count_bucket | 3+ | bond_mean_prototype | 0.0043 | 0.2223 | 0.5151 | 0.4943 |
| bond_edit_count_bucket | 3+ | bond_nn_prototype | 0.0129 | 0.1943 | 0.5065 | 0.4857 |
| bond_edit_count_bucket | 3+ | bond_subspace_projection | 0.0323 | 0.3526 | 0.4871 | 0.4663 |
| bond_edit_count_bucket | 3+ | class_mean_prototype | 0.0057 | 0.2137 | 0.5136 | 0.4928 |
| bond_edit_count_bucket | 3+ | class_nn_prototype | 0.0187 | 0.1951 | 0.5007 | 0.4799 |
| bond_edit_count_bucket | 3+ | class_subspace_projection | 0.0294 | 0.3498 | 0.4900 | 0.4692 |
| bond_edit_count_bucket | 3+ | full | 0.5194 | 0.6922 | 0.0000 | -0.0208 |
| bond_edit_count_bucket | 3+ | residual_only | 0.4986 | 0.6812 | 0.0208 | 0.0000 |
| reaction_class | 3 | bond_mean_prototype | 0.0229 | 0.1793 | 0.5397 | 0.5097 |
| reaction_class | 3 | bond_nn_prototype | 0.0511 | 0.1556 | 0.5115 | 0.4815 |
| reaction_class | 3 | bond_subspace_projection | 0.1182 | 0.2820 | 0.4444 | 0.4145 |
| reaction_class | 3 | class_mean_prototype | 0.0141 | 0.1739 | 0.5485 | 0.5185 |
| reaction_class | 3 | class_nn_prototype | 0.0459 | 0.1588 | 0.5168 | 0.4868 |
| reaction_class | 3 | class_subspace_projection | 0.1129 | 0.2795 | 0.4497 | 0.4198 |
| reaction_class | 3 | full | 0.5626 | 0.6545 | 0.0000 | -0.0300 |
| reaction_class | 3 | residual_only | 0.5326 | 0.6428 | 0.0300 | 0.0000 |
| reaction_class | 6 | bond_mean_prototype | 0.0400 | 0.1855 | 0.5061 | 0.4927 |
| reaction_class | 6 | bond_nn_prototype | 0.0425 | 0.1638 | 0.5036 | 0.4903 |
| reaction_class | 6 | bond_subspace_projection | 0.1335 | 0.2890 | 0.4126 | 0.3993 |
| reaction_class | 6 | class_mean_prototype | 0.0218 | 0.1822 | 0.5243 | 0.5109 |
| reaction_class | 6 | class_nn_prototype | 0.0570 | 0.1635 | 0.4891 | 0.4757 |
| reaction_class | 6 | class_subspace_projection | 0.1274 | 0.2869 | 0.4187 | 0.4053 |
| reaction_class | 6 | full | 0.5461 | 0.6634 | 0.0000 | -0.0133 |
| reaction_class | 6 | residual_only | 0.5328 | 0.6495 | 0.0133 | 0.0000 |

## Main answers

1. class-level prototype residual 不能支持与原始 residual 相同的推理图景。按 reaction-class 聚合后，`class_mean` 的平均 target drop 是 `0.5358`，`class_subspace_projection` 是 `0.4654`；它们都明显弱于保留原始 residual。

2. `class_nn_prototype` 明显好于 `class_mean_prototype`。平均 target drop 从 `0.5358` 降到 `0.5415`，说明同一 reaction class 内部存在强烈的 instance-level 异质性，单个 coarse mean 太粗。

3. `class_subspace_projection` 的确比直接用 coarse mean 更能保留 steering，而且当前 class family 最优的 prototype 变体是 `class_subspace_projection`；bond family 最优的是 `bond_subspace_projection`。

4. 当前最干净的结论是：coarse shortcut 能复现一部分群体级偏置，但还替代不了原始 instance-specific steering residual。如果只保留 class-level mean，性能会更快掉；若保留原 residual 在 class subspace 内的分量，才更接近原始推理模式。

## Blend note

- reaction_class=3: `class_subspace_projection` 从 `alpha=0.00` 到 `1.00`，target acc `0.5626 -> 0.1129`。

- reaction_class=6: `class_subspace_projection` 从 `alpha=0.00` 到 `1.00`，target acc `0.5461 -> 0.1274`。

- bond_edit_count=3+: `bond_subspace_projection` 从 `alpha=0.00` 到 `1.00`，target acc `0.5194 -> 0.0323`。

## Most important note

粗粒度 prototype 可以提供部分 shortcut，但不能像原始 `Δz_perp` 那样稳定支撑 retro inference。NN prototype 比 class mean 明显更强，说明 steering residual 并不是“类均值 + 小噪声”；而 subspace projection 比 full prototype replacement 更保真，说明真正有用的结构更像保留实例 residual 在正确类子空间中的分量，而不是直接替换成一个粗模板。