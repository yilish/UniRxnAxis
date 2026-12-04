# Prototype Blend Summary

| label_type | target | prototype_variant | alpha | overall_acc | target_acc | non_target_acc |
| --- | --- | --- | --- | --- | --- | --- |
| bond_edit_count_bucket | 3+ | bond_subspace_projection | 0.00 | 0.6441 | 0.5194 | 0.6922 |
| bond_edit_count_bucket | 3+ | bond_subspace_projection | 0.25 | 0.6437 | 0.5179 | 0.6922 |
| bond_edit_count_bucket | 3+ | bond_subspace_projection | 0.50 | 0.6373 | 0.4950 | 0.6922 |
| bond_edit_count_bucket | 3+ | bond_subspace_projection | 0.75 | 0.5638 | 0.2310 | 0.6922 |
| bond_edit_count_bucket | 3+ | bond_subspace_projection | 1.00 | 0.5085 | 0.0323 | 0.6922 |
| reaction_class | 3 | class_subspace_projection | 0.00 | 0.6441 | 0.5626 | 0.6545 |
| reaction_class | 3 | class_subspace_projection | 0.25 | 0.6433 | 0.5556 | 0.6545 |
| reaction_class | 3 | class_subspace_projection | 0.50 | 0.6409 | 0.5344 | 0.6545 |
| reaction_class | 3 | class_subspace_projection | 0.75 | 0.6211 | 0.3598 | 0.6545 |
| reaction_class | 3 | class_subspace_projection | 1.00 | 0.5932 | 0.1129 | 0.6545 |
| reaction_class | 6 | class_subspace_projection | 0.00 | 0.6441 | 0.5461 | 0.6634 |
| reaction_class | 6 | class_subspace_projection | 0.25 | 0.6447 | 0.5498 | 0.6634 |
| reaction_class | 6 | class_subspace_projection | 0.50 | 0.6445 | 0.5485 | 0.6634 |
| reaction_class | 6 | class_subspace_projection | 0.75 | 0.6087 | 0.3313 | 0.6634 |
| reaction_class | 6 | class_subspace_projection | 1.00 | 0.5752 | 0.1274 | 0.6634 |

关键问题不是 prototype 是否完全无效，而是当 `alpha` 上升时，target accuracy 是否很快劣化。若很快下滑，则更支持 instance-specific steering 而不是 coarse shortcut。