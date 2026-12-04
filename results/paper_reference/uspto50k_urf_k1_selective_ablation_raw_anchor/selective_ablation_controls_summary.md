# Selective Ablation Controls

| analysis | label_type | method | mean_selective_drop | median_selective_drop | mean_drop_on_target | mean_drop_on_others |
| --- | --- | --- | --- | --- | --- | --- |
| retro_bond_edit_selective | bond_edit_count_bucket | learned | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| retro_bond_edit_selective | bond_edit_count_bucket | pca | -0.0055 | -0.1164 | 0.1258 | 0.1313 |
| retro_bond_edit_selective | bond_edit_count_bucket | random | -0.0010 | -0.0008 | -0.0006 | 0.0004 |
| retro_bond_edit_selective | bond_edit_count_bucket | shuffled | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| retro_class_selective | reaction_class | learned | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| retro_class_selective | reaction_class | pca | 0.1363 | 0.0629 | 0.2483 | 0.1120 |
| retro_class_selective | reaction_class | random | -0.0001 | -0.0002 | 0.0001 | 0.0002 |
| retro_class_selective | reaction_class | shuffled | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

若 learned 方向在平均 selective drop 上稳定高于 random / shuffled / PCA 控制，则说明选择性损伤不是任意扰动或全局主轴就能解释的。