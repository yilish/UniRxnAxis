# Failure Mode Grouped Summary

## Reaction Classes With Highest Program-Level Failure Rate

| class | n | wrong | accuracy | program-level rate | dominant mode |
| --- | --- | --- | --- | --- | --- |
| 7 | 462 | 150 | 0.6753 | 0.4800 | program_level_failure |
| 9 | 184 | 73 | 0.6033 | 0.2192 | competing_edge_failure |
| 8 | 82 | 21 | 0.7439 | 0.1905 | competing_edge_failure |
| 4 | 91 | 32 | 0.6484 | 0.1562 | competing_edge_failure |
| 6 | 824 | 374 | 0.5461 | 0.1337 | competing_edge_failure |

## Reaction Classes With Highest Center-Mislocalization Rate

| class | n | wrong | accuracy | center-mislocalization rate | dominant mode |
| --- | --- | --- | --- | --- | --- |
| 8 | 82 | 21 | 0.7439 | 0.4286 | competing_edge_failure |
| 7 | 462 | 150 | 0.6753 | 0.4200 | program_level_failure |
| 2 | 1190 | 281 | 0.7639 | 0.3879 | center_mislocalization |
| 1 | 1516 | 586 | 0.6135 | 0.2594 | refinement_level_failure |
| 10 | 23 | 5 | 0.7826 | 0.2000 | competing_edge_failure |

## Bond 3+ Focus

| group | n | wrong | accuracy | competing-edge | under-refinement | dominant mode |
| --- | --- | --- | --- | --- | --- | --- |
| bond_edit_count_3plus | 1394 | 670 | 0.5194 | 0.7881 | 0.1194 | competing_edge_failure |

## Class 3 vs Class 6

| class | n | wrong | accuracy | dominant | program | center | edge | under | overshoot | nonresponsive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| class_3 | 567 | 248 | 0.5626 | competing_edge_failure | 0.0363 | 0.0444 | 0.6089 | 0.0927 | 0.1210 | 0.0484 |
| class_6 | 824 | 374 | 0.5461 | competing_edge_failure | 0.1337 | 0.1123 | 0.6818 | 0.1310 | 0.1872 | 0.0668 |

## Reading Notes

Failure-mode rates are multi-label rates among wrong samples in the group. Dominant mode uses the priority-resolved primary label only.