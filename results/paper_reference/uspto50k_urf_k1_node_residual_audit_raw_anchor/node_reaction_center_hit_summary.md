# Node Reaction-Center Hit Summary

Top-k and detector metrics use H5 tensor edit labels. Random columns are active-atom count normalized expectations; degree columns use source+target graph degree as a simple structural baseline.

## Top-3 Center Hit

| direction | component | hit | random | degree |
| --- | --- | --- | --- | --- |
| forward | parallel | 1.000 | 0.272 | 0.660 |
| forward | perp | 0.993 | 0.272 | 0.660 |
| forward | total | 0.997 | 0.272 | 0.660 |
| retro | parallel | 1.000 | 0.461 | 0.521 |
| retro | perp | 0.988 | 0.461 | 0.521 |
| retro | total | 0.989 | 0.461 | 0.521 |

## AUC/AUPRC

| direction | component | target | AUROC | AUPRC | degree AUPRC |
| --- | --- | --- | --- | --- | --- |
| retro | total | reaction_center_atom | 0.994 | 0.978 | 0.111 |
| retro | total | edit_atom | 0.994 | 0.978 | 0.111 |
| retro | parallel | reaction_center_atom | 0.989 | 0.983 | 0.111 |
| retro | parallel | edit_atom | 0.989 | 0.983 | 0.111 |
| retro | perp | reaction_center_atom | 0.991 | 0.952 | 0.111 |
| retro | perp | edit_atom | 0.991 | 0.952 | 0.111 |
| forward | total | reaction_center_atom | 0.987 | 0.852 | 0.075 |
| forward | total | edit_atom | 0.987 | 0.852 | 0.075 |
| forward | parallel | reaction_center_atom | 0.988 | 0.934 | 0.075 |
| forward | parallel | edit_atom | 0.988 | 0.934 | 0.075 |
| forward | perp | reaction_center_atom | 0.979 | 0.736 | 0.075 |
| forward | perp | edit_atom | 0.979 | 0.736 | 0.075 |