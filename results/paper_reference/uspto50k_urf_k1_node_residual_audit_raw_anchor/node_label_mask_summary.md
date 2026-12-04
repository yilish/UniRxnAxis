# Node Label Mask Summary

Reaction-center/edit labels are constructed directly from trusted H5 `src_bond` and `tgt_bond` tensors and then intersected with the direction-specific URF active token support.

| direction | n | active atoms | edit atoms | formed atoms | broken atoms | changed atoms | edit coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| forward | 5007 | 25.85 | 1.62 | 1.47 | 0.00 | 0.20 | 0.775 |
| retro | 5007 | 28.21 | 4.21 | 1.47 | 3.39 | 0.20 | 0.999 |