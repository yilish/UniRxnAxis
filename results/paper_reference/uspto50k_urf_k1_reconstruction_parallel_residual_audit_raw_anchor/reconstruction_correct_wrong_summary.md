# Correct vs Wrong Reconstruction Summary

| group | n samples | GT edit parallel | GT edit residual | GT residual target-error reduction | non-GT residual | suppression |
| --- | --- | --- | --- | --- | --- | --- |
| correctness_group=correct | 3225 | +0.2125 | +0.3777 | +0.5657 | -0.7324 | 1.0000 |
| correctness_group=wrong | 1782 | +0.1635 | +0.3685 | +0.4387 | -0.3942 | 0.7371 |
| source_equal_output=0 | 4984 | +0.1932 | +0.3745 | +0.5155 | -0.5455 | 0.8521 |
| source_equal_output=1 | 23 | +0.0193 | +0.2188 | +0.1412 | +0.3176 | 1.0000 |
| invalid_output=0 | 4423 | +0.1890 | +0.3757 | +0.5174 | -0.5499 | 0.8562 |
| invalid_output=1 | 584 | +0.2198 | +0.3612 | +0.4915 | -0.4902 | 0.8255 |
| center_f1_group=high_center_f1 | 4233 | +0.2230 | +0.3316 | +0.5271 | -0.7357 | 0.9972 |
| center_f1_group=low_center_f1 | 774 | +0.0917 | +0.5150 | +0.4716 | -0.2863 | 0.6604 |
| edit_f1_group=high_edit_f1 | 4191 | +0.2269 | +0.3310 | +0.5345 | -0.7424 | 1.0000 |
| edit_f1_group=low_edit_f1 | 816 | +0.0907 | +0.5018 | +0.4539 | -0.2958 | 0.6703 |
