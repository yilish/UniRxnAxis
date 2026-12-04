# Perp Path Summary

- 这一步只在 trusted USPTO-50K retro test 上做，因为目标是检验 `Δz_perp` 是否更像 refinement path。

- `global=all`: official `0.0997 -> 0.6441`, edit-pair F1 `0.4998 -> 0.8868`, center F1 `0.6046 -> 0.9418`.
- `reaction_class=3`: official `0.0141 -> 0.5626`, edit-pair F1 `0.3830 -> 0.8586`, center F1 `0.5955 -> 0.9178`.
- `reaction_class=6`: official `0.0170 -> 0.5461`, edit-pair F1 `0.0491 -> 0.6826`, center F1 `0.1217 -> 0.8790`.
- `bond_edit_count_bucket=3+`: official `0.0036 -> 0.5194`, edit-pair F1 `0.2403 -> 0.7660`, center F1 `0.4025 -> 0.8837`.
