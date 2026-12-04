# Stage Structural Proxy Summary

| Direction | Stage | Edit-Count Match | Edit-Pair F1 | Formed F1 | Broken F1 | Center-Atom F1 |
| --- | --- | --- | --- | --- | --- | --- |
| forward | S0 | 0.0587 | 0.4553 | 0.9636 | 0.0644 | 0.5568 |
| forward | Smid | 0.0605 | 0.4611 | 0.9707 | 0.0643 | 0.5617 |
| forward | S1 | 0.0671 | 0.4650 | 0.9692 | 0.0656 | 0.5677 |
| retro | S0 | 0.0543 | 0.3832 | 0.0684 | 0.8276 | 0.4674 |
| retro | Smid | 0.1706 | 0.4998 | 0.1927 | 0.9690 | 0.6046 |
| retro | S1 | 0.8484 | 0.8868 | 0.8868 | 0.9844 | 0.9418 |

## Notes

- 这些 proxy 直接在 trusted H5 的 decoder output tensor 和 anchor/target bond tensor 上计算，不依赖从 SMILES 反推 atom mapping。
- `reaction_class` 的 output-level proxy 这轮跳过，因为要从生成分子再稳定反推 coarse class 并不干净。
