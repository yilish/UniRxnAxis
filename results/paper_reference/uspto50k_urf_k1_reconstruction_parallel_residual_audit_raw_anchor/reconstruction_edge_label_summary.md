# Reconstruction Edge Label Summary

- H5 labels are built directly from `src_bond` and `tgt_bond`, upper triangle only, with no SMILES remapping.

- `formed_edge`, `broken_edge`, and `changed_order_edge` in `reconstruction_edge_label_stats.csv` follow H5 source->target direction.

- Decoder-facing labels are also recorded. For RETRO, decoder-formed edges correspond to H5 broken edges, because the model reconstructs source/reactants from target/product.

| direction | n | active pairs | H5 formed | H5 broken | H5 changed | H5 edit | decoder formed | decoder broken | decoder edit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retro | 5007 | 431.73 | 0.74 | 2.44 | 0.10 | 3.29 | 2.44 | 0.74 | 3.29 |
