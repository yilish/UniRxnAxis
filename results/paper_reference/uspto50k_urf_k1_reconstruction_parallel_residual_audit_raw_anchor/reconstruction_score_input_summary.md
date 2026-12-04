# Reconstruction Score Input Summary

- Scope: full trusted RETRO test split; frozen checkpoint; trusted original USPTO-50K H5; no Schneider/TPL; no retraining.

- Primary direction: RETRO. In RETRO the decoder input/anchor is H5 target/product and the reconstruction target is H5 source/reactants.

- States: `S0`, `Smid = S0 + delta_parallel`, `S1 = Smid + delta_perp` at the decoder-facing endpoint latent.

- Decoder bond score source: `backbone.M_decoder.bond_decoder(..., return_logits=True)`, a continuous predicted target-bond value. It is not a calibrated probability.

- Official decode correspondence: the score is rounded and clamped to integer bond order `0..4`; this script uses that same rounded tensor for crossing and decoded-edge indicators.

- Bond score shape is `[batch, atoms, atoms]`; active-pair analyses use upper-triangle atom pairs whose atoms are active in the decoder flow mask and present in source or target H5 tensors.

| direction | stage | n | official | edit F1 | formed F1 | center F1 | invalid | source-equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retro | s0 | 5007 | 0.0405 | 0.3832 | 0.0684 | 0.4674 | 0.1386 | 0.3124 |
| retro | smid | 5007 | 0.0997 | 0.4998 | 0.1927 | 0.6046 | 0.1430 | 0.1897 |
| retro | s1 | 5007 | 0.6441 | 0.8868 | 0.8868 | 0.9418 | 0.1166 | 0.0046 |
