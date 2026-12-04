# Reconstruction Crossing Summary

- Crossing uses the official rounded/clamped decoder bond tensor as the decision boundary proxy.

- `decoder_formed`: target bond absent at Smid and present at S1 for decoder-facing formed edges.

- `decoder_edit`: Smid rounded bond is not the decoder target order and S1 rounded bond is the decoder target order.

| scope | group | metric | numerator | denominator | rate |
| --- | --- | --- | --- | --- | --- |
| all | all=all | decoder_formed | 7411 | 12242 | 0.6054 |
| all | all=all | decoder_edit | 8586 | 16457 | 0.5217 |
| all | all=all | wrong_edge | 869 | 2145222 | 0.0004 |
| all | all=all | competing_smid_fp | 1058 | 1241 | 0.8525 |
