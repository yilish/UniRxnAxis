# Layer-wise Encoder Reaction-Class Readout

## Setup

- Shared encoder depth for this checkpoint: `8` Transformer encoder layers.
- Forward uses the reactant-side source graph as encoder input; retro uses the product-side source graph.
- Stages included: every encoder layer output, `encoder_final`, `urf_step_0` (pre-URF state), and `urf_step_1` (post-URF state).
- `encoder_final` and `urf_step_0` are expected to coincide in the current implementation because URF starts from the final encoder output.
- Probe: 5-fold cross-validated linear ridge classifier on pooled graph embeddings over the full USPTO-50K test split (`5007` samples).

## Metrics

| Direction | Stage | Accuracy | Balanced Acc | Macro-F1 |
| --- | --- | --- | --- | --- |
| forward | E1 | 0.8334 | 0.6214 | 0.6714 |
| forward | E2 | 0.8508 | 0.6629 | 0.7102 |
| forward | E3 | 0.8668 | 0.6976 | 0.7463 |
| forward | E4 | 0.8668 | 0.7141 | 0.7596 |
| forward | E5 | 0.8714 | 0.7110 | 0.7563 |
| forward | E6 | 0.8756 | 0.7229 | 0.7685 |
| forward | E7 | 0.8732 | 0.7338 | 0.7831 |
| forward | E8 | 0.8828 | 0.7451 | 0.7966 |
| forward | EncFinal | 0.8828 | 0.7451 | 0.7966 |
| forward | S0 | 0.8826 | 0.7449 | 0.7965 |
| forward | S1 | 0.8598 | 0.6805 | 0.7359 |
| retro | E1 | 0.8123 | 0.5890 | 0.6219 |
| retro | E2 | 0.8406 | 0.6266 | 0.6681 |
| retro | E3 | 0.8518 | 0.6530 | 0.7092 |
| retro | E4 | 0.8454 | 0.6672 | 0.7247 |
| retro | E5 | 0.8494 | 0.6800 | 0.7364 |
| retro | E6 | 0.8536 | 0.6818 | 0.7409 |
| retro | E7 | 0.8458 | 0.6524 | 0.7069 |
| retro | E8 | 0.8578 | 0.7020 | 0.7585 |
| retro | EncFinal | 0.8578 | 0.7020 | 0.7585 |
| retro | S0 | 0.8578 | 0.7020 | 0.7585 |
| retro | S1 | 0.8236 | 0.6169 | 0.6792 |

## Interpretation

- `forward`: reaction_class readability mostly increases through encoder depth; macro-F1 peaks at `encoder_layer_8` (0.7966), `encoder_final` is `0.7966`, and `urf_step_1` is `0.7359`.
- `forward`: relative to the encoder peak, `urf_step_1` changes macro-F1 by `-0.0607`.
- `retro`: reaction_class readability mostly increases through encoder depth; macro-F1 peaks at `encoder_layer_8` (0.7585), `encoder_final` is `0.7585`, and `urf_step_1` is `0.6792`.
- `retro`: relative to the encoder peak, `urf_step_1` changes macro-F1 by `-0.0794`.

## Questions

- Reaction-class readability can now be inspected layer by layer rather than only at the encoder/URF boundary.
- The main comparison to watch is the best encoder-stage readability versus `urf_step_1`.
- Similar forward/retro curves would suggest a shared encoder-depth effect; different curves would suggest direction-specific organization before the URF bottleneck.