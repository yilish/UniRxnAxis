# Functional Summary

## Setup

- Intervention point: the task-adapted endpoint latent `endpoint_lbd` immediately before `_compose_decoder_input(...)`.

- `S0/no_update` uses raw unadapted `anchor_enc`; `S1/full` uses the normal task-adapted endpoint latent.

- `full` uses the normal `S1` endpoint latent.

- `parallel_only` keeps only the projection of the URF update onto the endpoint displacement direction.

- `residual_only` drops that shared endpoint-directed component and keeps only the orthogonal residual.

- `no_update` uses `S0` directly.

- Forward uses the accepted official forward oracle-target-support correctness; retro uses the official blind-retro correctness.

## Metrics

| direction | variant | accuracy | drop_vs_full |
| --- | --- | --- | --- |
| forward | full | 0.8832 | 0.0000 |
| forward | parallel_only | 0.8816 | 0.0016 |
| forward | residual_only | 0.8802 | 0.0030 |
| forward | no_update | 0.8694 | 0.0138 |
| retro | full | 0.6441 | 0.0000 |
| retro | parallel_only | 0.0997 | 0.5444 |
| retro | residual_only | 0.6303 | 0.0138 |
| retro | no_update | 0.0405 | 0.6036 |

## Interpretation

- Forward: `full=0.8832`, `parallel_only=0.8816`, `residual_only=0.8802`, `no_update=0.8694`.

- Retro: `full=0.6441`, `parallel_only=0.0997`, `residual_only=0.6303`, `no_update=0.0405`.

- The drop from `full` to `parallel_only` isolates the cost of removing the residual: forward `0.0016`, retro `0.5444`.

- The drop from `full` to `residual_only` isolates the cost of removing the shared endpoint-directed commitment: forward `0.0030`, retro `0.0138`.

- If `parallel_only` stays close to `full`, then the endpoint-directed component is sufficient for most performance. If it falls meaningfully below `full`, then the orthogonal residual is functionally important despite its small norm.