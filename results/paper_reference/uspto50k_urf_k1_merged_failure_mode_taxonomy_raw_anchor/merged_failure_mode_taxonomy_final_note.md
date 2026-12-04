# Merged Failure Mode Taxonomy Final Note

Conclusion strength: **Moderate**.

1. The 4+1 merged endpoint taxonomy is clearer than the fine labels for paper narration: it compresses wrong RETRO samples into stage-level output categories with endpoint non-mixed coverage 1.000. The latent side has non-mixed coverage 0.966.
2. The endpoint-latent conceptual diagonal is reasonably supported; mean available diagonal row fraction is 0.650.
3. Strong latent counterparts: Endpoint Program Error -> Latent Program / Parallel Failure (0.858); Endpoint Dosage Error -> Latent Dosage Failure (0.886); Endpoint Decoder / Exact-Realization Error -> Latent Decoder Realization Failure (0.969).
4. Informative off-diagonal patterns: Endpoint Refinement / Edge-Selection Error mostly maps to Latent Program / Parallel Failure (503/1217); Endpoint Nonresponsive / Collapse mostly maps to Latent Refinement / Residual Failure (137/272).
5. Chemist-facing audit value: the paired label separates the final output symptom from the inferred internal stage, so a local-looking endpoint error can be flagged as a possible upstream program/anchor issue rather than only a surface edge-selection error.
6. This supports the claim that the audit reports not only what is wrong in the output, but where the internal transformation appears to fail.

## Focus Group Snapshot

| group type | group | n | acc | dominant endpoint | dominant latent |
| --- | --- | --- | --- | --- | --- |
| class_3 | class_3 | 567 | 0.563 | Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure |
| class_6 | class_6 | 824 | 0.546 | Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure |
| bond_edit_count_3plus | bond_edit_count=3+ | 1394 | 0.519 | Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure |
| reaction_class | 3 | 567 | 0.563 | Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure |
| reaction_class | 6 | 824 | 0.546 | Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure |
| bond_edit_count_bucket | 3+ | 1394 | 0.519 | Endpoint Refinement / Edge-Selection Error | Latent Program / Parallel Failure |

## Caveats

- All labels are proxy-based automatic model-side diagnostics, not human chemical adjudication.
- Multi-label compression loses fine-grained detail from the original endpoint and latent taxonomies.
- Mixed / Ambiguous is retained and should not be hidden in paper-facing tables.
- The analysis does not use Schneider/TPL, retraining, or heavy decode reruns.
- Selected examples still require manual review before use in a paper.
