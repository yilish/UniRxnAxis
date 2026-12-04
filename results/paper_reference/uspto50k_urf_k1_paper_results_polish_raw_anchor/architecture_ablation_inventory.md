| ablation | exists | location | status | use | reviewer question |
| --- | --- | --- | --- | --- | --- |
| K=0 / no URF update | partial | analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_parallel_vs_residual_raw_anchor/sample_predictions.csv | no_update variant official accuracy available | main/appendix | Answers whether update displacement matters. |
| split vs unified | yes | analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor/unified_vs_split_summary.md | transport/retrieval/readout comparisons available | main concise + appendix | Answers why unified substrate is needed. |
| no adapter | unclear | experiments directories contain adapter/non-adapter checkpoints but no polished audit table found | not enough | future optional | Would answer adapter-specificity concern. |
| reaction class token | partial | experiments with rxn_class_token_prepend checkpoints exist; no integrated result table found | not enough | future optional | Would answer conditioning-token dependence. |
| no joint training | partial | forward-only/retro-weighted experiment checkpoints exist; no full audit table found | not enough | future optional | Would answer whether bidirectional joint training is required. |
| no endpoint alignment | no | not found in current outputs | missing | do not block | Would isolate endpoint supervision pressure. |
| no decoder anchor | no | not found in current outputs | missing | do not block | Would address decoder shortcut/anchor reliance. |
| bidirectional cycle signature | yes | /home/yshen7/dev/FlowNERF/analysis/readout/outputs/uspto50k_urf_k1_bidirectional_cycle_signature_audit/bidirectional_cycle_signature_final_note.md | cycle signature readouts and risk metrics available | appendix | Supports bidirectional substrate claim. |
