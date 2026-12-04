# 20260506_062832 Paper Rerun Manifest

- Run root: `analysis/readout/outputs/20260506_062832_paper_rerun`
- Required S0 definition: `S0 = H0 = Enc(G_source)`
- Required source for supported scripts: `--s0-source raw_anchor`
- Command log: `analysis/readout/outputs/20260506_062832_paper_rerun/logs/commands.tsv`
- Provenance report: `analysis/readout/outputs/20260506_062832_paper_rerun/s0_source_validation_summary.md` and `.csv`
- Deliverable inventory: `analysis/readout/outputs/20260506_062832_paper_rerun/deliverable_inventory.csv`
- Final process state: no python experiment process was still running when this manifest was written.

## Experiment Deliverables
| Paper item / script | Output dir | raw_anchor? | Key files |
|---|---:|---:|---|
| Endpoint dumps (`dump_hidden_states.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_forward_test_0samples; uspto50k_urf_retro_test_0samples` | yes | hidden_dump.pt, dump_manifest.json, labels.csv |
| K1 full test/readouts (`analyze_k1_fulltest.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_fulltest_raw_anchor` | yes | readout_summary.md, reaction_class_probe_metrics.csv, bond_edit_probe_metrics.csv, final_correctness_probe_metrics.csv, reaction_class_comparison.png |
| Opposite endpoint probe (`opposite_endpoint_probe_audit.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/opposite_endpoint_probe_audit_raw_anchor` | yes | opposite_endpoint_probe_report.md, role_gap_summary.csv, reaction_type_probe_metrics.csv, edit_count_probe_metrics.csv, reaction_center_probe_metrics.csv |
| Unified vs split observation window (`unified_vs_split_observation_window.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor` | yes | unified_vs_split_summary.md, cross_direction_transfer_comparison.csv, retrieval_metrics_comparison.csv, unified_vs_split_auc.png, unified_vs_split_retrieval.png |
| Delta decomposition (`analyze_delta_z.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_delta_z_analysis_raw_anchor` | yes | delta_z_summary.md/json, delta_z_metrics.csv, delta_z_grouped_summary.csv, delta_z_alignment.png |
| Selective ablation (`selective_ablation.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_selective_ablation_raw_anchor` | yes | selective_ablation_summary.json, retro_class_selective_ablation.csv/png, retro_bond_edit_selective_ablation.csv/png |
| Intermediate state decode (`intermediate_state_decode.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_intermediate_state_decode_raw_anchor` | yes | stage_decode_metrics.csv, stage_grouped_summary.md, perp_path_metrics.csv, perp_path_plot.png |
| Parallel preconditioner (`parallel_preconditioner_audit.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_parallel_preconditioner_raw_anchor` | yes | parallel_control_summary.md/json/csv, parallel_dosage_summary.md/json/csv, parallel_preconditioning_summary.md/json/csv |
| Prototype shortcut (`prototype_shortcut.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_prototype_shortcut_raw_anchor` | yes | prototype_shortcut_summary.json, prototype_replacement_metrics.csv/png, prototype_blend_metrics.csv/png |
| Reconstruction residual audit (`reconstruction_parallel_residual_audit.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_reconstruction_parallel_residual_audit_raw_anchor` | yes | reconstruction_*_summary.md, reconstruction_*_metrics.csv, reconstruction_overview.png, residual_control_* |
| Decoder gradient residual alignment (`decoder_gradient_residual_alignment.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_decoder_gradient_residual_alignment_raw_anchor` | yes | gradient_*_metrics.csv, gradient_*_summary.md, directional_derivative_barplot.png, node_gradient_residual_overlap.png |
| Residual dosage response (`residual_dosage_response.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_residual_dosage_response_raw_anchor` | yes | dosage_global_metrics.csv, dosage_global_summary.md, dosage_global_plot.png, dosage_grouped_metrics.csv |
| Layerwise class readout (`layerwise_class_readout.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_layerwise_class_readout_raw_anchor` | yes | layerwise_reaction_class_metrics.csv, layerwise_reaction_class_summary.md/json, layerwise_reaction_class_plot.png |
| Node residual audit (`node_residual_audit.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_node_residual_audit_raw_anchor` | yes | node_center_detection_metrics.csv, node_grouped_audit_summary.md, node_uncertainty_calibration_plot.png, residual_mechanism_card_manifest.csv |
| Family program centroid (`family_program_centroid_audit.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_family_program_centroid_audit_raw_anchor` | yes | family_program_centroid_metrics.csv/png, family_program_grouped_metrics.csv, family_program_typicality_final_note.md |
| Failure mode taxonomy (`failure_mode_taxonomy.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor` | yes | failure_mode_assignments.csv, failure_mode_grouped_metrics.csv, failure_mode_*summary.md, failure_mode_distribution.png |
| Two-layer failure mode taxonomy (`two_layer_failure_mode_taxonomy.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_two_layer_failure_mode_taxonomy_raw_anchor` | yes | two_layer_failure_assignments.csv, latent_failure_assignments.csv, endpoint_latent_*csv/png, two_layer_*summary.md |
| Merged failure mode taxonomy (`merged_failure_mode_taxonomy.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_merged_failure_mode_taxonomy_raw_anchor` | yes | merged_failure_mode_assignments.csv, merged_failure_grouped_metrics.csv, merged_endpoint_latent_heatmap.png, merged_*summary.md |
| Adaptive residual dosage (`adaptive_residual_dosage.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_adaptive_residual_dosage_raw_anchor` | yes | adaptive_alpha_selector_metrics.csv, adaptive_alpha_oracle_metrics.csv, adaptive_alpha_best_distribution.png, adaptive_alpha_final_note.md |
| Adaptive residual dosage v2 (`adaptive_residual_dosage_v2.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_adaptive_residual_dosage_v2_raw_anchor` | yes | adaptive_alpha_v2_rule_selector_metrics.csv, adaptive_alpha_v2_supervised_metrics.csv, selected_alpha_distribution.png, feature_importance.png |
| Residual dosage rescue retune (`tune_residual_dosage_rescue.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_residual_dosage_rescue_retune_raw_anchor` | yes | residual_dosage_rescue_retune_summary.md, retuned_rule_metrics.csv, retuned_rule_cv_metrics.csv, retuned_rule_constraint_frontier.md/csv, retuned_rescue_break_tradeoff.png |
| Residual dosage rescue retune, fine alpha grid (`tune_residual_dosage_rescue.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_residual_dosage_rescue_retune_fine_raw_anchor` | yes | residual_dosage_rescue_retune_summary.md, retuned_rule_metrics.csv, retuned_rule_cv_metrics.csv, retuned_rule_constraint_frontier.md/csv, retuned_selected_alpha_distribution.png |
| Delta decomposition visualization (`visualize_delta_decomposition_space.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_delta_decomposition_space_viz_raw_anchor` | yes | retro_delta_decomposition_summary.md, PCA/t-SNE coordinates CSVs, PCA/t-SNE PNGs |
| Paper polish (`paper_results_polish.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_paper_results_polish_raw_anchor` | yes | section4_results_paragraphs.md, bootstrap_ci_summary.md/csv, audit_metrics_table.csv, revised_section4_structure.md |
| Extra target encoder oracle (`target_encoder_oracle_audit.py`) | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_target_encoder_oracle_raw_anchor` | yes | target_encoder_oracle_summary.md/json, target_encoder_oracle_metrics.csv |

## Command Status
| Command id | Output dir | Exit | Duration sec |
|---|---|---:|---:|
| `dump_forward` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_forward_test_0samples` | 0 | 183.0 |
| `dump_retro` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_retro_test_0samples` | 0 | 177.0 |
| `parallel_vs_residual` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_parallel_vs_residual_raw_anchor` | 0 | 257.0 |
| `intermediate_state_decode` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_intermediate_state_decode_raw_anchor` | 0 | 344.0 |
| `gradient` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_decoder_gradient_residual_alignment_raw_anchor` | 0 | 437.0 |
| `parallel_preconditioner` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_parallel_preconditioner_raw_anchor` | 0 | 559.0 |
| `dosage` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_residual_dosage_response_raw_anchor` | 0 | 481.0 |
| `analyze_k1_fulltest` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_fulltest_raw_anchor` | 1 | 624.0 |
| `layerwise_class_readout` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_layerwise_class_readout_raw_anchor` | 0 | 225.0 |
| `analyze_delta_z` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_delta_z_analysis_raw_anchor` | 0 | 187.0 |
| `node_residual_audit` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_node_residual_audit_raw_anchor` | 0 | 142.0 |
| `analyze_k1_fulltest_retry` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_fulltest_raw_anchor` | 0 | 439.0 |
| `reconstruction` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_reconstruction_parallel_residual_audit_raw_anchor` | 0 | 1368.0 |
| `family_program_centroid` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_family_program_centroid_audit_raw_anchor` | 0 | 735.0 |
| `failure_mode_taxonomy` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor` | 1 | 30.0 |
| `failure_mode_taxonomy_retry` | `/home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor` | 0 | 31.0 |
| `two_layer_failure_mode_taxonomy` | `/home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_two_layer_failure_mode_taxonomy_raw_anchor` | 0 | 35.0 |
| `target_encoder_oracle` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_target_encoder_oracle_raw_anchor` | 0 | nan |
| `selective_ablation` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_selective_ablation_raw_anchor` | 0 | 2405.0 |
| `adaptive_residual_dosage` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_adaptive_residual_dosage_raw_anchor` | 0 | 615.0 |
| `merged_failure_mode_taxonomy` | `/home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_merged_failure_mode_taxonomy_raw_anchor` | 0 | 10.0 |
| `prototype_shortcut` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_prototype_shortcut_raw_anchor` | 0 | 1906.0 |
| `adaptive_residual_dosage_v2` | `/home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_adaptive_residual_dosage_v2_raw_anchor` | 0 | 242.0 |
| `visualize_delta_decomposition_space` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_delta_decomposition_space_viz_raw_anchor` | 0 | 66.0 |
| `unified_vs_split` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor` | 0 | 2122.0 |
| `paper_results_polish` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_urf_k1_paper_results_polish_raw_anchor` | 0 | 14.0 |
| `opposite_endpoint_probe_audit` | `analysis/readout/outputs/20260506_062832_paper_rerun/opposite_endpoint_probe_audit_raw_anchor` | 1 | 100.0 |
| `unified_retro_train_cache` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor/cache` | 1 | 1.0 |
| `unified_retro_train_cache_retry` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor/cache` | 1 | 1.0 |
| `unified_retro_train_cache_retry2` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor/cache` | 0 | 375.0 |
| `opposite_endpoint_probe_audit_retry` | `analysis/readout/outputs/20260506_062832_paper_rerun/opposite_endpoint_probe_audit_raw_anchor` | 127 | 0.0 |
| `opposite_endpoint_probe_audit_retry2` | `analysis/readout/outputs/20260506_062832_paper_rerun/opposite_endpoint_probe_audit_raw_anchor` | 1 | 153.0 |
| `opposite_missing_object_caches` | `analysis/readout/outputs/20260506_062832_paper_rerun/uspto50k_unified_vs_split_observation_window_raw_anchor/cache` | 0 | 841.0 |
| `opposite_endpoint_probe_audit_retry3` | `analysis/readout/outputs/20260506_062832_paper_rerun/opposite_endpoint_probe_audit_raw_anchor` | 0 | 253.0 |

## Fresh Key Numbers
| Quantity | Fresh raw-anchor value | Previous value noted during rerun | Delta |
|---|---:|---:|---:|
| Intermediate forward S0 official accuracy | 0.869383 | 0.883400 | -0.014017 |
| Intermediate forward Smid official accuracy | 0.881566 | 0.889000 | -0.007434 |
| Intermediate retro S0 official accuracy | 0.040543 | 0.045500 | -0.004957 |
| Intermediate retro Smid official accuracy | 0.099660 | 0.124200 | -0.024540 |
| Intermediate retro S1 official accuracy | 0.644098 | 0.644100 | -0.000002 |
| Parallel residual retro parallel-only accuracy | 0.099660 | 0.124200 | -0.024540 |
| Parallel residual retro residual-only accuracy | 0.630318 | 0.614900 | +0.015418 |
| Parallel residual retro full accuracy | 0.644098 | 0.644100 | -0.000002 |
| Dosage alpha=0 official accuracy | 0.099660 | 0.124200 | -0.024540 |
| Dosage alpha=1 official accuracy | 0.644098 | 0.644100 | -0.000002 |
| Reconstruction decoder edit crossing rate | 0.521723 | 0.506000 | +0.015723 |
| Node retro total reaction-center AUROC | 0.994043 | 0.950100 | +0.043943 |

Additional fresh values:
- Fulltest reaction class probe accuracy: forward step0 `0.869782`, forward step1 `0.828041`, retro step0 `0.822249`, retro step1 `0.764729`.
- Adaptive dosage v1: consensus plateau `0.645696`, hybrid default `0.647494`, oracle `0.687038`.
- Adaptive dosage v2 best listed deployable rule: `0.647294` official accuracy.
- Residual dosage rescue retune on raw-anchor features: coarse alpha-grid conservative frontier `7 rescue / 0 break`, official `0.645496`, changed fraction `0.031556`; coarse 5-fold retuned diagnostic policy `52 rescue / 16 break`, official `0.651288`.
- Residual dosage rescue retune on the fine 15-alpha grid: zero-break frontier `13 rescue / 0 break`, official `0.6467`, changed fraction `0.0493`; low-change frontier `31 rescue / 4 break`, official `0.6495`, changed fraction `0.0447`; 5-fold retuned diagnostic policy `57 rescue / 10 break`, official `0.6535`.
- Opposite endpoint role gap table rows: `4` in `role_gap_summary.csv`.
- Delta-z aggregation audit: per-sample `cos_i^2 + r_perp_i^2` is consistent to numerical tolerance. The Figure 1 mismatch came from mixing `mean(cos_i)` with `mean(||Delta z_perp||) / mean(||Delta z||)`. Use `delta_z_aggregation_audit.md/csv` and report `mean r_perp_i`: forward `0.9322`, retro `0.7405`; if retaining the norm-ratio aggregate, label it separately as forward `0.9307`, retro `0.6859`.

## Main Paper Updates Needed
- Replace any old adapted-S0 headline numbers for S0/Smid, parallel-only, delta geometry, alpha=0 dosage, reconstruction crossing, gradient alignment, and node localization with the raw-anchor outputs above.
- For Figure 1 geometry, do not pair `mean(cos_i)` with `mean(||Delta z_perp||) / mean(||Delta z||)` in the identity `cos^2 + r_perp^2 = 1`. Either report per-sample means (`mean cos_i`, `mean r_perp_i`) with an explicit aggregation note, or report a separate norm-budget ratio without invoking the per-sample identity.
- If adding residual dosage rescue results, use the zero-break frontier as the conservative paper number. Treat higher-rescue retuned policies as diagnostic headroom because the parameter search uses the same test alpha sweep labels.
- The standalone fine-grid `adaptive_residual_dosage_v2.py` rerun was terminated with exit 143 after writing feature/oracle-label files only; the fine-grid rescue tuner consumed those feature files and completed successfully.
- S1/full endpoint accuracy is essentially unchanged where the endpoint is identical; intermediate/source-side and no-residual controls changed materially.
- Paper prose should describe transformation/update, endpoint alignment, and residual components. Avoid old continuous-motion framing in any refreshed Section 4 or appendix copy.
- Any table sourced from `paper_results_polish` should be regenerated from `uspto50k_urf_k1_paper_results_polish_raw_anchor`; the polish script was run with `--run-root` pointing at this rerun root.

## Failures and Fixes
| Failed command | Exit | Reason / fix | Final status |
|---|---:|---|---|
| `analyze_k1_fulltest` | 1 | Script hit `NameError: final_delta`; fixed variable name and reran. | resolved by later successful command where applicable |
| `failure_mode_taxonomy` | 1 | Relative output path failed inside `relative_to`; reran with absolute input/output dirs. | resolved by later successful command where applicable |
| `opposite_endpoint_probe_audit` | 1 | Required cross-direction raw-anchor object cache was missing; generated missing caches. | resolved by later successful command where applicable |
| `unified_retro_train_cache` | 1 | One-off cache command failed due local runtime/library environment; retried with corrected environment. | resolved by later successful command where applicable |
| `unified_retro_train_cache_retry` | 1 | Same cache generation retry still failed before environment correction. | resolved by later successful command where applicable |
| `opposite_endpoint_probe_audit_retry` | 127 | `python` not found under wrapper environment; reran with `/home/yshen7/anaconda3/bin/python`. | resolved by later successful command where applicable |
| `opposite_endpoint_probe_audit_retry2` | 1 | More single-direction cross-role object caches were missing; generated the remaining four caches and reran. | resolved by later successful command where applicable |

## Provenance Check
- Checked 322 text/CSV/JSON deliverables for explicit source markers after the delta-z aggregation audit update.
- No CSV/JSON file with an `s0_source` field had a non-raw value.
- 232 aggregate files do not embed the literal `raw_anchor`; they are still under raw-anchor output dirs and backed by command provenance. Details are in `s0_source_validation.csv`.
- Six text hits contain the string `adapted`, including validation self-references and benign raw/task-adapted state wording. Treat the substantive markdown hits as wording cleanup targets before copying into the manuscript; they did not contain non-raw `s0_source` field values.

## Script Changes Made for This Rerun
- Added or corrected `--s0-source raw_anchor` support/defaults across delta, selective ablation, intermediate decode, parallel preconditioner, prototype shortcut, reconstruction, gradient, dosage, node, family, adaptive dosage, visualization, opposite endpoint, fulltest, and polish scripts.
- Added fresh-run directory arguments/fallback label loading where old scripts assumed hard-coded outputs.
- Generated missing `labels.csv` files from fresh hidden dumps and missing raw-anchor object caches for cross-role endpoint probes.

## Notes
- Legacy filenames in some outputs still include older terminology; those names were left unchanged to avoid breaking downstream scripts.
- Optional failure-taxonomy inputs that were not rerun were pointed at empty directories to avoid silently mixing older optional artifacts.
- The target encoder oracle audit was also present in the command log and produced raw-anchor outputs, although it was beyond the originally enumerated core list.
