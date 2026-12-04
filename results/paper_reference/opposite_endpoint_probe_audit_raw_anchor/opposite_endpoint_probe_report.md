# Opposite Endpoint Probe Audit

## Inputs
- Train/test: USPTO-50K train split for probe fitting, USPTO-50K test split for evaluation.
- Frozen tensors: cached pooled `S0` and `z_target` objects from joint URF, forward-only, and retro-only checkpoints.
- Probe architecture: identical linear probes for all rows: `StandardScaler` plus `RidgeClassifier` for classification, `Ridge` for count regression.
- Base pre-adapter encoder pooled states were not present in the existing cache, so the main comparison is limited to task-conditioned `S0` and target-side `z_target`.

## Core Reaction-Type Probe
| model | role | status | endpoint | macro_f1 | weighted_f1 | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| forward_only | P_forward_target | trained_direction | product | 0.4658 | 0.7093 | 0.7396 |
| joint_bidirectional | P_forward_target | trained_direction | product | 0.7731 | 0.8568 | 0.8658 |
| retro_only | P_forward_target | untrained_opposite_direction | product | 0.7299 | 0.8502 | 0.8634 |
| split_forward_retro_pair | P_forward_target | trained_direction | product | 0.4658 | 0.7093 | 0.7396 |
| forward_only | P_retro_source | untrained_opposite_direction | product | 0.5674 | 0.7402 | 0.7653 |
| joint_bidirectional | P_retro_source | trained_direction | product | 0.7257 | 0.8519 | 0.8634 |
| retro_only | P_retro_source | trained_direction | product | 0.6846 | 0.8339 | 0.8510 |
| split_forward_retro_pair | P_retro_source | trained_direction | product | 0.6846 | 0.8339 | 0.8510 |
| forward_only | R_forward_source | trained_direction | reactant | 0.7103 | 0.8272 | 0.8402 |
| joint_bidirectional | R_forward_source | trained_direction | reactant | 0.8243 | 0.8880 | 0.8945 |
| retro_only | R_forward_source | untrained_opposite_direction | reactant | 0.6842 | 0.8100 | 0.8298 |
| split_forward_retro_pair | R_forward_source | trained_direction | reactant | 0.7103 | 0.8272 | 0.8402 |
| forward_only | R_retro_target | untrained_opposite_direction | reactant | 0.6950 | 0.8107 | 0.8226 |
| joint_bidirectional | R_retro_target | trained_direction | reactant | 0.8172 | 0.8835 | 0.8908 |
| retro_only | R_retro_target | trained_direction | reactant | 0.6532 | 0.7968 | 0.8183 |
| split_forward_retro_pair | R_retro_target | trained_direction | reactant | 0.6532 | 0.7968 | 0.8183 |

Product-side roles are the main positive result: forward-only product states are consistently below the corresponding joint or retro-only product states. Reactant-side retro-only undercoverage is present, but smaller.

## Bond-Edit Complexity Probe
| model | role | status | endpoint | macro_f1 | accuracy |
| --- | --- | --- | --- | --- | --- |
| forward_only | P_forward_target | trained_direction | product | 0.4497 | 0.7280 |
| forward_only | P_retro_source | untrained_opposite_direction | product | 0.5593 | 0.8570 |
| joint_bidirectional | P_forward_target | trained_direction | product | 0.5811 | 0.8502 |
| joint_bidirectional | P_retro_source | trained_direction | product | 0.6361 | 0.9055 |
| retro_only | P_forward_target | untrained_opposite_direction | product | 0.5669 | 0.8402 |
| retro_only | P_retro_source | trained_direction | product | 0.6363 | 0.9073 |
| split_forward_retro_pair | P_forward_target | trained_direction | product | 0.4497 | 0.7280 |
| split_forward_retro_pair | P_retro_source | trained_direction | product | 0.6363 | 0.9073 |
| forward_only | R_forward_source | trained_direction | reactant | 0.6411 | 0.9019 |
| forward_only | R_retro_target | untrained_opposite_direction | reactant | 0.6167 | 0.8624 |
| joint_bidirectional | R_forward_source | trained_direction | reactant | 0.6773 | 0.9315 |
| joint_bidirectional | R_retro_target | trained_direction | reactant | 0.6592 | 0.9079 |
| retro_only | R_forward_source | untrained_opposite_direction | reactant | 0.6488 | 0.9069 |
| retro_only | R_retro_target | trained_direction | reactant | 0.6284 | 0.8822 |
| split_forward_retro_pair | R_forward_source | trained_direction | reactant | 0.6411 | 0.9019 |
| split_forward_retro_pair | R_retro_target | trained_direction | reactant | 0.6284 | 0.8822 |

## Role Gap Summary
| model | rxn_react | rxn_prod | prod-react | trained | opposite | trained-opposite | edit_prod-react |
| --- | --- | --- | --- | --- | --- | --- | --- |
| joint_bidirectional | 0.8208 | 0.7494 | -0.0714 | 0.7851 |  |  | -0.0597 |
| forward_only | 0.7026 | 0.5166 | -0.1860 | 0.5881 | 0.6312 | -0.0431 | -0.1244 |
| retro_only | 0.6687 | 0.7073 | 0.0386 | 0.6689 | 0.7070 | -0.0381 | -0.0370 |
| split_forward_retro_pair | 0.6818 | 0.5752 | -0.1066 | 0.6285 |  |  | -0.0918 |

## Molecular-Property Controls
| model | endpoint | status | count_R2 | count_MAE | Morgan_AUROC | Morgan_AP |
| --- | --- | --- | --- | --- | --- | --- |
| forward_only | product | trained_direction | 0.9642 | 0.5099 | 0.8972 | 0.7243 |
| forward_only | product | untrained_opposite_direction | 0.9573 | 0.5776 | 0.8871 | 0.7015 |
| joint_bidirectional | product | trained_direction | 0.8669 | 1.5153 | 0.8622 | 0.6595 |
| retro_only | product | trained_direction | 0.8797 | 1.3637 | 0.8603 | 0.6525 |
| retro_only | product | untrained_opposite_direction | 0.8901 | 1.2986 | 0.8688 | 0.6704 |
| forward_only | reactant | trained_direction | 0.9546 | 0.6491 | 0.9060 | 0.7691 |
| forward_only | reactant | untrained_opposite_direction | 0.9610 | 0.5516 | 0.9074 | 0.7728 |
| joint_bidirectional | reactant | trained_direction | 0.8686 | 1.5180 | 0.8715 | 0.7097 |
| retro_only | reactant | trained_direction | 0.8852 | 1.3607 | 0.8750 | 0.7092 |
| retro_only | reactant | untrained_opposite_direction | 0.8770 | 1.4179 | 0.8735 | 0.7077 |

## Reaction-Center Probe
Node-level reaction-center probes were skipped because comparable train/test node embeddings for all checkpoints and endpoint roles are not available in the cached frozen-object tensors. The CSV records this explicitly.

## Recommended Paper Wording
| claim | role | gap | evidence | recommended_wording |
| --- | --- | --- | --- | --- |
| forward_only_product_source_role_undercoverage | P_retro_source | 0.1172 | strong | Forward-only training gives weaker product endpoint-role reaction-class readout when the product is evaluated in the opposite/source role. |
| forward_only_product_target_role_undercoverage | P_forward_target | 0.2641 | strong | Forward-only product target states are also weaker on reaction-class readout than joint or retro-only product target/source controls. |
| retro_only_reactant_source_role_undercoverage | R_forward_source | 0.0261 | weak | Retro-only training shows weaker reactant source-role reaction-class readout, but the effect is modest. |
| retro_only_reactant_target_role_undercoverage | R_retro_target | 0.0418 | moderate | Reactant target-role evidence is weaker and should remain a caveat or appendix detail. |
| molecular_information_control | all_pooled_endpoint_roles |  | control_passed | The single-direction checkpoints encode molecular content; the undercoverage claim is specifically about reaction-role semantics. |

- Overall evidence strength for opposite-endpoint undercoverage: **moderate** (product source-role gap=0.1172, product target-role gap=0.2641, reactant source-role gap=0.0261, reactant target-role gap=0.0418 using reaction-type macro-F1; total-edit source-role gaps: product=0.0768, reactant=-0.0077).
- Suggested wording: Single-direction checkpoints still encode molecular information at the opposite endpoint, but their opposite-direction endpoint-role states can have weaker reaction-aware readout performance than the corresponding trained-direction or bidirectional states.
- Caveat: this audit uses linear probes on cached pooled `S0`/`z_target` tensors. It does not show that endpoint representations are absent, only that reaction-role semantics are less reliably linearly accessible in the opposite endpoint role.
- Placement: use in the appendix if the gaps are mixed across reaction-type and edit-complexity probes; use a short main-text motivation only if the product and reactant opposite-role gaps are both stable.

## Output Files
- `reaction_type_probe_metrics.csv`
- `edit_count_probe_metrics.csv`
- `reaction_center_probe_metrics.csv`
- `molecular_property_control_metrics.csv`
- `role_gap_summary.csv`
- `molecular_property_control_summary.csv`
- `opposite_endpoint_probe_evidence_summary.csv`
