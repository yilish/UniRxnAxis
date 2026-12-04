# Residual Dosage Rescue Retune Summary

Inputs:
- S0/S1 convention: raw-anchor `S0 = Enc(G_source)`.
- V1 fine-grid output: `../uspto50k_urf_k1_adaptive_residual_dosage_raw_anchor_retune_fine`.
- V2 retuned output: this directory.
- Fine alpha grid: `0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1, 1.125, 1.25, 1.375, 1.5, 1.75, 2`.

Main comparison:

| run | alpha grid n | fixed alpha=1 | oracle | oracle-rescuable | best deployable rule | rule official | rescued | broken |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| old raw-anchor grid | 8 | 0.6441 | 0.6870 | 215 | `rule_s0.0005_c2_q0.55_p10_e1_m0` | 0.6473 | 16 | 0 |
| retuned fine grid | 15 | 0.6441 | 0.6934 | 247 | `rule_s-0.001_c1_q0.4_p10_e2_m-0.2` | 0.6529 | 46 | 2 |

Interpretation:
- The finer alpha grid increases diagnostic oracle headroom from `+0.0429` to `+0.0493` over fixed alpha=1.
- The retuned deployable rule recovers a materially larger share of that headroom: `46` alpha=1-wrong rescues with `2` alpha=1-correct breaks.
- The best OOF diagnostic selector is `oof_gb_direction_t0.55_bp2`, official `0.6533`, with `50` rescues and `4` breaks. This remains diagnostic because labels come from the RETRO test alpha sweep.
- The best deployable rule changes only `3.42%` of samples; most selected alpha remains `1.0`, so the policy is a conservative rescue layer rather than a broad replacement for the fixed endpoint.

Key files:
- `adaptive_alpha_v2_final_note.md`
- `adaptive_alpha_v2_all_selector_metrics.csv`
- `adaptive_alpha_v2_rule_selector_metrics.csv`
- `adaptive_alpha_v2_selected_alpha_distribution.csv`
- `retune_comparison_summary.csv`
