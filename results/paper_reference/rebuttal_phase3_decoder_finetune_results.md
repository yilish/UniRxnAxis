# Phase 3 Results: Decoder-Only Fine-Tuning

## Outcome

**Run status: VALID.** The reproduction gate passed, fine-tuning used only the
USPTO-50K train split, all non-decoder parameters remained frozen, and the
post-FT S1 sanity guard passed.

> After decoder-only fine-tuning on train-split displacements, test z_target
> decode goes 0.111 -> 0.628, Smid goes 0.100 -> 0.627, while S1 holds at
> 0.642 (pre-FT 0.644, within CI). This attributes **most** of the original low
> parallel/endpoint decode to decoder extrapolation (OOD) rather than a
> geometrically meaningless direction. The residual-only vs Smid asymmetry
> after FT is 0.0058 (pre-FT 0.5307).

The z_target gain is 0.516876 [0.501887, 0.530867], closing 96.97% of the
pre-FT z_target-to-S1 top-1 gap. The residual-only-minus-Smid gap changes by
-0.524865 [-0.538856, -0.509087] and is no longer distinguishable from zero
after fine-tuning: 0.005792 [-0.001398, 0.013381].

## Setup And Split Hygiene

- Source checkpoint:
  `/home/yshen7/dev/FlowNERF/experiments/20260313-164030_urf_joint_v1.1_adapter/flow_nerf_baseline_epoch_1809.pt`
- Source checkpoint SHA-256:
  `47c8800d85374ef0d6b6f02e7ad30872869b3f7f1eef313dbc7b27de7b91f392`
- Source epoch: 1809; lambda: 0.1; direction: retro.
- Fine-tuning displacement set: USPTO-50K **train** split only, 40,008 samples.
- Model-selection monitors: full **train** split only, 40,008 samples.
- Reported evaluation set: held-out retro **test** split only, 5,007 samples.
- The test split was not used during fine-tuning, stopping, or checkpoint
  selection. It was evaluated once after epoch 3 had been selected.
- Metrics and masks are the unchanged Phase 1 evaluator definitions.
- Confidence intervals use sample-level bootstrap with 1,000 replicates and
  seed 42. Pre/post deltas use paired sample resampling.

## Pre-FT Reproduction Gate

Gate status: **PASS**. Every Table 4 target is inside its reproduced 95% CI
and matches the reported value after rounding.

Each cell is `mean [95% CI]`.

| State (implementation variant) | Top-1 | Edit-pair F1 | Formed-bond F1 | Center-atom F1 |
|---|---:|---:|---:|---:|
| S0 (`no_update`) | 0.040543 [0.035151, 0.045541] | 0.383173 [0.373544, 0.391758] | 0.068392 [0.061453, 0.075297] | 0.467403 [0.456843, 0.477180] |
| Smid (`parallel_only`) | 0.099660 [0.091467, 0.108253] | 0.499828 [0.490015, 0.509310] | 0.192679 [0.182130, 0.203666] | 0.604605 [0.594690, 0.614058] |
| S0+Delta z_perp (`residual_only`) | 0.630318 [0.617336, 0.642306] | 0.879858 [0.871613, 0.887389] | 0.876145 [0.868074, 0.883930] | 0.937052 [0.932159, 0.942246] |
| S1 (`full`) | 0.644098 [0.631111, 0.657280] | 0.886797 [0.879275, 0.895326] | 0.886760 [0.878416, 0.894257] | 0.941774 [0.937000, 0.946526] |
| z_target (`target_encoder_oracle`) | 0.111045 [0.102457, 0.119433] | 0.508211 [0.499040, 0.517546] | 0.207085 [0.196169, 0.217572] | 0.613758 [0.602896, 0.623803] |

## Fine-Tuning Recipe

- Trainable scope: decoder phi only, comprising `M_decoder` and
  `delta_fuser` (ffuse), including transformer, latent, bond, element, charge,
  and aromaticity heads.
- Trainable parameters: 242 tensors / 8,420,642 elements.
- Frozen parameters: encoder, URF/Ftheta, and adapter; 192 tensors /
  7,746,561 elements.
- Mixture weights: realized S1 0.5; z_target 1/6; parallel-only 1/6;
  residual-only 1/6. All four members use the same ground-truth retro target.
- Optimizer: AdamW; learning rate 1e-4; weight decay 1e-4.
- Precision: bf16 autocast; batch size 64; gradient clipping norm 1.0.
- Schedule: maximum 3 epochs, minimum 2 epochs, seed 42.
- Fixed train S1 floor: baseline S1 minus 0.005 = 0.812462.
- Plateau rule: train z_target minimum improvement 0.005, patience 1 after
  the minimum epoch.
- Selection rule: highest full-train z_target top-1 among epochs meeting the
  fixed train S1 floor; ties use lower train mixture loss.
- Stop reason: maximum epoch reached. Selected epoch: 3.

Selected checkpoint:
`/home/yshen7/dev/FlowNERF/analysis/readout/outputs/20260731_rebuttal_phase3/train/decoder_finetuned_best.pt`

Selected checkpoint SHA-256:
`46bb5509f0c0295e43549987faa4d6c438c43afec77220edfa9f007adda4dcd4`

## Train Curve

All decode monitors below are computed on the full 40,008-sample train split.
Loss columns are means for the corresponding mixture member.

| Epoch | Mixture loss | S1 loss | z_target loss | Parallel loss | Residual loss | Train S1 top-1 | Train z_target top-1 | S1 eligible |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | - | - | - | - | - | 0.817462 | 0.119926 | baseline |
| 1 | 0.568980 | 0.032578 | 1.667733 | 1.573313 | 0.075099 | 0.813137 | 0.743626 | yes |
| 2 | 0.258737 | 0.032375 | 0.725039 | 0.680896 | 0.049363 | 0.814512 | 0.770046 | yes |
| 3 | 0.183509 | 0.034990 | 0.487124 | 0.461140 | 0.047818 | 0.813737 | 0.788067 | yes; selected |

## Post-FT Test Metrics

Each cell is `mean [95% CI]`.

| State (implementation variant) | Top-1 | Edit-pair F1 | Formed-bond F1 | Center-atom F1 |
|---|---:|---:|---:|---:|
| S0 (`no_update`) | 0.466347 [0.452561, 0.479933] | 0.789265 [0.780143, 0.797908] | 0.711004 [0.699375, 0.723327] | 0.863845 [0.856744, 0.870824] |
| Smid (`parallel_only`) | 0.627322 [0.614340, 0.640703] | 0.887098 [0.878965, 0.894470] | 0.886206 [0.878248, 0.894077] | 0.940839 [0.935870, 0.945674] |
| S0+Delta z_perp (`residual_only`) | 0.633114 [0.619932, 0.646095] | 0.883510 [0.875204, 0.890976] | 0.883558 [0.875486, 0.890834] | 0.939421 [0.934626, 0.944445] |
| S1 (`full`) | 0.641901 [0.628520, 0.655482] | 0.887502 [0.880193, 0.895754] | 0.887221 [0.879196, 0.894788] | 0.942537 [0.937547, 0.947381] |
| z_target (`target_encoder_oracle`) | 0.627921 [0.614140, 0.640703] | 0.886978 [0.879675, 0.894247] | 0.886239 [0.877967, 0.893920] | 0.941747 [0.936990, 0.946766] |

## Paired Pre/Post Comparison

Top-1 deltas are `post-FT - pre-FT`, paired by test sample.

| State | Pre-FT top-1 [95% CI] | Post-FT top-1 [95% CI] | Paired delta [95% CI] |
|---|---:|---:|---:|
| S0 | 0.040543 [0.035151, 0.045541] | 0.466347 [0.452561, 0.479933] | +0.425804 [0.411424, 0.439395] |
| Smid | 0.099660 [0.091467, 0.108253] | 0.627322 [0.614340, 0.640703] | +0.527661 [0.513077, 0.540848] |
| S0+Delta z_perp | 0.630318 [0.617336, 0.642306] | 0.633114 [0.619932, 0.646095] | +0.002796 [-0.002596, 0.008388] |
| S1 | 0.644098 [0.631111, 0.657280] | 0.641901 [0.628520, 0.655482] | -0.002197 [-0.006990, 0.002801] |
| z_target | 0.111045 [0.102457, 0.119433] | 0.627921 [0.614140, 0.640703] | +0.516876 [0.501887, 0.530867] |

Paired deltas for the three auxiliary metrics:

| State | Edit-pair F1 delta [95% CI] | Formed-bond F1 delta [95% CI] | Center-atom F1 delta [95% CI] |
|---|---:|---:|---:|
| S0 | +0.406092 [0.396405, 0.416276] | +0.642611 [0.629952, 0.654863] | +0.396442 [0.386051, 0.406879] |
| Smid | +0.387270 [0.377193, 0.397814] | +0.693527 [0.679841, 0.706256] | +0.336234 [0.326913, 0.345400] |
| S0+Delta z_perp | +0.003652 [0.000799, 0.006241] | +0.007412 [0.003663, 0.011111] | +0.002369 [0.000186, 0.004321] |
| S1 | +0.000705 [-0.001523, 0.002966] | +0.000461 [-0.001740, 0.002730] | +0.000764 [-0.001118, 0.002633] |
| z_target | +0.378768 [0.369659, 0.387733] | +0.679153 [0.666374, 0.692392] | +0.327988 [0.318830, 0.338010] |

## Sanity And Freeze Audits

- Mandatory S1 test guard: **PASS**. Post-FT S1 top-1 is 0.641901,
  above the pre-FT lower 95% bound of 0.631111.
- Paired S1 change: -0.002197 [-0.006990, 0.002801], with no significant
  degradation.
- Frozen-gradient audit: no frozen parameter received a gradient.
- Frozen-state audit: every frozen parameter hash is unchanged.
- Sampled frozen tensors are unchanged for encoder
  (`backbone.M_encoder.atom_encoder.aroma_embedding.weight`), URF/Ftheta
  (`flow_scale`), and adapter
  (`forward_adapter.blocks.0.attn.in_proj_bias`).
- Decoder-state audit: 208 trainable tensors changed and 34 trainable tensors
  remained byte-identical.
- STOP flags: none. Invalid flags: none.

## Interpretation Boundary

The direct causal result is that changing only decoder parameters, using
train-split exposure, makes both z_target and Smid decode on held-out test at
approximately the preserved S1 level. Therefore the original 0.111/0.100
scores are not evidence that those latent states are intrinsically
geometrically meaningless; decoder training and extrapolation account for
most of the observed gap.

However, S0 was not a fine-tuning mixture member and also rises sharply, from
0.040543 to 0.466347. Because every fine-tuning mixture member shared the same
S0 context and ground-truth target, the decoder may have learned a broad
source-to-target shortcut or reduced its dependence on the supplied
displacement. Thus this experiment cleanly establishes **decoder-training
dependence/OOD sensitivity**, but by itself does not establish the stronger
claim that the decoder learned to use the semantic content of
`z_target - S0` specifically.

## Artifacts

- Training recipe:
  `analysis/readout/outputs/20260731_rebuttal_phase3/train/recipe.json`
- Training curve:
  `analysis/readout/outputs/20260731_rebuttal_phase3/train/training_curve.csv`
- Training audit:
  `analysis/readout/outputs/20260731_rebuttal_phase3/train/training_summary.json`
- Post-FT evaluation:
  `analysis/readout/outputs/20260731_rebuttal_phase3/post_ft_eval/evaluation_summary.json`
- Paired comparison:
  `analysis/readout/outputs/20260731_rebuttal_phase3/phase3_comparison.json`
- Paired metric CIs:
  `analysis/readout/outputs/20260731_rebuttal_phase3/paired_pre_post_bootstrap_ci.csv`
