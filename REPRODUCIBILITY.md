# Reproducibility

This file records exactly what was run to produce the numbers in
[arXiv:2611.21423v1](https://arxiv.org/abs/2611.21423), what is released here,
and what cannot be reproduced from this repository. Gaps are listed with the
same weight as successes: if a number is not reproducible, the reason is stated
rather than omitted.

---

## 1. The released artifacts

### Checkpoints (release assets, `checkpoints/`)

| Arm | File | SHA-256 | Provenance |
|---|---|---|---|
| **joint** (the audited model) | `flow_nerf_baseline_epoch_1809.pt` | `47c8800d…7392` | run `20260313-164030_urf_joint_v1.1_adapter`, `forward_ratio=retro_ratio=0.5`, lr 3e-4, wd 1e-4 |
| forward-only | `flow_nerf_baseline_epoch_179.pt` | `f0b09cbc…ea0d` | run `20260315-171138_..._forward_1.0_retro_0.0`, lr 1e-4 |
| retro-only | `flow_nerf_baseline_epoch_1539.pt` | `926b574a…914e` | run `20260314-142746_urf_joint_v1`, `forward_ratio=0.0`, `retro_ratio=1.0`, lr 3e-4, wd 1e-5 |

The joint checkpoint's hash and the retro test split's hash are the two values
the paper's own audit logs pinned; see
`results/paper_reference/rebuttal_experiments_results.md`.

Three things to be aware of:

- **The three arms were not trained under one protocol.** The joint run used
  lr 3e-4 / wd 1e-4, the forward-only run lr 1e-4, the retro-only run
  lr 3e-4 / wd 1e-5. They are also read out at very different epochs
  (1809, 179, 1539). Table 2 compares them anyway; that comparison therefore
  carries a training-protocol difference as well as a direction-mixture
  difference. The paper does not state this.
- **The forward-only checkpoint is from epoch 179**, an order of magnitude
  earlier than the other two.
- The resolved configs for all three arms are in `configs/`
  (`urf_joint_v1.yaml`, `resolved_config_forward_only.yaml`,
  `resolved_config_retro_only.yaml`).

### Data

`data/uspto_50k/uspto50k_{train,val,test}.csv` are the USPTO-50K splits
(Schneider et al. 2016) as used; `unirxnflow_50k_*.h5` are the preprocessed
tensors built from them by `build_h5_dataset.py`. Test split = 5,007 reactions;
train = 40,008 (the number the decoder fine-tuning control reports). All six
hashes are in `CHECKSUMS.txt`.

Rebuilding the `.h5` files is RDKit-version sensitive, because that step
canonicalises and atom-maps and therefore decides which reactions are dropped.
`reproduce/00_build_h5.sh` rebuilds and then checks against `CHECKSUMS.txt`, and
tells you if your RDKit produced something different.

One warning about verifying the checkpoints. `sha256sum -c` follows symbolic
links, so it passes on a `checkpoints/*.pt` that is a link into a directory this
release does not contain -- which is exactly how the author's working tree had
them. After placing the three checkpoints, check that they are real files:

```bash
find checkpoints -type l
```

Anything printed there is a link, and the checkout is not self-contained even
though the hashes verify.

### Environment

The audit numbers in the paper were produced with, verified on the audit
machine:

```
python 3.10.18, torch 2.4.0 (CUDA 12.1), numpy 1.26.4, pandas 2.3.3,
h5py 3.15.1, scipy 1.15.3, scikit-learn 1.7.2, matplotlib 3.9.1,
rdkit 2024.3.3   -- single NVIDIA RTX 3090 (24 GB)
```

`environment.yml` pins this. **One exception:** the
`opposite_endpoint_probe_audit` step failed twice in that environment and was
finally run with a different interpreter (python 3.11.4, torch 2.10,
numpy 2.4) — see `results/paper_reference/original_commands.tsv`, rows
`opposite_endpoint_probe_audit_retry2/3`. The cross-role rows of Table 2 that
come from that step therefore were not produced in the pinned environment.

Training used 4× NVIDIA A10, about 10 h (~40 GPU-hours), as Table 25 states.

---

## 2. Which code produced which numbers

This matters because the two are **not the same revision**:

- **The audits** (`analysis/`, and everything `reproduce/run_audits.sh` runs)
  were run against the model code as it is in this repository's root. That is
  the tree the May 2026 paper rerun used.
- **The released checkpoint** was trained two months earlier, by a model file
  that has since changed substantially (≈555 lines differ in
  `models/urf_model.py`, ≈59 in `train_urf.py`), and with a config whose
  learning rate and weight decay differ from the repository copy
  (3e-4/1e-4 then, 1e-4/1e-5 in the later default).

So: **to audit the released checkpoint, use the repository root. To retrain the
released checkpoint, use `training_snapshot/`**, which holds the exact code,
the invocation (`cmd.txt`) and the resolved config
(`resolved_config.yaml`) from that run. Loading the checkpoint with the root
code works — that is how the paper's own numbers were produced — but the two
are not the same model file, and `training_snapshot/` is the authority on how
the weights came to exist.

### Deviations in this release from the machine it was packaged from

**No numerical code was touched.** The table below is the path changes, which
were made only to turn machine-specific constants into configurable ones.

Three further changes are not about paths and are listed separately in §5.17:
28 unused imports and 2 unreferenced functions were deleted, `run_audits.sh`
gained a free-space check, and `compare_to_paper.py` stopped reading every
reference file twice. None of them alters a computation, and §5.17 also says
which of them have and have not been re-validated by a full run.

| File | Change |
|---|---|
| `analysis/readout/common.py` | absolute `/home/yshen7/...` defaults replaced by repo-relative defaults overridable via `UNIRXNAXIS_RAW_DIR`, `UNIRXNAXIS_H5_ROOT`, `UNIRXNAXIS_CHECKPOINT`, `UNIRXNAXIS_OUTPUT_ROOT`; added `env_path()` helper |
| `analysis/readout/unified_vs_split_observation_window.py` | the three checkpoint constants now resolve under `checkpoints/`, overridable via `UNIRXNAXIS_{FORWARD,RETRO}_ONLY_CHECKPOINT` |
| `analysis/readout/endpoint_coverage_audit.py` | same three constants |
| `analysis/readout/parallel_preconditioner_audit.py` | `DEFAULT_CONFIG` now resolves to `training_snapshot/resolved_config.yaml`, overridable via `UNIRXNAXIS_TRAIN_CONFIG`. That file is byte-identical (SHA-256 `6981171a…`) to the `config.yaml` of the original run directory, which this release does not ship whole |
| `analysis/readout/build_labels.py` | the raw class-bucket CSV summary is skipped when `raw_50k_2048/uspto_50k_all.csv` is absent, instead of raising. It feeds only the descriptive `summary.md` / `dataset_summary.json` sidecars, which nothing downstream reads; `labels.csv` is written before it and is unaffected. See §5.12 |
| `analysis/readout/paper_results_polish.py` | the `source_file` and `location` columns are written relative to the repository root via a new `_src()` helper, instead of `str(path)`. They used to record each run's own absolute paths, which is where the author paths in the archived copies of `bootstrap_ci_summary_all.csv` and `architecture_ablation_inventory.{csv,md}` come from, and made two runs with identical numbers produce different files. Only those two columns change. See §5.15 |
| `analysis/readout/tune_residual_dosage_rescue.py`, `analysis/readout/visualize_offdiag_failure_batch.py` | default input/output directories were derived from the original run's tag `20260506_062832_paper_rerun`, which exists on no other machine; they now come from `UNIRXNAXIS_RUN_TAG` (exported by `reproduce/env.sh`). In `tune_residual_dosage_rescue.py` the three affected flags become required when that variable is unset, so a missing flag is an error rather than a silently wrong directory. `run_audits.sh` always passed them explicitly, so no pipeline run was affected |
| `experiments/rebuttal_444/{run,workflow,train_alignment_snapshot}.py` | the alignment-training interpreter was the author's absolute conda path; it now defaults to `sys.executable`, overridable via `UNIRXNAXIS_ALIGNMENT_PYTHON`. The value is only recorded in run metadata or used as a subprocess `argv[0]`, never compared |

One file is **new**, not a deviation:
`analysis/readout/delta_z_aggregation_audit.py` restores a step the original
run performed from a snippet that was not kept. Section 5.12 says what it
recomputes and to what agreement.

Everything else is byte-identical to the tree that produced the paper's audits,
minus untracked outputs, `__pycache__` and legacy entry points not on any audit
code path.

Checkpoint **filenames must stay as released**: the split-model cache embeds
the checkpoint stem in its filename
(`flow_nerf_baseline_epoch_1809_retro_test_raw_anchor_objects.pt`), so renaming
a checkpoint silently changes which cache a later step reads.

---

## 3. Running it

```bash
bash reproduce/run_audits.sh core      # joint checkpoint only, ~2.5 h on one 24 GB GPU
bash reproduce/run_audits.sh full      # all three checkpoints, ~5 h
python reproduce/compare_to_paper.py --run-root analysis/readout/outputs/<tag>
```

Every step writes `$RUN_ROOT/logs/<id>.log` and appends its exit code and
duration to `$RUN_ROOT/logs/commands.tsv`, mirroring the original run's log
(shipped as `results/paper_reference/original_commands.tsv`). **A failing step
does not abort the run** — that is deliberate, so that a partial run cannot be
mistaken for a clean one. Always read `commands.tsv` before believing a
reproduction.

`reproduce/run_audits.sh` is a faithful re-expression of that original log, with
the retries collapsed: the original run had seven failures that were fixed and
rerun (a `NameError`, a relative-path bug, four missing caches, and one missing
interpreter). The cache-generation steps those failures required are now
ordered explicitly before the step that needs them.

`compare_to_paper.py --self-test` checks the shipped reference bundle against the
published values with no GPU and no checkpoint. It passes on all 36 mapped
cells, maximum deviation 4.9e-5 — i.e. every one of those published numbers is
recomputable from the archived outputs, and the only differences are rounding to
the four decimals the paper prints.

---

## 4. Table-by-table status

"Auto-checked" means `reproduce/compare_to_paper.py` verifies the cell against
the published value. The other rows are produced by the pipeline but not
machine-compared, usually because the paper reports them as prose or as a
grouped breakdown.

| Table | Content | Produced by | Status |
|---|---|---|---|
| 1 | retro top-1 vs baselines | — | **Baselines copied from the cited papers, not rerun here.** Our two rows: joint 64.4 = Table 4 `S1`; retro-only 61.7 needs the retro-only checkpoint |
| 2 | macro-F1 by arm; AUC / R@1 | `unified_vs_split_observation_window.py`, `opposite_endpoint_probe_audit.py` | `full` stage. See the protocol caveats in §1 (arms trained differently) and §1 (different interpreter) |
| 3 | per-sample geometry | `analyze_delta_z.py` | **auto-checked** (4 cells) |
| 4 | retro state decoding | `intermediate_state_decode.py`, `eval_parallel_vs_residual.py`, `target_encoder_oracle_audit.py` | **auto-checked** (5 cells) |
| 5 | residual artifact controls | `reconstruction_parallel_residual_audit.py --run-residual-controls`, `prototype_shortcut.py` | **auto-checked** (6 of 9 cells; the three prototype rows are not mapped) |
| 6 | λ_align sweep | — | **Not reproducible, see §5.1** |
| 7 | decoder probes | `reconstruction_…py`, `decoder_gradient_residual_alignment.py`, `parallel_preconditioner_audit.py` | **auto-checked** (3 cells of block A) |
| 8 | dosage rescue | `adaptive_residual_dosage{,_v2}.py`, `tune_residual_dosage_rescue.py` | `full` stage. **Use the zero-break frontier as the headline number, see §5.4** |
| 9, 11–13 | definitions, selector internals, metric definitions | `paper_results_polish.py` | produced (`audit_state_definitions_table.csv`, `audit_metrics_table.csv`) |
| 10 | dosage α sweep | `residual_dosage_response.py` | **auto-checked** (5 cells) |
| 14 | norm ratios | `analyze_delta_z.py` | **auto-checked** (2 cells). Note the aggregation caveat in §5.5 |
| 15 | effective dimension | `analyze_effective_dimension.py` | produced. Not in the original command log — it was run separately — but its raw-anchor outputs are in the reference bundle |
| 16 | proxy controls | `reconstruction_…py` | produced |
| 20–22 | bootstrap 95% CIs | `paper_results_polish.py` | produced as `bootstrap_ci_summary_all.csv` (581 rows). Sample-level bootstrap; the resample count is a script argument (`--bootstrap-reps`), **the paper does not state it** |
| 23 | atom-level localisation | `node_residual_audit.py`, `decoder_gradient_residual_alignment.py` | produced |
| 24 | atypicality correlations | `family_program_centroid_audit.py` | `full` stage |
| 25 | architecture / budget | — | transcribed from `training_snapshot/resolved_config.yaml`; see §5.3 for what the paper omits |
| 26, 27 | parallel controls | `parallel_preconditioner_audit.py` | **auto-checked** (8 cells of Table 27) |
| 28–31 | failure taxonomy | `failure_mode_taxonomy.py` → `two_layer_…` → `merged_…` | `full` stage. Labels are automatic proxies, as the paper says |
| 32 | decoder fine-tuning | `analysis/readout/rebuttal_phase3.py` | **separate run**, see §5.6; results archived in `results/paper_reference/rebuttal_phase3_decoder_finetune_results.md` |
| 33 | `S0 + c·g` sweep | `experiments/rebuttal_444/target_axis_turning_point_sweep.py` | **separate run, not wired into `reproduce/`** |
| 34 | Graph2Edits transfer | — | **Needs the external Graph2Edits repository, see §5.2** |
| 35 | post-hoc retrieval | `experiments/rebuttal_444/latent_interface_procrustes.py` | **Needs external Graph2SMILES / EditRetro checkouts, see §5.2** |
| 36 | USPTO-MIT geometry | `analyze_delta_z.py` on MIT tensors | **MIT data not released here, see §5.7** |

---

## 5. Known gaps

### 5.1 Table 6 (λ_align sweep) is not reproducible from this release

The five λ_align values are five separate training runs. Their checkpoints are
**not released**: they were trained on a machine outside this project's storage,
and the audit trail shows the sweep was troubled rather than clean — of the
runs that were followed up, `λ=0.30, seed 43` and `λ=1.00, seed 42` were
"already qualitatively failed" at their validation-selected checkpoints, and
`λ=0.10, seed 43` later collapsed numerically although its pre-collapse
checkpoint retained the expected residual-dominant structure.

What is released is the knob: λ_align is `model.flow_weight` in the config
(`0.1` for the audited checkpoint). Retraining the sweep means five training
runs under one prespecified validation-checkpoint rule, which the sweep's own
notes say was not applied uniformly the first time. Treat Table 6 as a
sensitivity observation, not a reproducible result.

### 5.2 Tables 34–35 (cross-architecture transfer) need external code

Graph2Edits, Graph2SMILES and EditRetro are third-party repositories and are
not vendored here. The probe code that was applied to them is in
`experiments/rebuttal_444/` (`latent_interface_procrustes.py`,
`mapped_axis_decomposition.py`, `matched_component_swap.py`), but wiring it to
a fresh checkout of each baseline is not automated.

One thing the paper's framing deserves in plain terms: the transfer study is
mostly **negative**. EditRetro reaches stronger held-out retrieval than our own
Table 2 reference (AUC 0.9926, R@1 0.5866) while its mapped endpoint decodes at
0.04% and its residual merely reproduces the source state; Graph2SMILES gives a
nearly collinear aligned direction (cos 0.9984) with neither component
independently executable; T5Chem does not reach useful split alignment at
either interface. Emergent steering is scoped to UniRxnAxis, not claimed as an
architecture-general property.

### 5.3 The paper omits most training hyperparameters

Table 25 gives the architecture and the hardware budget but no optimizer,
learning rate, schedule, batch size, epoch count, seed or checkpoint-selection
rule. Those are recoverable only from the released configs, so for the record,
from `training_snapshot/resolved_config.yaml`:

```
optimizer AdamW, lr 3.0e-4, weight_decay 1.0e-4, grad_clip_norm 1.0,
batch_size 256, num_epochs 2000 (checkpoint read out at epoch 1809),
cosine schedule with 5 warmup epochs (start factor 0.2), min_lr 3.0e-5,
seed 42, bf16 AMP, forward_ratio 0.5 / retro_ratio 0.5,
flow_weight (= λ_align) 0.1, lambda_cycle 0.0, rxn_class conditioning disabled
```

Checkpoint selection for the audited model is **not** a validation rule: epoch
1809 is one saved checkpoint out of a 2000-epoch run saved every 10 epochs. The
paper does not state a selection criterion, and we do not claim one.

### 5.4 Table 8's dosage rescue number has a tuning caveat

The selector's thresholds were tuned against the same test α sweep that the
rescue is scored on. The original run's own manifest says to report the
conservative zero-break frontier and to treat the higher-rescue retuned
policies as diagnostic headroom. The rescue numbers are therefore an upper
bound on what a genuinely held-out selector would deliver.

### 5.5 Figure 1 / Table 3 vs Table 14 aggregation

`cos² + r⊥² = 1` holds per sample (verified to ~5e-7 in
`delta_z_aggregation_audit.csv`). It does **not** hold if you pair
`mean(cos_i)` with `mean(‖Δz⊥‖)/mean(‖Δz‖)`. Table 3 reports per-sample means
(`mean_cos`, `mean_r_perp_per_sample`); Table 14 reports the norm-budget ratio
(`ratio_mean_perp_norm_to_mean_delta_norm`). They are different quantities and
must not be substituted for one another.

That file is produced by `analysis/readout/delta_z_aggregation_audit.py`, which
emits both aggregations side by side together with the per-sample identity
residual, so the distinction stays checkable. See section 5.12 for why that
script had to be written for this release.

### 5.6 Table 32 (decoder fine-tuning) was a separate, controlled run

It is not part of `reproduce/run_audits.sh` because it trains. Its split
hygiene is documented in the archived report: fine-tuning used only the
USPTO-50K train split (40,008 displacements), monitors were train-split only,
and evaluation was the held-out test split. After fine-tuning, `z_target`
decode goes 0.111 → 0.628 and `S_mid` 0.100 → 0.627 while `S1` holds at 0.642,
i.e. most of the original parallel/endpoint decoding gap is decoder
extrapolation, not a geometrically meaningless direction. That is a substantial
qualification of the headline asymmetry and is why the run is archived here in
full.

### 5.7 USPTO-MIT (Table 36)

`build_h5_dataset.py` contains `build_uspto_mit_splits()`, which expects
`data/uspto_mit/{train,valid,test}.txt`, but `main()` does not call it. The MIT
tensors are not released here. Table 36 reports geometry only — no decoder
executability was measured on MIT.

### 5.8 Section 4.1's forward-only figure

The text reports forward prediction as 88.3% joint and 88.7% forward-only. The
88.3% matches `S1` forward top-1 (0.8832, auto-checked). **We could not locate
a table backing the 88.7% figure**, and the sentence containing it is garbled in
v1. Treat it as unverified pending a corrected version.

### 5.9 Stale reference constants printed by some scripts

`parallel_preconditioner_audit.py` prints a note comparing its result against
in-script constants `EXPECTED_RESIDUAL_ONLY = 0.6149` and `EXPECTED_SMID`.
Those are **pre-raw-anchor values**: the published residual-only figure is
0.6303, not 0.6149 (the 0.6149 is the older adapted-`S0` number that the May
rerun superseded). The constants are used only in a printed "previous
reference" line, never in an assertion, so they cannot fail a run — but do not
read that line as a reproduction check. The authoritative check is
`reproduce/compare_to_paper.py`. We left the constants untouched rather than
silently editing numbers inside an audit script.

### 5.10 Scripts in `analysis/readout/` that are not on the reproduction path

The directory contains the full exploratory set, not only the scripts behind
the paper. Of its 84 modules, 33 are on the reproduction path — 28 invoked as
steps by `reproduce/run_audits.sh` and 5 imported only for helper functions —
and **50 are never reached**. All 50 have a `__main__` block, so they are
runnable scripts rather than libraries; 14 of them are figure/plot scripts.

Several need inputs this release does not ship:

- `uspto_tpl_*.py` need `data/data_set.zip` (~166 MB)
- `fine_label_*.py`, `schneider_reconstruction_sweep.py` need
  `data/schneider50k_fine_level.tsv` (~25 MB)
- `checkpoint_sweep.py` scans `experiments/` for training runs, which a release
  checkout does not have

**Six of them cannot even be imported**, and the proximate cause is a missing
*module*, not a missing data file: `fine_label_baseline_sanity.py`,
`fine_label_readout.py` and `schneider_reconstruction_sweep.py` do
`from preprocess_legacy import label_unmapped_atoms`, and `preprocess_legacy`
is not in this repository; `fine_label_hierarchy.py`,
`uspto_tpl_baseline_sanity.py` and `uspto_tpl_readout.py` fail transitively
through them. `visualize_urf_embeddings_3d.py` needs `plotly`, which
`environment.yml` does not list. The other 79 modules import cleanly in the
paper environment.

None of these is invoked by `reproduce/run_audits.sh`, and no published table
depends on them. They are kept because they are part of the audit trail.

Deleting the orphan set is not a mechanical operation, because on-path steps
borrow helpers from it. `adaptive_residual_dosage.py` and
`decoder_gradient_residual_alignment.py` — both pipeline entry points — import
`mechanism_card_causal_audit` for one function,
`_decode_endpoint_state_with_scores`, even though that script's own experiment
never runs (the pipeline hands the failure taxonomy an empty
`empty_optional_mechanism` directory in its place).

### 5.11 Audit-time only

`Δz∥` / `Δz⊥` are defined using the ground-truth endpoint `z_target`. The
decomposition is a diagnostic, not an inference-time mechanism: nothing in the
decoding path has access to it. The dosage selector in Table 8 is the only
component that tries to act on it without the ground truth, and §5.4 applies.

### 5.12 What the original command log does not contain

`reproduce/run_audits.sh` was reconstructed from the archived `commands.tsv` of
the run the paper was written from. Several things that run did not have to do,
a fresh checkout does:

- **`build_labels_forward` / `build_labels_retro`.** `dump_hidden_states.py`
  writes only `hidden_dump.pt`; nine later steps read `<dump dir>/labels.csv`,
  which `build_labels.py` produces. The original run inherited those two
  `labels.csv` files from months-earlier work sitting in the shared
  `analysis/readout/outputs/` directory, so the step never appears in its log.
  Both steps are now the third and fourth in the script.
- **`UNIRXNAXIS_OUTPUT_ROOT` must be the run root.** A number of scripts, among
  them `eval_parallel_vs_residual.py` and
  `unified_vs_split_observation_window.py`, resolve those `labels.csv` files
  from `common.DEFAULT_OUTPUT_ROOT` with no command-line flag to override.
  `reproduce/env.sh` therefore exports `UNIRXNAXIS_OUTPUT_ROOT="$RUN_ROOT"`.
  If you call the scripts by hand instead, export it yourself: left at the
  default, those steps read whatever run happens to sit in `outputs/`, which is
  how the original run picked up its legacy labels in the first place.
- **`delta_z_aggregation_audit`.** Tables 3 and 14 read
  `delta_z_aggregation_audit.csv`, which the original run produced from an
  ad-hoc snippet that was not kept, so **no script in this release could
  produce it** — six published cells had an archived value and no producer.
  `analysis/readout/delta_z_aggregation_audit.py` is that step written as a
  released script; it recomputes every column of the archived file from the
  per-sample `delta_z_metrics.csv`, agreeing to ~1e-9 (the per-sample file is
  float32, which sets that floor).
- **`residual_dosage_rescue_retune` needs `--delta-metrics`.**
  `tune_residual_dosage_rescue.py` defaults it to a path containing the
  original run's tag, `20260506_062832_paper_rerun`, so the step cannot find
  its input in any other run. The script now receives the flag explicitly.
  `visualize_offdiag_failure_batch.py` hardcodes the same tag but is off the
  reproduction path (section 5.10).

All of these were found by running the released pipeline on a clean checkout,
which is also why `run_audits.sh` deliberately does not abort on a failing
step: read `commands.tsv`, not the absence of a traceback. The exit-code column
of that file is only trustworthy because `run_step` now folds newlines out of
the logged command — two steps pass a multi-line program to `python -c`, and
logged verbatim they split one row into dozens and pushed the exit code under a
fragment of Python source.

**A provenance limit worth stating.** `analysis/readout/` is not version
controlled in the upstream repository: `git ls-files` returns nothing for it,
and it is not gitignored either, merely never added. So the usual check that
the tree was clean at a given commit says nothing about these files. What can
be stated is narrower: the released copies are byte-identical to the upstream
working copies except for the path patches listed in section 2, those upstream
copies were last modified within minutes of the archived run's start, and
nothing has modified them since.

### 5.13 `UNIRXNAXIS_RAW_DIR` describes a different dataset, and nothing needs it

`common.DEFAULT_RAW_DATASET_DIR` (`data/raw_50k_2048`, overridable via
`UNIRXNAXIS_RAW_DIR`) has exactly one consumer in this release: the descriptive
field summary in `build_labels.py` that writes `summary.md` and
`dataset_summary.json`. **No published number depends on it**, and nothing
downstream reads either sidecar. This release does not ship it, which is why
§5.12's guard exists.

It is worth being explicit about what that directory is, because its name
invites the wrong conclusion. It is **not** the data this model was trained or
evaluated on. Its provenance, traced on the packaging machine:

```
data/dataSetB.csv                     Schneider et al. (2016) supporting
                                      information, 66 MB, third-party
  → sample_50k_2048.py                ≤2048 rows per rxn_Class, pandas
                                      .sample(random_state=42)
  → uspto_50k_{1..10}.csv             10 class buckets
  → header-once concat, class order   verified byte-identical
  → uspto_50k_all.csv                 14,715 rows, SHA-256 2d7caa11…4b69
```

That sampler lives in the upstream NERF repository
(`NERF_on_generalizability/NERF/data/50k_2048/sample_50k_2048.py`), not here.
Its columns are Schneider's raw mapping fields (`rxn_Class`, `patentID`,
`rxnSmiles_Mapping_NameRxn`, …) and it holds 14,715 reactions.

The audits use the standard USPTO-50K split instead — `data/uspto_50k/`,
40,008 / 5,001 / 5,007 train / val / test, header
`id,class,reactants>reagents>production`, hashed in `CHECKSUMS.txt`. The two
have no rows in common by construction. The raw-directory summary is a
vestigial diagnostic from the NERF-era code that preceded this work; reading it
as a description of the paper's dataset would be a mistake.

### 5.14 Table 27's three shuffle controls are not portable across machines

Of Table 27's eight mapped cells, five reproduce bit-exactly against the
archived run: `true parallel`, `residual only`, `anti-parallel`,
`random global-norm` and `random per-token`, all to within 1e-6. The three
**shuffle** controls do not:

| cell | paper | our run | delta |
|---|---|---|---|
| sample-shuffled | 0.6089 | 0.599760 | −0.00914 |
| same-class shuffled | 0.5990 | 0.599161 | +0.00016 |
| token-shuffled | 0.5690 | 0.558019 | −0.01098 |

What is established:

- The script is **deterministic on a given machine.** Two consecutive runs
  agree bit-exactly on all three rows and on the control metadata. This was
  then confirmed at pipeline scale: two independent full `run_audits.sh full`
  runs, from two separate `git archive` checkouts a day apart, produced
  byte-identical `parallel_control_summary.csv` *and* the 5007-row
  `parallel_control_sample_metrics.csv`
  (sha256 `c5b42b43f0095da8…` and `069e4921dade8027…`). The divergence is
  specific to the archived run, not run-to-run noise.
- The archived run drew **different permutations**: its metadata records
  `same_class_num_replaced` 4682 against our 4715 (singletons 39 in both, so
  the batching is identical).
- Seed (0), batch size (128), batch count (40), sample count (5007), device,
  GPU (one RTX 3090), torch (2.4.0+cu121), the resolved config and the input
  hashes are all identical, and the audit script differs from the upstream copy
  only by the documented `DEFAULT_CONFIG` path patch — no numerical change.

What is **not** established: why the RNG stream diverged. The two `randn`-based
controls draw from the same `torch.Generator` immediately before the shuffles
and agree bit-exactly, so the generator state is identical when the first
`torch.randperm` is reached. We could not reconcile that with the permutations
differing, and we are not going to assert a mechanism we have not shown. A
direct test confirmed `torch.randperm` on CUDA under an explicit generator is
stable across processes and unaffected by the global CPU RNG, so the simple
explanation is ruled out rather than confirmed.

**This does not affect any claim in the paper.** These are null controls, and
what the paper asserts about them is ordering, not value: every shuffle sits
well below `residual only` (0.6303) and `true parallel` (0.6441). In our run
the margin is slightly *larger* than published. `compare_to_paper.py` therefore
marks these three cells `stochastic` in `results/paper_tables.json`: their
deviation is always printed, and they are reported in their own section instead
of being counted as reproduction failures. They are **not** absorbed into a
wider tolerance, and the gate still fails on any other cell.

Table 5's shuffle controls, which come from
`reconstruction_parallel_residual_audit.py`, reproduce to 1e-6 and are not
flagged. That script derives a seed per sample (`seed + sample_id * 1009`)
rather than consuming one sequential generator, which is the pattern to prefer
if you add controls of your own.

### 5.15 `results/paper_reference/` contains the original machine's paths

20 of the 321 files under `results/paper_reference/` carry 133 absolute paths
from the machine the paper run was done on. There are exactly two forms:

- `/home/yshen7/dev/FlowNERF/...` (130 occurrences) — the original working
  directory, in `original_commands.tsv`, `original_run_manifest.md`, several
  input manifests, and the `source_file` / `location` columns of three files in
  `uspto50k_urf_k1_paper_results_polish_raw_anchor/`
  (`bootstrap_ci_summary_all.csv` and
  `architecture_ablation_inventory.{csv,md}`)
- `/home/yshen7/anaconda3/bin/python` (3 occurrences) — the interpreter, in
  `original_commands.tsv` and `original_run_manifest.md`

Nothing else leaks: the bundle contains no e-mail address, host name, IP
address, credential or token.

**These are kept deliberately.** This directory's only purpose is to be the
archived output of the run the paper was written from, and
`compare_to_paper.py`'s `d_ref` column compares against it byte-for-byte — in
the acceptance run all 34 deterministic cells read `+0.000000`. Rewriting the
paths would mean the bundle is no longer what that run produced, which costs
more than the directory names reveal. So the paths stay and are documented
here instead.

Note that many of them were *generated*, not typed: `paper_results_polish.py`
used to write `str(path)` into the `source_file` column of
`bootstrap_ci_summary_all.csv` and into the `location` column of
`architecture_ablation_inventory.{csv,md}`, so every run stamped in its own
absolute paths. That is fixed — those columns are now written relative to the
repository root — so **a fresh run does not reproduce these paths**, and its
copies of those three files differ from the archived ones in that column only.
The numbers are unaffected: `bootstrap_ci_summary_all.csv`'s 553 rows × 18
non-path columns and the inventory's 8 rows × 5 non-path columns were verified
identical to the acceptance run, as were the 16 `bootstrap_ci_tables/*.csv`
that a fresh run also writes and this bundle does not ship.

The one occurrence of this pattern outside this directory is in §2's deviation
table, which records the path fixes and has to name the pattern it removed.

### 5.16 Comments and generated prose are partly in Chinese

63 tracked text files contain about 9,000 CJK characters: 28 files under
`analysis/readout/`, 24 elsewhere in the code, and 11 **generated output files
under `results/paper_reference/`** — notably `unified_vs_split_summary.md` and
`prototype_replacement_summary.md`, whose prose sections are Chinese. Four
on-path step scripts are affected (`intermediate_state_decode.py`,
`prototype_shortcut.py`, `selective_ablation.py`,
`unified_vs_split_observation_window.py`), so a fresh run reproduces the
Chinese summaries too.

This is the authors' own analysis commentary. It is left as written rather than
machine-translated: none of it is load-bearing for a number, and rewriting
on-path scripts would put the shipped tree out of step with the validated one.

### 5.17 Non-path cleanups, and what is re-validated

Three changes in this release are not path fixes. None of them alters a
computation, but they are recorded here so the claim in §2 stays exact.

**Dead code removed.** 28 unused imports across 16 files, and two functions
that were defined and referenced nowhere: `_as_np` in
`decoder_gradient_residual_alignment.py` and `_selected_reaction_rows` in
`opposite_endpoint_probe_audit.py` (the latter is also internally redundant —
its four `or` branches select the same two endpoint roles). Each import was
either a narrowed `from`-import whose module is still imported, or a stdlib
module with no import side effects, so no module stopped being loaded. An AST
scan of the on-path set found **zero** unreachable statements and **zero**
constant-test `if` blocks, so no branch was removed; `common.py`'s
`compute_direction_target_similarity_batch` and `official_eval_single` look
unused from the pipeline but are called by `layerwise_signal_analysis.py` and
`audit_correctness.py`, and were kept.

**`run_audits.sh` now checks free space** before the first step: ~6 GB for
`core`, ~8 GB for `full`, bypassed with `UNIRXNAXIS_SKIP_DISK_CHECK=1`. This
pipeline does not stop when the disk fills — every later step fails on write
with exit 120 and `logs/commands.tsv` itself cannot be appended to, so the one
artifact that shows whether the run was clean is lost while the run appears to
continue. Measured run-root footprints: core 5.6 GB, full 7.7 GB, of which
`prototype_shortcut` is 2.6 GB, the two endpoint dumps 1.3 GB each and the
Table 2 cache 1.9 GB.

**`compare_to_paper.py`** accumulates its reference-missing list inside the
main loop instead of re-extracting every reference file a second time
afterwards. The printed verdicts and the exit code are unchanged.

**What was re-validated.** All 133 tracked `.py` files compile; all four shell
scripts pass `bash -n`; 79 of 86 modules import in the paper environment (the
7 failures are the pre-existing orphans of §5.10); the gate still reports
self-test 36/36 and, against the acceptance run, 34 within tolerance / 0 out of
tolerance / 0 not found / 2 stochastic, exit 0; and re-running three edited
steps (`paper_results_polish`, `tune_residual_dosage_rescue`,
`opposite_endpoint_probe_audit`) against the acceptance run's inputs reproduced
byte-identical outputs apart from the intended path column.

**The whole pipeline was then re-run on the cleaned tree.** `run_audits.sh
full` was executed once more, on a fresh `git archive` checkout of the commit
that carries all of the above, with the three checkpoints copied in as real
files (see below) -- so the shipped tree is the validated tree, not a tree whose
edits were only argued to be inert. Result: 33 steps, every one exit 0, 3.8 h
wall clock on the RTX 3090, and the gate output is byte-identical to the
previous acceptance run's except for the two lines that print the run root and
the reference root. The 33 deterministic cells all report `d_ref = +0.000000`
against the archived reference; the two `randperm` cells of §5.14 deviate as
documented.

**One limitation this re-run exposed.** The `source_file` / `location` fix above
covers the three `paper_results_polish` outputs, and those now contain zero
absolute paths. It does not cover the rest: 22 other files in a completed run
root -- the `*_manifest.csv` files and several `*_summary.md` files written by
other readout scripts -- still embed the absolute run root, because each of
those scripts formats its own provenance strings. This does not affect anything
tracked in this repository, but it does mean that **your** run will stamp
**your** home directory into those 22 files. They are run outputs, not inputs
to any number, and nothing in the gate reads them.

**What was not re-validated.** The three checkpoints are not re-derived here;
training is out of scope for this bundle (§4). The split-model and
alignment-sweep checkpoints referenced by §5.10's orphan scripts were never
part of the release, so those code paths remain unexecuted.

---

## 6. If your numbers differ

1. Check `$RUN_ROOT/logs/commands.tsv` for non-zero exit codes first.
2. Verify inputs with `sha256sum -c CHECKSUMS.txt`. A different `.h5` hash means
   a different RDKit, which changes the dataset, not just the arithmetic.
3. Compare your environment against §1. The audits run on newer torch, but we
   do not claim bit-identical results across torch/CUDA/RDKit versions.
4. Run `compare_to_paper.py --self-test`. If that fails, the repository is
   inconsistent — please open an issue. If it passes but your run does not, the
   difference is in your run, not in the mapping.
