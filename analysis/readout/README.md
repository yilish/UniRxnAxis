# USPTO-50K URF Readout Dry Run

This directory contains a minimal frozen-URF readout pipeline for USPTO-50K.

The current dry run reuses:

- `data/dataset_h5.py::UniRxnFlowH5Dataset`
- `train_urf.py::build_urf_model`
- the existing URF checkpoint loader helpers
- `utils.data_utils.result2mol` for final structure reconstruction

The hidden states are taken from `URFModel._run_urf(...)`, which returns a trajectory with shape:

- `[(K + 1), B, L, D]`

That means:

- current checkpoint (`K=1`) exposes `2` rollout states
- future `K>1` checkpoints can be swapped in without changing script structure

## Dry Run

```bash
python analysis/readout/dump_hidden_states.py \
  --split test \
  --direction forward \
  --max-samples 50

python analysis/readout/build_labels.py \
  --run-dir analysis/readout/outputs/uspto50k_urf_forward_test_50samples

python analysis/readout/train_linear_probes.py \
  --run-dir analysis/readout/outputs/uspto50k_urf_forward_test_50samples

python analysis/readout/plot_readability.py \
  --run-dir analysis/readout/outputs/uspto50k_urf_forward_test_50samples
```

## Full Split

Set `--max-samples 0` to process the full chosen split.

Example:

```bash
python analysis/readout/dump_hidden_states.py \
  --split test \
  --direction forward \
  --max-samples 0
```

## Notes

- The raw class-bucket directory (`UNIRXNAXIS_RAW_DIR`, `raw_50k_2048/` upstream) is class-bucketed, not train/val/test split. The release does not ship it and nothing on the reproduction path needs it; see REPRODUCIBILITY.md section 5.13.
- The actual dry run uses the existing H5 split views under `data/uspto_50k/` so the pipeline stays aligned with current FlowNERF evaluation code.
- Forward `final_correctness` in the readout dump uses `oracle-src-support` reconstruction: decode on `src_mask` only and score with the official forward subset policy. This matches the current training setup where forward does not receive element-support supervision for target-only slots.
- The saved confidence proxy is a simple mean decoder margin over element/charge/aroma heads. A calibrated structured confidence score is not currently implemented.
