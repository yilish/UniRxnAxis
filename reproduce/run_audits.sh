#!/usr/bin/env bash
# Reproduce the UniRxnAxis audits from a released checkpoint.
#
# Usage:
#   bash reproduce/run_audits.sh [core|full]
#
#   core  Tables 3, 4, 5, 7, 10, 14, 15, 16, 23, 26, 27 and the bootstrap CIs
#         (Tables 20-22). Everything that only needs the joint checkpoint.
#   full  Adds the split-model comparison (Table 2), program atypicality
#         (Table 24), the failure taxonomy (Tables 28-31), the dosage selector
#         (Table 8) and the figure data. Needs all three checkpoints.
#
# Measured on one RTX 3090 (24 GB), torch 2.4.0+cu121: core 1.6 h (20 steps),
# full 2.8 h (33 steps). Budget ~8 GB of disk for the run root; the endpoint
# dumps and the Table 2 caches are the bulk of it.
#
# Every step is logged to $RUN_ROOT/logs/<id>.log and recorded with its exit code
# in $RUN_ROOT/logs/commands.tsv. A failing step does not abort the run, so that
# one broken step cannot be mistaken for a clean reproduction: check commands.tsv.
set -uo pipefail

STAGE="${1:-core}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PY="$UNIRXNAXIS_PYTHON"
DEV="$UNIRXNAXIS_DEVICE"
A=analysis/readout
R="$RUN_ROOT"

for f in "$UNIRXNAXIS_CHECKPOINT" "$UNIRXNAXIS_H5_ROOT/unirxnflow_50k_test.h5"; do
  [ -e "$f" ] || { echo "missing required input: $f"; exit 2; }
done

# Free-space gate. A run that fills the disk does not stop: every later step
# fails on write, the exit codes read 120, and even commands.tsv cannot be
# appended to, so the one artifact that proves the run was clean is lost.
# Measured footprints of a completed run root: core 5.6 GB, full 7.7 GB
# (prototype_shortcut 2.6 GB, the two endpoint dumps 1.3 GB each, the Table 2
# cache 1.9 GB). Set UNIRXNAXIS_SKIP_DISK_CHECK=1 to proceed anyway.
if [ "${UNIRXNAXIS_SKIP_DISK_CHECK:-0}" != "1" ]; then
  case "$STAGE" in full) need_gb=8 ;; *) need_gb=6 ;; esac
  avail_kb=$(df -Pk "$R" | awk 'NR==2 {print $4}')
  avail_gb=$(( avail_kb / 1024 / 1024 ))
  if [ "$avail_gb" -lt "$need_gb" ]; then
    echo "not enough free disk for stage '$STAGE': ${avail_gb} GB available at $R, ${need_gb} GB needed"
    echo "free some space, point RUN_ROOT at a larger filesystem, or set UNIRXNAXIS_SKIP_DISK_CHECK=1"
    exit 2
  fi
  echo "disk       : ${avail_gb} GB free at the run root (stage '$STAGE' needs ~${need_gb} GB)"
fi

echo "repo       : $REPO_ROOT"
echo "stage      : $STAGE"
echo "run root   : $R"
echo "checkpoint : $UNIRXNAXIS_CHECKPOINT"
echo "python     : $($PY -c 'import sys,torch;print(sys.version.split()[0], "torch", torch.__version__)')"
echo

# Optional-input directories the failure taxonomy expects to exist but may be empty,
# exactly as in the paper rerun.
mkdir -p "$R"/empty_optional_{mechanism,causal,transformation,cycle}

FWD="$R/uspto50k_urf_forward_test_0samples"
RET="$R/uspto50k_urf_retro_test_0samples"
FULLTEST="$R/uspto50k_urf_k1_fulltest_raw_anchor"
INTER="$R/uspto50k_urf_k1_intermediate_state_decode_raw_anchor"
NODE="$R/uspto50k_urf_k1_node_residual_audit_raw_anchor"
RECON="$R/uspto50k_urf_k1_reconstruction_parallel_residual_audit_raw_anchor"
DOSAGE="$R/uspto50k_urf_k1_residual_dosage_response_raw_anchor"
GRAD="$R/uspto50k_urf_k1_decoder_gradient_residual_alignment_raw_anchor"
PROGRAM="$R/uspto50k_urf_k1_family_program_centroid_audit_raw_anchor"
FAILURE="$R/uspto50k_urf_k1_failure_mode_taxonomy_raw_anchor"
TWOLAYER="$R/uspto50k_urf_k1_two_layer_failure_mode_taxonomy_raw_anchor"
ADAPT1="$R/uspto50k_urf_k1_adaptive_residual_dosage_raw_anchor"
ADAPT2="$R/uspto50k_urf_k1_adaptive_residual_dosage_v2_raw_anchor"
SPLIT="$R/uspto50k_unified_vs_split_observation_window_raw_anchor"

# ---------------------------------------------------------------- endpoint dumps
run_step dump_forward $PY $A/dump_hidden_states.py \
  --output-root "$R" --direction forward --split test --max-samples 0 --device "$DEV"
run_step dump_retro $PY $A/dump_hidden_states.py \
  --output-root "$R" --direction retro --split test --max-samples 0 --device "$DEV"

# Label tables for the two dumps. Not in the original commands.tsv: that run
# reused labels.csv files already sitting in the shared outputs/ directory from
# earlier work, so a fresh checkout has to build them. dump_hidden_states.py
# writes only hidden_dump.pt, and nine later steps read <dump dir>/labels.csv.
run_step build_labels_forward $PY $A/build_labels.py --run-dir "$FWD"
run_step build_labels_retro $PY $A/build_labels.py --run-dir "$RET"

# ------------------------------------------------- single-checkpoint core audits
# Table 4 (state decoding) and Table 27 (parallel controls).
run_step intermediate_state_decode $PY $A/intermediate_state_decode.py \
  --output-dir "$INTER" --s0-source raw_anchor --device "$DEV"
run_step parallel_vs_residual $PY $A/eval_parallel_vs_residual.py \
  --output-dir "$R/uspto50k_urf_k1_parallel_vs_residual_raw_anchor" \
  --s0-source raw_anchor --device "$DEV"
# Table 4 z_target row.
run_step target_encoder_oracle $PY $A/target_encoder_oracle_audit.py \
  --output-dir "$R/uspto50k_urf_k1_target_encoder_oracle_raw_anchor" \
  --s0-source raw_anchor --device "$DEV" --eval-batch-size 128
# Table 7B/23 (decoder derivative, gradient localisation).
run_step gradient $PY $A/decoder_gradient_residual_alignment.py \
  --output-dir "$GRAD" --s0-source raw_anchor --device "$DEV"
# Tables 26/27 and the shift/TER columns of Table 7C.
run_step parallel_preconditioner $PY $A/parallel_preconditioner_audit.py \
  --output-dir "$R/uspto50k_urf_k1_parallel_preconditioner_raw_anchor" \
  --s0-source raw_anchor --device "$DEV"
# Table 10 (dosage sweep).
run_step dosage $PY $A/residual_dosage_response.py \
  --output-dir "$DOSAGE" --s0-source raw_anchor --device "$DEV"
# Tables 5/7A/16 (residual controls, boundary crossing, proxies).
run_step reconstruction $PY $A/reconstruction_parallel_residual_audit.py \
  --output-dir "$RECON" --s0-source raw_anchor --run-residual-controls --device "$DEV"
# Table 5 prototype rows.
run_step prototype_shortcut $PY $A/prototype_shortcut.py \
  --output-dir "$R/uspto50k_urf_k1_prototype_shortcut_raw_anchor" \
  --s0-source raw_anchor --device "$DEV"
run_step layerwise_class_readout $PY $A/layerwise_class_readout.py \
  --output-dir "$R/uspto50k_urf_k1_layerwise_class_readout_raw_anchor" --device "$DEV"
run_step selective_ablation $PY $A/selective_ablation.py \
  --output-dir "$R/uspto50k_urf_k1_selective_ablation_raw_anchor" \
  --s0-source raw_anchor --device "$DEV"

# ------------------------------------------------------------- dump-derived work
run_step analyze_k1_fulltest $PY $A/analyze_k1_fulltest.py \
  --forward-run-dir "$FWD" --retro-run-dir "$RET" --output-dir "$FULLTEST"
# Table 3 (geometry) and Table 14 (norm ratio).
run_step analyze_delta_z $PY $A/analyze_delta_z.py \
  --output-dir "$R/uspto50k_urf_k1_delta_z_analysis_raw_anchor" \
  --fulltest-dir "$FULLTEST" --forward-run-dir "$FWD" --retro-run-dir "$RET" \
  --s0-source raw_anchor --device "$DEV"
# The two aggregations of that geometry: Table 3's per-sample mean r_perp_i and
# Table 14's norm-budget ratio. The original run produced this from an ad-hoc
# snippet that was not kept, so without this step Tables 3 and 14 have no
# producer in the release at all. See REPRODUCIBILITY.md section 5.5.
run_step delta_z_aggregation_audit $PY $A/delta_z_aggregation_audit.py \
  --delta-dir "$R/uspto50k_urf_k1_delta_z_analysis_raw_anchor"
# Table 23 (atom-level localisation).
run_step node_residual_audit $PY $A/node_residual_audit.py \
  --output-dir "$NODE" --fulltest-dir "$FULLTEST" --intermediate-dir "$INTER" \
  --s0-source raw_anchor --device "$DEV"
# Table 15 (effective dimension). Not in the original commands.tsv: it was run
# separately, but its raw-anchor outputs are in results/paper_reference/.
run_step effective_dimension $PY $A/analyze_effective_dimension.py \
  --output-dir "$R/uspto50k_urf_k1_effective_dimension_raw_anchor" \
  --delta-dir "$R/uspto50k_urf_k1_delta_z_analysis_raw_anchor" \
  --fulltest-dir "$FULLTEST" \
  --forward-label-dir "$FWD" --retro-label-dir "$RET"

# Tables 20-22 (bootstrap CIs) read everything produced above.
run_step paper_results_polish $PY $A/paper_results_polish.py \
  --output-dir "$R/uspto50k_urf_k1_paper_results_polish_raw_anchor" --run-root "$R"

if [ "$STAGE" = "core" ]; then
  echo
  echo "core stage done. Compare against the reference numbers with:"
  echo "  $PY reproduce/compare_to_paper.py --run-root $R"
  exit 0
fi

# ------------------------------------------------------------------ full stage
# Table 24 (program atypicality).
run_step family_program_centroid $PY $A/family_program_centroid_audit.py \
  --output-dir "$PROGRAM" --intermediate-dir "$INTER" --node-dir "$NODE" \
  --s0-source raw_anchor --device "$DEV"

# Tables 28-31 (failure taxonomy).
run_step failure_mode_taxonomy $PY $A/failure_mode_taxonomy.py \
  --intermediate-dir "$INTER" --node-dir "$NODE" \
  --faithfulness-dir "$R/empty_optional_mechanism" \
  --causal-dir "$R/empty_optional_causal" \
  --reconstruction-dir "$RECON" --dosage-dir "$DOSAGE" --program-dir "$PROGRAM" \
  --transformation-dir "$R/empty_optional_transformation" \
  --fulltest-dir "$FULLTEST" --retro-label-dir "$RET" --output-dir "$FAILURE"
run_step two_layer_failure_mode_taxonomy $PY $A/two_layer_failure_mode_taxonomy.py \
  --failure-dir "$FAILURE" --gradient-dir "$GRAD" \
  --cycle-dir "$R/empty_optional_cycle" --mechanism-dir "$R/empty_optional_mechanism" \
  --node-dir "$NODE" --reconstruction-dir "$RECON" --dosage-dir "$DOSAGE" \
  --output-dir "$TWOLAYER"
run_step merged_failure_mode_taxonomy $PY $A/merged_failure_mode_taxonomy.py \
  --endpoint-dir "$FAILURE" --two-layer-dir "$TWOLAYER" \
  --output-dir "$R/uspto50k_urf_k1_merged_failure_mode_taxonomy_raw_anchor"

# Table 8 (dosage rescue selector).
run_step adaptive_residual_dosage $PY $A/adaptive_residual_dosage.py \
  --output-dir "$ADAPT1" --s0-source raw_anchor --device "$DEV"
run_step adaptive_residual_dosage_v2 $PY $A/adaptive_residual_dosage_v2.py \
  --v1-dir "$ADAPT1" --output-dir "$ADAPT2" \
  --failure-sample-features "$FAILURE/failure_mode_sample_features.csv" \
  --failure-assignments "$FAILURE/failure_mode_assignments.csv" \
  --two-layer-assignments "$TWOLAYER/two_layer_failure_assignments.csv"
run_step residual_dosage_rescue_retune $PY $A/tune_residual_dosage_rescue.py \
  --v2-dir "$ADAPT2" \
  --delta-metrics "$R/uspto50k_urf_k1_delta_z_analysis_raw_anchor/delta_z_metrics.csv" \
  --output-dir "$R/uspto50k_urf_k1_residual_dosage_rescue_retune_raw_anchor" \
  --num-random 3000 --top-for-cv 200 --seed 31

# Table 2 (joint vs forward-only vs retro-only). Needs all three checkpoints.
for f in "$UNIRXNAXIS_FORWARD_ONLY_CHECKPOINT" "$UNIRXNAXIS_RETRO_ONLY_CHECKPOINT"; do
  [ -e "$f" ] || echo "WARNING: $f missing; Table 2 steps will fail"
done
run_step unified_vs_split $PY $A/unified_vs_split_observation_window.py \
  --output-dir "$SPLIT" --s0-source raw_anchor --device "$DEV"
run_step unified_retro_train_cache $PY -c "
from pathlib import Path
import torch
from analysis.readout.unified_vs_split_observation_window import _extract_payload, UNIFIED_CHECKPOINT
_extract_payload(UNIFIED_CHECKPOINT, direction='retro', split='train',
                 h5_root=Path('${UNIRXNAXIS_H5_ROOT}'), device=torch.device('${DEV}'),
                 batch_size=128, num_workers=0,
                 cache_dir=Path('${SPLIT}/cache'), s0_source='raw_anchor')
"
run_step opposite_missing_object_caches $PY -c "
from pathlib import Path
import torch
from analysis.readout.unified_vs_split_observation_window import (
    _extract_payload, FORWARD_ONLY_CHECKPOINT, RETRO_ONLY_CHECKPOINT)
cache = Path('${SPLIT}/cache')
h5 = Path('${UNIRXNAXIS_H5_ROOT}')
dev = torch.device('${DEV}')
for ckpt, direction in [(FORWARD_ONLY_CHECKPOINT, 'retro'), (RETRO_ONLY_CHECKPOINT, 'forward')]:
    for split in ['train', 'test']:
        _extract_payload(ckpt, direction=direction, split=split, h5_root=h5, device=dev,
                         batch_size=128, num_workers=0, cache_dir=cache, s0_source='raw_anchor')
"
run_step opposite_endpoint_probe_audit $PY $A/opposite_endpoint_probe_audit.py \
  --cache-dir "$SPLIT/cache" --output-dir "$R/opposite_endpoint_probe_audit_raw_anchor" \
  --s0-source raw_anchor

# Figure 5 data.
CKPT_STEM="$(basename "$UNIRXNAXIS_CHECKPOINT" .pt)"
run_step visualize_delta_decomposition_space $PY $A/visualize_delta_decomposition_space.py \
  --cache-path "$SPLIT/cache/${CKPT_STEM}_retro_test_raw_anchor_objects.pt" \
  --dump-path "$RET/hidden_dump.pt" \
  --output-dir "$R/uspto50k_urf_k1_delta_decomposition_space_viz_raw_anchor"

# Re-run the CI aggregation now that the full set exists.
run_step paper_results_polish_full $PY $A/paper_results_polish.py \
  --output-dir "$R/uspto50k_urf_k1_paper_results_polish_raw_anchor" --run-root "$R"

echo
echo "full stage done. Step outcomes:"
column -t -s$'\t' "$R/logs/commands.tsv" 2>/dev/null || cat "$R/logs/commands.tsv"
echo
echo "Compare against the reference numbers with:"
echo "  $PY reproduce/compare_to_paper.py --run-root $R"
