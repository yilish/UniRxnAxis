#!/usr/bin/env bash
# Shared settings for the reproduce/ scripts. Source this, do not execute it.
#
# Override any of these before sourcing, e.g.
#   UNIRXNAXIS_PYTHON=/path/to/python source reproduce/env.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

# Interpreter. Default to whatever `python` resolves to in the active env.
export UNIRXNAXIS_PYTHON="${UNIRXNAXIS_PYTHON:-python}"

# Inputs. Point these at copies outside the repo if you keep large files elsewhere.
export UNIRXNAXIS_H5_ROOT="${UNIRXNAXIS_H5_ROOT:-$REPO_ROOT/data/uspto_50k}"
export UNIRXNAXIS_CHECKPOINT="${UNIRXNAXIS_CHECKPOINT:-$REPO_ROOT/checkpoints/flow_nerf_baseline_epoch_1809.pt}"
export UNIRXNAXIS_FORWARD_ONLY_CHECKPOINT="${UNIRXNAXIS_FORWARD_ONLY_CHECKPOINT:-$REPO_ROOT/checkpoints/flow_nerf_baseline_epoch_179.pt}"
export UNIRXNAXIS_RETRO_ONLY_CHECKPOINT="${UNIRXNAXIS_RETRO_ONLY_CHECKPOINT:-$REPO_ROOT/checkpoints/flow_nerf_baseline_epoch_1539.pt}"

# Output root for this reproduction attempt.
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)_repro}"
export RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/analysis/readout/outputs/$RUN_TAG}"
mkdir -p "$RUN_ROOT/logs"

# Several audit scripts resolve sibling inputs (notably the endpoint dumps'
# labels.csv) from common.DEFAULT_OUTPUT_ROOT rather than from a CLI flag, so
# that root must be this run's root and not the shared outputs/ directory.
# Without this, those scripts read another run's labels or fail outright.
export UNIRXNAXIS_OUTPUT_ROOT="${UNIRXNAXIS_OUTPUT_ROOT:-$RUN_ROOT}"

# tune_residual_dosage_rescue.py derives its default input/output directories
# from this tag. run_audits.sh passes those three paths explicitly anyway; the
# tag is what makes a hand invocation land in this run instead of nowhere.
export UNIRXNAXIS_RUN_TAG="$RUN_TAG"

# Device for the audits. The scripts take --device; CPU works but is very slow.
export UNIRXNAXIS_DEVICE="${UNIRXNAXIS_DEVICE:-cuda}"

# Record one command's identity, exit code and duration, mirroring the
# commands.tsv log of the original paper rerun.
run_step() {
  local id="$1"; shift
  local log="$RUN_ROOT/logs/$id.log"
  local tsv="$RUN_ROOT/logs/commands.tsv"
  [ -f "$tsv" ] || printf 'id\tcommand\texit_code\tduration_sec\n' > "$tsv"
  echo "[$(date +%H:%M:%S)] >>> $id"
  local start; start=$(date +%s)
  ( cd "$REPO_ROOT" && "$@" ) > "$log" 2>&1
  local rc=$?
  local dur=$(( $(date +%s) - start ))
  # Two steps pass a multi-line program to `python -c`. Logged verbatim, its
  # newlines split one TSV row into dozens and the exit-code column lands under
  # a fragment of Python source, so the one artifact that is supposed to prove
  # the run was clean cannot be parsed. Fold whitespace to single spaces.
  local cmd; cmd=$(printf '%s' "$*" | tr '\n\t' '  ' | tr -s ' ')
  printf '%s\t%s\t%s\t%s\n' "$id" "$cmd" "$rc" "$dur" >> "$tsv"
  if [ $rc -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] !!! $id FAILED (exit $rc, ${dur}s) -- see $log"
  else
    echo "[$(date +%H:%M:%S)] <<< $id ok (${dur}s)"
  fi
  return $rc
}
