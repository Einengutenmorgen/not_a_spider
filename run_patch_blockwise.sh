#!/usr/bin/env bash
# Blockwise patching (patch_cells_blockwise.py) for all four models. From ~/not_a_spider, venv active:
#   nohup bash run_patch_blockwise.sh > /tmp/hau/patch_blockwise.log 2>&1 &
#   nohup bash run_patch_blockwise.sh --grid > /tmp/hau/patch_grid.log 2>&1 &     # full grid, same pairs
#   SCRIPT=patch_cross_attribute.py nohup bash run_patch_blockwise.sh > /tmp/hau/patch_cross.log 2>&1 &
#   SCRIPT=patch_cross_attribute.py nohup bash run_patch_blockwise.sh --cells > /tmp/hau/patch_cross_cells.log 2>&1 &
# Small models on the small GPUs (in parallel), large models one after the other on the A100; Qwen first.
# Every run is resumable: after an error, start the script again.
set -u
cd "$(dirname "$0")"
H=/tmp/hau
export HF_HOME=${HF_HOME:-/GPUdata/hau/hf}

BIG=1                                   # A100: qwen27, then olmo32
SMALL_QWEN=2; QWEN4_DTYPE=float32       # no bf16 on this GPU (as in the patch_cells run)
SMALL_OLMO=0
ARGS=("$@")                             # passed to every run, e.g. --grid
SCRIPT=${SCRIPT:-patch_cells_blockwise.py}
LOG=patch_blockwise.log; [[ " $* " == *" --grid "* ]] && LOG=patch_grid.log
[[ $SCRIPT != patch_cells_blockwise.py ]] && LOG=${SCRIPT%.py}.log
[[ " $* " == *" --cells "* ]] && LOG=${LOG%.log}_cells.log

run() {  # key gpu [extra args]
  local key=$1 gpu=$2; shift 2
  echo "$(date +%T) start $key on GPU $gpu $*"
  if MODEL_KEY=$key RUN_DIR=$H/$key CUDA_VISIBLE_DEVICES=$gpu \
       python3 -u "$SCRIPT" "$@" "${ARGS[@]}" > "$H/$key/$LOG" 2>&1; then
    echo "$(date +%T) done   $key"
  else
    echo "$(date +%T) FAILED $key -> $H/$key/$LOG"
  fi
}

run qwen4 "$SMALL_QWEN" --dtype "$QWEN4_DTYPE" &
run olmo7 "$SMALL_OLMO" &
( run qwen27 "$BIG"; run olmo32 "$BIG" ) &
wait
echo "$(date +%T) all finished"
