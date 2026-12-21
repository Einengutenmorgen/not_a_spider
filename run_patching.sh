#!/usr/bin/env bash
# Start all patch_cells.py runs on idle GPUs, one run per GPU; skip finished runs, resume interrupted ones.
#
#   cd <repo with patch_cells.py> && nohup ./run_patching.sh > run_patching.log 2>&1 &
#
# A run is finished when RUN_DIR/patching_cells/DONE exists (written only if patch_cells.py exits with 0).
# A GPU counts as idle if < 500 MiB are used and utilization is < 10 % (other users' jobs are left alone).
# Quadro/RTX cards get --dtype float32 (no native bf16). The dtype of a run's first start is stored in
# RUN_DIR/patching_cells/DTYPE, and a resumed run only goes to the same kind of GPU, so one CSV never mixes dtypes.
set -u
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # CUDA numbers GPUs like nvidia-smi (default order is fastest first)

BASE=${BASE:-/tmp/hau}        # run dirs: $BASE/<model key>
PY=${PY:-python3}
POLL=${POLL:-60}              # seconds between checks
MAX_TRIES=${MAX_TRIES:-2}     # starts per run before giving up
EXCLUDE=${EXCLUDE:-}          # GPU indices never to use, e.g. "4 5"

# model key | minimum GPU memory (GB) | extra arguments
JOBS=(
  "olmo7|40|"
  "qwen4|40|"
  "qwen27|80|"
  "olmo32|80|--layer-step 4"
)

declare -A PID GPU TRIES

idle_gpus() {   # "index total_mib name", smallest card first, without GPUs our runs use
  nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu,name --format=csv,noheader,nounits |
  while IFS=, read -r i tot used util name; do
    i=${i// /}; tot=${tot// /}; used=${used// /}; util=${util// /}
    [[ " $EXCLUDE " == *" $i "* ]] && continue
    (( used < 500 && util < 10 )) || continue
    for g in ${GPU[@]+"${GPU[@]}"}; do [[ $g == "$i" ]] && continue 2; done
    echo "$i $tot $name"
  done | sort -k2 -n
}

launch() {      # key gpu dtype extra
  local key=$1 gpu=$2 dtype=$3 extra=$4 dir=$BASE/$1
  mkdir -p "$dir/patching_cells"
  [[ -f $dir/patching_cells/DTYPE ]] || echo "$dtype" > "$dir/patching_cells/DTYPE"
  local dt=""; [[ $dtype == float32 ]] && dt="--dtype float32"
  (
    MODEL_KEY=$key RUN_DIR=$dir CUDA_VISIBLE_DEVICES=$gpu $PY -u patch_cells.py $extra $dt \
      && touch "$dir/patching_cells/DONE"
  ) >> "$dir/patch_cells.log" 2>&1 &
  PID[$key]=$!; GPU[$key]=$gpu; TRIES[$key]=$(( ${TRIES[$key]:-0} + 1 ))
  echo "$(date +%T) start $key on GPU $gpu ($dtype, try ${TRIES[$key]}) -> $dir/patch_cells.log"
}

while true; do
  pending=0
  for job in "${JOBS[@]}"; do
    IFS='|' read -r key mem extra <<< "$job"
    dir=$BASE/$key
    if [[ -n ${PID[$key]:-} ]]; then                       # started by us: still running, or reap and free its GPU
      if kill -0 "${PID[$key]}" 2>/dev/null; then pending=1; continue; fi
      wait "${PID[$key]}"; unset "PID[$key]" "GPU[$key]"
      if [[ -f $dir/patching_cells/DONE ]]; then echo "$(date +%T) done  $key"; continue; fi
      echo "$(date +%T) FAIL  $key (try ${TRIES[$key]}), see $dir/patch_cells.log"
    fi
    [[ -f $dir/patching_cells/DONE ]] && continue
    (( ${TRIES[$key]:-0} >= MAX_TRIES )) && continue
    pending=1
    want=$(cat "$dir/patching_cells/DTYPE" 2>/dev/null || true)
    while read -r i tot name; do
      [[ -z ${i:-} ]] && continue
      (( tot >= mem * 1000 )) || continue
      dtype=bfloat16; [[ $name == *RTX* || $name == *Quadro* ]] && dtype=float32
      [[ -n $want && $want != "$dtype" ]] && continue
      launch "$key" "$i" "$dtype" "$extra"
      break
    done < <(idle_gpus)
  done
  (( pending )) || break
  sleep "$POLL"
done
echo "$(date +%T) nothing left to run"
for job in "${JOBS[@]}"; do
  key=${job%%|*}
  [[ -f $BASE/$key/patching_cells/DONE ]] && echo "  $key: done" || echo "  $key: NOT done (see $BASE/$key/patch_cells.log)"
done
