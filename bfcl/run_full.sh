#!/usr/bin/env bash
# Full spoken-BFCL v3 eval of the v6 adapter: 2 settings x 2 seeds, 1,240 clips each, run one after
# another on one GPU. Order alternates settings, so both have one seed done after the first half.
# Resumable: rerun the script and each runner skips clips already in its results.jsonl.
#   tmux new -s bfcl 'bash run_full.sh'
set -u
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
cd "$(dirname "$0")"
PY=/home/ubuntu/miniconda3/envs/personaplex/bin/python
AD=$PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt
LOG=runs/full.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

run() {   # name, extra args...
  local name=$1; shift
  say "START $name"
  $PY run_bfcl.py --adapter "$AD" --out "runs/$name" "$@" 2>&1 | tee -a "runs/$name.stdout"
  say "END $name rc=${PIPESTATUS[0]} ($(wc -l < runs/$name/results.jsonl 2>/dev/null || echo 0)/1240 clips)"
}

run v6_bf16_seed42424242     --seed 42424242
run v6_int8_opt_seed42424242 --seed 42424242 --quant int8 --optimized
run v6_bf16_seed2            --seed 2
run v6_int8_opt_seed2        --seed 2        --quant int8 --optimized

say "scoring"
.venv-score/bin/python score_bfcl.py runs/v6_bf16_seed42424242 runs/v6_bf16_seed2 \
  runs/v6_int8_opt_seed42424242 runs/v6_int8_opt_seed2 2>&1 | tee -a "$LOG"
say "ALL DONE"
