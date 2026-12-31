#!/usr/bin/env bash
# Scores a LoRA-scale sweep as its generations land:
#   per finished scale (DONE_scale_X): asr, timing, features
#   after the generator exits:         local judge up -> behavior -> stats -> judge down
# Usage: orchestrate_scoring.sh <sweep_dir> <generator_pid> <scale>...
set -uo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
SWEEP="$1"; GEN_PID="$2"; shift 2; SCALES=("$@")
FDB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$FDB/activate_fdb.sh"
LOG="$SWEEP/scoring.log"
say() { echo "[orch $(date '+%F %T')] $*" | tee -a "$LOG"; }

# Scoring shares the GPU with generation and caused OOMs, so it starts only after the generator exits.
while kill -0 "$GEN_PID" 2>/dev/null; do sleep 60; done
for s in "${SCALES[@]}"; do
  tag=$(printf "scale_%.2f" "$s")
  [ -f "$SWEEP/DONE_$tag" ] || { say "$tag not generated (generator exited early) - stopping"; exit 1; }
done
say "all scales generated -> asr timing features"
python "$FDB/sweep_tools/score_sweep.py" --sweep "$SWEEP" --stages asr timing features >> "$LOG" 2>&1
say "light stages done"

say "starting judge"

PORT=8100
VLLM_ENV=$PROJECT_ROOT/.venv-vllmserve
HF_HOME=$PROJECT_ROOT/hf_cache setsid nohup "$VLLM_ENV/bin/vllm" serve Qwen/Qwen3.5-27B-FP8 \
    --served-model-name gpt-4o-2024-08-06 --port $PORT --tensor-parallel-size 1 \
    --max-model-len 16384 --gpu-memory-utilization "${JUDGE_GPU_UTIL:-0.55}" \
    --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 32 \
    --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
    > "$SWEEP/judge_vllm.log" 2>&1 < /dev/null &
JPID=$!
for i in $(seq 1 120); do
  curl -sf --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
  kill -0 $JPID 2>/dev/null || { say "judge died at startup, see judge_vllm.log"; exit 1; }
  sleep 15
done
say "judge ready (pid $JPID)"

export OPENAI_BASE_URL="http://localhost:$PORT/v1" OPENAI_API_KEY=local-judge
python "$FDB/sweep_tools/score_sweep.py" --sweep "$SWEEP" --stages behavior --workers 16 >> "$LOG" 2>&1
say "behavior done"
kill $JPID; sleep 20; kill -9 $JPID 2>/dev/null
python "$FDB/sweep_tools/score_sweep.py" --sweep "$SWEEP" --stages stats >> "$LOG" 2>&1
say "ALL SCORING DONE"
touch "$SWEEP/SCORING_DONE"
