#!/usr/bin/env bash
# Base PersonaPlex + the two toolcalling_v4 adapters on one GPU:
#   1. the three generations (~19 GB weights each, but batch-16 FDB generation peaks ~40 GB,
#      so by default they run one after another; GEN_PARALLEL=1 runs them concurrently)
#   2. asr / timing / features per model (sequential: parakeet + UTMOSv2 share the GPU)
#   3. one shared local vLLM judge -> behavior + stats for all three, then reports
#   4. compare table -> $OUT_ROOT/compare.md
# Usage: bash run_three_benchmarks.sh [GPU]   (default 0)
set -o pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
FDB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${1:-0}"
OUT_ROOT="$FDB/bench_runs/personaplex"
RUN="$FDB/../personaplex-finetuning/runs/toolcalling_v4"
PORT="${JUDGE_PORT:-8100}"
mkdir -p "$OUT_ROOT"
LOG="$OUT_ROOT/run_three.log"
say() { echo "[three $(date '+%F %T')] $*" | tee -a "$LOG"; }

declare -A ARGS=(
  [base]="--base"
  [v4_step4895]="--adapter $RUN/adapter_epoch02_step4895.pt"
  [v4_step7832]="--adapter $RUN/adapter_epoch02_step7832.pt"
)
NAMES=(base v4_step4895 v4_step7832)

say "gen x3 on GPU $GPU (parallel=${GEN_PARALLEL:-0})"
declare -A PIDS
for n in "${NAMES[@]}"; do
  bash "$FDB/bench_personaplex.sh" --name "$n" ${ARGS[$n]} --gpu "$GPU" --stages gen \
    > "$OUT_ROOT/gen_$n.out" 2>&1 &
  PIDS[$n]=$!
  if [ "${GEN_PARALLEL:-0}" = 1 ]; then sleep 60; else wait "${PIDS[$n]}"; echo $? > "$OUT_ROOT/.rc_$n"; fi
done
fail=0
for n in "${NAMES[@]}"; do
  if [ -f "$OUT_ROOT/.rc_$n" ]; then rc=$(cat "$OUT_ROOT/.rc_$n"); rm -f "$OUT_ROOT/.rc_$n"
  else wait "${PIDS[$n]}"; rc=$?; fi
  say "gen $n exit $rc"
  [ $rc = 0 ] || fail=1
done
[ $fail = 0 ] || { say "a generation failed; re-run this script to resume"; exit 1; }

for n in "${NAMES[@]}"; do
  say "score (no judge) $n"
  bash "$FDB/bench_personaplex.sh" --name "$n" ${ARGS[$n]} --gpu "$GPU" --stages score --no-judge \
    > "$OUT_ROOT/score_$n.out" 2>&1 || { say "score $n failed"; exit 1; }
done

say "starting shared judge on GPU $GPU port $PORT"
# vLLM JIT-builds its sampler with ninja, which lives only in the venv bin
PATH=$PROJECT_ROOT/.venv-vllmserve/bin:$PATH CUDA_VISIBLE_DEVICES="$GPU" HF_HOME=$PROJECT_ROOT/hf_cache setsid nohup \
  "$PROJECT_ROOT/.venv-vllmserve/bin/vllm" serve Qwen/Qwen3.5-27B-FP8 \
  --served-model-name gpt-4o-2024-08-06 --port "$PORT" --tensor-parallel-size 1 \
  --max-model-len 16384 --gpu-memory-utilization "${JUDGE_GPU_UTIL:-0.55}" \
  --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 32 \
  --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
  > "$OUT_ROOT/judge_vllm.log" 2>&1 < /dev/null &
JPID=$!
trap 'kill $JPID 2>/dev/null; sleep 20; kill -9 $JPID 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
  kill -0 "$JPID" 2>/dev/null || { say "judge died at startup, see judge_vllm.log"; exit 1; }
  sleep 15
done
say "judge ready"

for n in "${NAMES[@]}"; do
  say "judge + report $n"
  # asr/timing/features are already done, so the score stage only runs behavior + stats.
  bash "$FDB/bench_personaplex.sh" --name "$n" ${ARGS[$n]} --gpu "$GPU" --stages "score report" \
    --judge-url "http://localhost:$PORT/v1" > "$OUT_ROOT/judge_$n.out" 2>&1 || say "judge $n failed"
done

source "$FDB/activate_fdb.sh"
(cd "$FDB/sweep_tools" && python compare_models.py --root "$OUT_ROOT" "${NAMES[@]}") | tee -a "$LOG"
say "ALL DONE -> $OUT_ROOT/compare.md"
touch "$OUT_ROOT/ALL_DONE"
