#!/usr/bin/env bash
# v3 evaluation of PersonaPlex providers: v3's three evaluators, unchanged, through run_eval.py
# (judge fallbacks counted), then one comparison table.
#
#   bash eval_v3.sh [--judge local|api] [--judge-url URL] [--gpu N] <provider>...
#
#   --judge local   (default) start vLLM Qwen/Qwen3.5-27B-FP8, as for the v1.5 runs, served under
#                   BOTH gpt-4o (the name v3's evaluators hardcode) and gpt-4o-2024-08-06
#   --judge api     OPENAI_API_KEY from the env or v1_v1.5/.env: real gpt-4o, as in the paper;
#                   use this for numbers next to the published table
#   --judge-url     an already-running OpenAI-compatible judge that answers to "gpt-4o"
#
# Out: bench_runs/personaplex_v3/<provider>/{evaluation_report,pass_rate_report,latency_report}.json
#      (+ .judge.json each), bench_runs/personaplex_v3/compare.md
set -eo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FDB="$(cd "$HERE/.." && pwd)"
set -a; . "$HERE/bench.env"; set +a
ROOT="${FDB_V3_DATA:-$FDB/data/fdb_dataset/v3.0/fdb_v3_data_released}"
OUT_ROOT="${FDB_V3_OUT:-$FDB/bench_runs/personaplex_v3}"
JUDGE=local JUDGE_URL="" GPU=0 PROVIDERS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --judge) JUDGE="$2"; shift 2 ;;
    --judge-url) JUDGE_URL="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) PROVIDERS+=("$1"); shift ;;
  esac
done
[ ${#PROVIDERS[@]} -gt 0 ] || { echo "no providers given" >&2; exit 2; }
mkdir -p "$OUT_ROOT"
LOG="$OUT_ROOT/eval.log"
say() { echo "[eval_v3 $(date '+%F %T')] $*" | tee -a "$LOG"; }
source "$FDB/activate_fdb.sh"

JPID=""
# The judge runs under setsid, so $JPID leads its own process group: stop the whole group (vllm
# serve + EngineCore), and wait until it is really gone, so no orphan keeps its GPU memory.
stop_judge() {
  [ -n "$JPID" ] || return 0
  kill -TERM -- "-$JPID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 -- "-$JPID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$JPID" 2>/dev/null
  JPID=""
}
trap stop_judge EXIT
if [ -n "$JUDGE_URL" ]; then
  export OPENAI_BASE_URL="$JUDGE_URL" OPENAI_API_KEY="${OPENAI_API_KEY:-local-judge}"
elif [ "$JUDGE" = local ]; then
  say "starting local judge on GPU $GPU port $JUDGE_PORT"
  # vLLM JIT-builds its sampler with ninja, which lives only in the venv bin
  PATH=$PROJECT_ROOT/.venv-vllmserve/bin:$PATH CUDA_VISIBLE_DEVICES="$GPU" \
  HF_HOME=$PROJECT_ROOT/hf_cache setsid nohup \
    "$PROJECT_ROOT/.venv-vllmserve/bin/vllm" serve Qwen/Qwen3.5-27B-FP8 \
    --served-model-name gpt-4o gpt-4o-2024-08-06 --port "$JUDGE_PORT" --tensor-parallel-size 1 \
    --max-model-len 16384 --gpu-memory-utilization "${JUDGE_GPU_UTIL:-0.55}" \
    --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 32 \
    --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
    > "$OUT_ROOT/judge_vllm.log" 2>&1 < /dev/null &
  JPID=$!
  for _ in $(seq 1 120); do
    curl -sf --max-time 5 "http://localhost:$JUDGE_PORT/v1/models" >/dev/null 2>&1 && break
    kill -0 "$JPID" 2>/dev/null || { say "judge died at startup, see $OUT_ROOT/judge_vllm.log"; exit 1; }
    sleep 15
  done
  export OPENAI_BASE_URL="http://localhost:$JUDGE_PORT/v1" OPENAI_API_KEY=local-judge
else
  [ -n "${OPENAI_API_KEY:-}" ] || { say "--judge api but OPENAI_API_KEY is empty"; exit 1; }
fi

# Preflight: the evaluators ask for model "gpt-4o" and swallow every error.
python - <<'EOF' || { say "judge preflight failed (model gpt-4o at ${OPENAI_BASE_URL:-api.openai.com})"; exit 1; }
from openai import OpenAI
r = OpenAI().chat.completions.create(model="gpt-4o", temperature=0, max_tokens=20,
    messages=[{"role": "user", "content": 'Reply with only {"ok": true}'}])
print("[judge preflight]", r.choices[0].message.content)
EOF

cd "$FDB/v3"   # evaluators resolve their defaults relative to v3/
rc_all=0
for P in "${PROVIDERS[@]}"; do
  n=$(find "$ROOT" -name "result_${P}.json" | wc -l)
  [ "$n" -gt 0 ] || { say "$P: no result files, skipped"; continue; }
  O="$OUT_ROOT/$P"; mkdir -p "$O"
  say "$P: $n results"
  for step in "evaluate_tool_calls evaluation_report.json --benchmark benchmark_data_v2.json --use-llm" \
              "evaluate_pass_rate pass_rate_report.json --benchmark benchmark_data_v2.json --use-llm" \
              "analyze_tool_latency latency_report.json"; do
    set -- $step
    mod=$1 rep=$2; shift 2
    rc=0
    python -u "$HERE/run_eval.py" "$mod" --results-dir "$ROOT" --provider "$P" \
      --output "$O/$rep" "$@" > "$O/${mod}.log" 2>&1 || rc=$?
    tail -n 4 "$O/${mod}.log" | sed "s/^/    /" | tee -a "$LOG"
    [ $rc = 0 ] || { say "$P $mod exit $rc (2 = judge fallbacks, see $O/${mod}.log)"; rc_all=1; }
  done
done
cd "$HERE"
python compare_v3.py --root "$OUT_ROOT" "${PROVIDERS[@]}" | tee -a "$LOG"
exit $rc_all
