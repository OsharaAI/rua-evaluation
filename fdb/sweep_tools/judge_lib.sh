# Source me. Local vLLM judge (Qwen3.5-27B-FP8, as every PersonaPlex FDB run so far) with the fixes
# the earlier runs needed:
#   - served under every model name the upstream evaluators hardcode: gpt-4o-2024-08-06 (v1.5
#     behavior), gpt-4o (v3), gpt-4-turbo (v1.0 user_interruption). A name the server does not know
#     makes the evaluators fall back silently.
#   - started under setsid and stopped as a whole process group (vllm serve + EngineCore), waiting
#     until it is gone, so no orphan keeps GPU memory (bench_personaplex.sh only killed the leader).
#   - preflight: one real completion under the exact model name before any evaluator runs (the
#     evaluators swallow API errors).
#   - free-memory check before starting, since GPU 0 often hosts the voicechat stack.
#
#   judge_start GPU PORT LOGFILE      exports OPENAI_BASE_URL / OPENAI_API_KEY
#   judge_preflight MODEL [MODEL...]
#   judge_stop                        (also installed as an EXIT trap by judge_start)
#   gpu_free_gb GPU

export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
VLLM_VENV=${VLLM_VENV:-$PROJECT_ROOT/.venv-vllmserve}
JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen3.5-27B-FP8}
JUDGE_GPU_UTIL=${JUDGE_GPU_UTIL:-0.55}
JUDGE_NAMES=${JUDGE_NAMES:-"gpt-4o-2024-08-06 gpt-4o gpt-4-turbo"}
JPID=""

gpu_free_gb() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | awk '{print int($1/1024)}'
}

judge_stop() {
  [ -n "$JPID" ] || return 0
  kill -TERM -- "-$JPID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 -- "-$JPID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$JPID" 2>/dev/null
  JPID=""
}

judge_start() {
  local gpu=$1 port=$2 log=$3
  local need
  need=$(awk -v u="$JUDGE_GPU_UTIL" 'BEGIN{print int(u*80)}')
  local free; free=$(gpu_free_gb "$gpu")
  if [ "$free" -lt "$need" ]; then
    echo "[judge] GPU $gpu has ${free} GB free, the judge needs ~${need} GB (JUDGE_GPU_UTIL=$JUDGE_GPU_UTIL)" >&2
    return 1
  fi
  # vLLM JIT-builds its sampler with ninja, which lives only in the venv bin
  # shellcheck disable=SC2086
  PATH="$VLLM_VENV/bin:$PATH" CUDA_VISIBLE_DEVICES="$gpu" HF_HOME=$PROJECT_ROOT/hf_cache \
    setsid nohup "$VLLM_VENV/bin/vllm" serve "$JUDGE_MODEL" \
    --served-model-name $JUDGE_NAMES --port "$port" --tensor-parallel-size 1 \
    --max-model-len 16384 --gpu-memory-utilization "$JUDGE_GPU_UTIL" \
    --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 32 \
    --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
    > "$log" 2>&1 < /dev/null &
  JPID=$!
  trap judge_stop EXIT
  for _ in $(seq 1 120); do
    curl -sf --max-time 5 "http://localhost:$port/v1/models" >/dev/null 2>&1 && break
    kill -0 "$JPID" 2>/dev/null || { echo "[judge] died at startup, see $log" >&2; JPID=""; return 1; }
    sleep 15
  done
  curl -sf --max-time 5 "http://localhost:$port/v1/models" >/dev/null 2>&1 || { echo "[judge] not up after 30 min" >&2; return 1; }
  export OPENAI_BASE_URL="http://localhost:$port/v1" OPENAI_API_KEY=local-judge
}

# Needs the FDB env (openai package) active.
judge_preflight() {
  local m
  for m in "$@"; do
    JM="$m" python - <<'EOF' || { echo "[judge] preflight failed for model $m at ${OPENAI_BASE_URL:-api.openai.com}" >&2; return 1; }
import os
from openai import OpenAI
r = OpenAI().chat.completions.create(model=os.environ["JM"], temperature=0, max_tokens=20,
    messages=[{"role": "user", "content": 'Reply with only {"ok": true}'}])
print(f"[judge preflight] {os.environ['JM']}: {r.choices[0].message.content}")
EOF
  done
}
