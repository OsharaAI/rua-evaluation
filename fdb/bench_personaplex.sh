#!/usr/bin/env bash
# ============================================================================
# Full-Duplex-Bench v1.5 for one PersonaPlex model: plain NVIDIA PersonaPlex,
# or PersonaPlex + a toolcalling LoRA adapter.
#
# Thin wrapper over the existing pieces:
#   gen    personaplex-finetuning/training/lora_scale_sweep.py  (personaplex env)
#            base:    --base-model                 -> <out>/fdb/base_personaplex
#            adapter: --adapter X --scales 1.0     -> <out>/fdb/scale_1.00
#                     (+ tool-call eval on the 202-clip test set -> <out>/tool)
#   score  sweep_tools/score_sweep.py   asr, timing, features, then behavior
#          (LLM judge) and stats                              (FDB env)
#   report sweep_tools/aggregate_sweep.py -> <out>/report/{tables.md,metrics.json,fig_*}
#
# Every stage is resumable: finished outputs are skipped on re-run.
#
# Usage:
#   bash bench_personaplex.sh --name base --base
#   bash bench_personaplex.sh --name v4_step4895 \
#       --adapter ../personaplex-finetuning/runs/toolcalling_v4/adapter_epoch02_step4895.pt
#   bash bench_personaplex.sh --name v4_step7832 \
#       --adapter ../personaplex-finetuning/runs/toolcalling_v4/adapter_epoch02_step7832.pt
#   python sweep_tools/compare_models.py --root bench_runs/personaplex base v4_step4895 v4_step7832
#
# Options:
#   --name NAME          output dir name under --out-root (required)
#   --base               plain PersonaPlex, no adapter / action head
#   --adapter PATH       LoRA adapter .pt (from a run dir with config.json)
#   --run-dir DIR        run dir whose config.json built the adapter
#                        (default: the adapter's directory; for --base: toolcalling_v4,
#                        only used for the base ckpt / mimi / tokenizer / voice paths)
#   --out-root DIR       default: full-duplex-bench/bench_runs/personaplex
#   --gpu N              CUDA device for generation and the judge (default 1;
#                        GPU 0 hosts the voicechat stack on this box)
#   --stages "..."       subset of: gen score report (default: all three)
#   --judge local|api    local: start a vLLM judge (Qwen3.5-27B-FP8 served as
#                        gpt-4o-2024-08-06, same as the LoRA-scale sweep) for the
#                        behavior stage; api: use OPENAI_API_KEY / OPENAI_BASE_URL
#                        from the env or v1_v1.5/.env (default: local)
#   --judge-url URL      use an already-running OpenAI-compatible judge (e.g. one shared
#                        local vLLM for several models) instead of --judge
#   --no-judge           skip behavior + stats (no appropriate-behaviour rates)
#   --skip-tool-eval     adapters only: FDB generation only, no tool-call eval
#   --quant int8|fp8     adapters only: merge the adapter, quantize the LM weights to 8 bits
#                        (moshi.utils.quant from the personaplex-quant worktree, as served by
#                        moshi.server --quant), FDB only (no tool-call eval)
#   --limit N            first N ids per FDB subset (smoke test)
#   --fdb-batch N        generation batch size (default 16)
# ============================================================================
set -eo pipefail   # no -u: conda activate scripts reference unset vars
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)

FDB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPX="$(cd "$FDB/../personaplex-finetuning" && pwd)"
CONDA_DIR="$HOME/miniconda3"

NAME="" BASE=0 ADAPTER="" RUN_DIR="" OUT_ROOT="$FDB/bench_runs/personaplex" GPU=1
STAGES="gen score report" QUANT="" JUDGE=local JUDGE_URL="" NO_JUDGE=0 SKIP_TOOL=0 LIMIT="" FDB_BATCH=16
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --base) BASE=1; shift ;;
    --adapter) ADAPTER="$(readlink -f "$2")"; shift 2 ;;
    --run-dir) RUN_DIR="$(readlink -f "$2")"; shift 2 ;;
    --out-root) OUT_ROOT="$(readlink -f "$2")"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --judge) JUDGE="$2"; shift 2 ;;
    --judge-url) JUDGE_URL="$2"; shift 2 ;;
    --no-judge) NO_JUDGE=1; shift ;;
    --skip-tool-eval) SKIP_TOOL=1; shift ;;
    --quant) QUANT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --fdb-batch) FDB_BATCH="$2"; shift 2 ;;
    -h|--help) sed -n '2,49p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -n "$NAME" ] || { echo "--name is required" >&2; exit 2; }
if [ "$BASE" = 1 ]; then
  [ -z "$ADAPTER" ] || { echo "--base and --adapter are exclusive" >&2; exit 2; }
  RUN_DIR="${RUN_DIR:-$PPX/runs/toolcalling_v4}"
  [ -z "$QUANT" ] || { echo "--quant needs --adapter" >&2; exit 2; }
else
  [ -f "$ADAPTER" ] || { echo "--adapter missing or not found (use --base for plain PersonaPlex)" >&2; exit 2; }
  RUN_DIR="${RUN_DIR:-$(dirname "$ADAPTER")}"
fi
[ -f "$RUN_DIR/config.json" ] || { echo "no config.json in $RUN_DIR" >&2; exit 2; }

OUT="$OUT_ROOT/$NAME"
mkdir -p "$OUT"
LOG="$OUT/bench.log"
say() { echo "[bench $NAME $(date '+%F %T')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="$GPU"
source "$CONDA_DIR/etc/profile.d/conda.sh"

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

# ---- gen -------------------------------------------------------------------
if has_stage gen; then
  say "gen: $([ "$BASE" = 1 ] && echo 'plain PersonaPlex' || echo "adapter $ADAPTER") on GPU $GPU -> $OUT"
  conda activate personaplex
  source "$PPX/env.sh"
  # The 8-bit kernels live only in the personaplex-quant worktree's moshi (training/ is identical).
  [ -n "$QUANT" ] && export PYTHONPATH="$PPX/../personaplex-quant/moshi:$PYTHONPATH"
  args=(--run-dir "$RUN_DIR" --fdb-root "$FDB/data/fdb_dataset/v1.5" --out "$OUT"
        --fdb-batch "$FDB_BATCH")
  [ -n "$LIMIT" ] && args+=(--fdb-limit "$LIMIT" --tool-max-clips "$((LIMIT * 4))")
  if [ "$BASE" = 1 ]; then
    # --adapter/--scales are required by the CLI but ignored with --base-model.
    args+=(--base-model --adapter none --scales 0)
  else
    # Scale 1.0 = alpha/r of the trained adapter, i.e. the adapter exactly as trained.
    args+=(--adapter "$ADAPTER" --scales 1.0)
    [ "$SKIP_TOOL" = 1 ] && args+=(--skip-tool)
    [ -n "$QUANT" ] && args+=(--quant "$QUANT")
  fi
  (cd "$PPX" && NO_TORCH_COMPILE=1 python -u -m training.lora_scale_sweep "${args[@]}") 2>&1 | tee -a "$LOG"
  conda deactivate
  say "gen done"
fi

# ---- score -----------------------------------------------------------------
JPID=""
stop_judge() { [ -n "$JPID" ] && { kill "$JPID" 2>/dev/null; sleep 20; kill -9 "$JPID" 2>/dev/null; JPID=""; } || true; }
trap stop_judge EXIT

if has_stage score; then
  source "$FDB/activate_fdb.sh"
  say "score: asr timing features"
  python -u "$FDB/sweep_tools/score_sweep.py" --sweep "$OUT" --stages asr timing features 2>&1 | tee -a "$LOG"

  if [ "$NO_JUDGE" = 0 ]; then
    if [ -n "$JUDGE_URL" ]; then
      curl -sf --max-time 5 "$JUDGE_URL/models" >/dev/null || { say "judge not reachable at $JUDGE_URL"; exit 1; }
      export OPENAI_BASE_URL="$JUDGE_URL" OPENAI_API_KEY=local-judge
    elif [ "$JUDGE" = local ]; then
      PORT="${JUDGE_PORT:-8100}"
      say "starting local judge on port $PORT (GPU $GPU)"
      # vLLM JIT-builds its sampler with ninja, which lives only in the venv bin
      PATH=$PROJECT_ROOT/.venv-vllmserve/bin:$PATH HF_HOME=$PROJECT_ROOT/hf_cache setsid nohup \
        "$PROJECT_ROOT/.venv-vllmserve/bin/vllm" serve Qwen/Qwen3.5-27B-FP8 \
        --served-model-name gpt-4o-2024-08-06 --port "$PORT" --tensor-parallel-size 1 \
        --max-model-len 16384 --gpu-memory-utilization "${JUDGE_GPU_UTIL:-0.55}" \
        --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 32 \
        --enable-prefix-caching --default-chat-template-kwargs '{"enable_thinking": false}' \
        > "$OUT/judge_vllm.log" 2>&1 < /dev/null &
      JPID=$!
      for i in $(seq 1 120); do
        curl -sf --max-time 5 "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && break
        kill -0 "$JPID" 2>/dev/null || { say "judge died at startup, see $OUT/judge_vllm.log"; exit 1; }
        sleep 15
      done
      export OPENAI_BASE_URL="http://localhost:$PORT/v1" OPENAI_API_KEY=local-judge
      say "judge ready (pid $JPID)"
    else
      [ -n "${OPENAI_API_KEY:-}" ] || { say "--judge api but OPENAI_API_KEY is empty (v1_v1.5/.env)"; exit 1; }
    fi
    python -u "$FDB/sweep_tools/score_sweep.py" --sweep "$OUT" --stages behavior --workers 16 2>&1 | tee -a "$LOG"
    stop_judge
    python -u "$FDB/sweep_tools/score_sweep.py" --sweep "$OUT" --stages stats 2>&1 | tee -a "$LOG"
  fi
  say "score done"
fi

# ---- report ----------------------------------------------------------------
if has_stage report; then
  source "$FDB/activate_fdb.sh"
  python "$FDB/sweep_tools/aggregate_sweep.py" --sweep "$OUT" 2>&1 | tee -a "$LOG"
  say "report: $OUT/report/tables.md"
fi
