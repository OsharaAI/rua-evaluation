#!/usr/bin/env bash
# Run ONE PersonaPlex model server for the v3 bench, in the foreground.
#
#   bash start_model.sh <model> [port] [gpu]      e.g.  bash start_model.sh v4_step7832_int8 8998 0
#
# <model> is a key of models.sh. Flags and environment as production's
# personaplex-realtime-server/scripts/run_model.sh (--client-tools, --compact-system-prompt,
# --reject-when-busy, the datagen voices, MOSHI_FORCE_TOOL_ARGS=0 ...), run from the bench's own
# server copy (server/build_server.sh), which adds --quant. Nothing of production is started or
# touched: its own port, no router, no systemd, no registration. The *_opt models run the Baseten
# optimized copy (server/build_server_opt.sh) with its speed env on top (PP_MODEL_ENV, models.sh):
# torch.compile on, 8 depformer steps, [timing] lines in the log.
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/models.sh"
MODEL=${1:?usage: start_model.sh <model> [port] [gpu]}
PORT=${2:-8998}
GPU=${3:-0}
[ -n "${PP_MODEL_ARGS[$MODEL]+x}" ] || { echo "unknown model $MODEL (models.sh: ${PP_MODELS[*]})" >&2; exit 2; }
SRV="$HERE/server/$(pp_server "$MODEL")"
[ -f "$SRV/moshi/moshi/server.py" ] || { echo "no server copy at $SRV; run server/build_server*.sh" >&2; exit 1; }
PY=${PERSONAPLEX_PYTHON:-/home/ubuntu/miniconda3/envs/personaplex/bin/python}
VOICES=${PERSONAPLEX_VOICES:-$PROJECT_ROOT/personaplex-finetuning/voices}
[ -f "$VOICES/serena.wav" ] || { echo "$VOICES has no serena.wav (stage_voices.sh)" >&2; exit 1; }

cd "$SRV"
. ./env.sh                      # PYTHONPATH=<copy>/moshi:<copy>, ahead of the editable install
export CUDA_VISIBLE_DEVICES=$GPU NO_TORCH_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MOSHI_FORCE_TOOL_ARGS=0 MOSHI_TOKEN_LOG=0 MOSHI_RAG_STT=0
export MOSHI_MAX_HOLD_FRAMES=${MOSHI_MAX_HOLD_FRAMES:-250}
# shellcheck disable=SC2086
[ -z "${PP_MODEL_ENV[$MODEL]:-}" ] || export ${PP_MODEL_ENV[$MODEL]}
[ -n "$NO_TORCH_COMPILE" ] || unset NO_TORCH_COMPILE   # compile on, as on Baseten (unset there)
echo "[$(date '+%F %T')] PersonaPlex $MODEL on GPU $GPU port $PORT: ${PP_MODEL_ARGS[$MODEL]:-<base, no adapter>}"
echo "  server $SRV; env: ${PP_MODEL_ENV[$MODEL]:-NO_TORCH_COMPILE=1}"
# shellcheck disable=SC2086
exec "$PY" -u -m moshi.server --host 127.0.0.1 --port "$PORT" --static none \
  --client-tools --compact-system-prompt --reject-when-busy --voice-prompt-dir "$VOICES" \
  ${PP_MODEL_ARGS[$MODEL]} ${PERSONAPLEX_SERVER_ARGS:-}
