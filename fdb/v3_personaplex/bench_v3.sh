#!/usr/bin/env bash
# FDB-v3 (tool use) for PersonaPlex models, end to end on this box:
#
#   local LiveKit server (livekit/)  <-  lk_client.py streams each clip     (run_v3.py, FDB env)
#        |                                                                    ASR + result json
#   pp_agent.py (LiveKit env): v3 mock tools, prod PersonaPlex plugin
#        |  ws, --client-tools protocol
#   moshi.server (start_model.sh), one model at a time on --port
#
# For each model: start its server, run every toolset over the 100 clips, stop it. Then
# (stage eval) the v3 evaluators + comparison via eval_v3.sh. Resumable: finished clips
# (result_<provider>.json present) are skipped unless --force.
#
#   bash bench_v3.sh                                   # all models x {all12, domain}, then eval
#   bash bench_v3.sh --models "v4_step7832" --toolsets all12 --limit 3 --stages infer   # smoke
#
# Options:
#   --models "..."     keys of models.sh (default: all of them)
#   --toolsets "..."   all12 (the 12 v3 tools, as every provider gets) and/or domain (the clip's
#                      3 domain tools; not comparable to other providers) (default: both)
#   --stages "..."     infer eval (default: both)
#   --gpu N            model server, ASR and local judge (default 0)
#   --port N           model server port (default 8998, must match PERSONAPLEX_URL in bench.env)
#   --limit N          first N clips (smoke test)
#   --force            re-run clips that already have results
#   --judge ... / --judge-url URL    passed to eval_v3.sh
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FDB="$(cd "$HERE/.." && pwd)"
source "$HERE/models.sh"
set -a; . "$HERE/bench.env"; set +a

MODELS="${PP_MODELS[*]}" TOOLSETS="all12 domain" STAGES="infer eval" GPU=0 PORT=8998
LIMIT="" FORCE="" EVAL_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS="$2"; shift 2 ;;
    --toolsets) TOOLSETS="$2"; shift 2 ;;
    --stages) STAGES="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --force) FORCE=--force; shift ;;
    --judge|--judge-url) EVAL_ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
export PERSONAPLEX_URL="http://127.0.0.1:$PORT"
for m in $MODELS; do [ -n "${PP_MODEL_ARGS[$m]+x}" ] || { echo "unknown model $m" >&2; exit 2; }; done
for t in $TOOLSETS; do [[ $t == all12 || $t == domain ]] || { echo "unknown toolset $t" >&2; exit 2; }; done

LOGS="$HERE/logs"; mkdir -p "$LOGS"
LOG="$LOGS/bench_v3.log"
say() { echo "[bench_v3 $(date '+%F %T')] $*" | tee -a "$LOG"; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
DATA="$FDB/data/fdb_dataset/v3.0"
ROOT="$DATA/fdb_v3_data_released"
LK_PY="$FDB/.venv-v3lk/bin/python"

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
port_up() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

providers=()
for m in $MODELS; do for t in $TOOLSETS; do providers+=("$(pp_provider "$m" "$t")"); done; done

if has_stage infer; then
  # -- prerequisites ----------------------------------------------------------------------
  if [ ! -d "$ROOT" ]; then
    say "extracting the v3 data -> $ROOT"
    unzip -q "$DATA/fdb_v3_data_released.zip" -d "$DATA" -x '__MACOSX/*'
  fi
  [ -x "$HERE/livekit/bin/livekit-server" ] || { say "no livekit-server; run livekit/fetch_livekit_server.sh"; exit 1; }
  [ -f "$HERE/server/personaplex_srv/moshi/moshi/server.py" ] || bash "$HERE/server/build_server.sh" >> "$LOG" 2>&1
  for m in $MODELS; do
    if [ "$(pp_server "$m")" = personaplex_srv_opt ] && [ ! -f "$HERE/server/personaplex_srv_opt/moshi/moshi/server.py" ]; then
      bash "$HERE/server/build_server_opt.sh" >> "$LOG" 2>&1; break
    fi
  done
  [ -x "$LK_PY" ] || { say "no LiveKit env at $LK_PY (see README)"; exit 1; }
  ! port_up "$PORT" || { say "port $PORT is already taken"; exit 1; }

  # -- LiveKit server + agent (shared by every model) -------------------------------------
  if ! port_up 7890; then
    "$HERE/livekit/bin/livekit-server" --config "$HERE/livekit/livekit.yaml" > "$LOGS/livekit.log" 2>&1 &
    PIDS+=($!)
    for _ in $(seq 1 40); do port_up 7890 && break; sleep 0.5; done
    port_up 7890 || { say "livekit-server did not come up, see $LOGS/livekit.log"; exit 1; }
  fi
  (cd "$HERE/agent" && exec "$LK_PY" -u pp_agent.py start) > "$LOGS/agent.log" 2>&1 &
  PIDS+=($!)
  say "livekit + agent up (agent log $LOGS/agent.log)"

  for m in $MODELS; do
    say "model $m: starting server on GPU $GPU port $PORT"
    bash "$HERE/start_model.sh" "$m" "$PORT" "$GPU" > "$LOGS/model_$m.log" 2>&1 &
    MPID=$!
    for _ in $(seq 1 180); do
      curl -sf --max-time 3 "$PERSONAPLEX_URL/health" >/dev/null 2>&1 && break
      kill -0 "$MPID" 2>/dev/null || { say "model $m died at startup, see $LOGS/model_$m.log"; exit 1; }
      sleep 5
    done
    curl -sf --max-time 3 "$PERSONAPLEX_URL/health" | tee -a "$LOG"; echo
    for t in $TOOLSETS; do
      P=$(pp_provider "$m" "$t")
      say "run $P"
      ( source "$FDB/activate_fdb.sh" && CUDA_VISIBLE_DEVICES="$GPU" python -u "$HERE/run_v3.py" \
          --provider "$P" --toolset "$t" --root_dir "$ROOT" ${LIMIT:+--limit "$LIMIT"} $FORCE ) \
        > "$LOGS/run_$P.log" 2>&1 || say "run $P exit $? (see $LOGS/run_$P.log)"
      tail -n 1 "$LOGS/run_$P.log" | tee -a "$LOG"
    done
    kill "$MPID" 2>/dev/null; wait "$MPID" 2>/dev/null || true
    for _ in $(seq 1 60); do port_up "$PORT" || break; sleep 1; done
  done
  cleanup; PIDS=()
fi

if has_stage eval; then
  bash "$HERE/eval_v3.sh" --gpu "$GPU" "${EVAL_ARGS[@]}" "${providers[@]}" 2>&1 | tee -a "$LOG"
fi
say "done: ${providers[*]}"
