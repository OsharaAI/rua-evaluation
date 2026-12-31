#!/usr/bin/env bash
# H100 measurements for tab:efficiency (reference-server row) and tab:memory_budget (bf16 / int8 components).
# + VoiceChat on the H100 (tab:efficiency). Runs after the gate queue (tmux eot_gate) ends, whatever its verdict. ~35 min of GPU.
set -o pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
D=$PROJECT_ROOT/full-duplex-bench/bench_runs/h100_measure; S=$PROJECT_ROOT/full-duplex-bench/v3_personaplex/server
PY=/home/ubuntu/miniconda3/envs/personaplex/bin/python; AD=$PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt
LOG=$D/run.log; say() { echo "[h100 $(TZ=UTC date '+%F %T') UTC] $*" | tee -a "$LOG"; }
say "waiting for the gate queue (tmux eot_gate)"
while tmux has-session -t eot_gate 2>/dev/null; do sleep 60; done
pkill -f "backend/local.py" 2>/dev/null; sleep 10
say "GPU before: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
run() {  # tag copy [args]
  local tag=$1 copy=$2; shift 2
  say "$tag ($copy $*)"
  ( cd $S/$copy && export PYTHONPATH=$S/$copy/moshi:$S/$copy:$PROJECT_ROOT/personaplex-finetuning CUDA_VISIBLE_DEVICES=0 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NO_TORCH_COMPILE=1 MOSHI_FORCE_TOOL_ARGS=0 MOSHI_TOKEN_LOG=0 MOSHI_RAG_STT=0
    . ./env.sh; export PYTHONPATH=$S/$copy/moshi:$S/$copy
    timeout 1800 $PY -u $D/measure_h100.py --tag $tag "$@" ) > $D/$tag.log 2>&1
  say "$tag rc=$?: $(/usr/bin/python3 -c "import json;r=json.load(open('$D/$tag.json'));print({k:r[k] for k in ('mean_ms','p95_ms','max_ms','rtf','peak_process_gib')})" 2>/dev/null)"
}
run ref_bf16 personaplex_srv --frames 7500
run tools_bf16 personaplex_srv --adapter $AD --frames 3000
run tools_int8 personaplex_srv_opt --adapter $AD --quant int8 --frames 3000
# VoiceChat, fresh container with NVIDIA's default memory fractions (0.45 / 0.40), one 400 s session, no tools
say "VoiceChat: starting a fresh container (LLM 0.45 / TTS 0.40)"
( cd $PROJECT_ROOT/nemotron-voicechat-server && VOICECHAT_DATA=$PROJECT_ROOT/nemotron-voicechat \
    LLM_GPU_MEM_UTIL=0.45 TTS_GPU_MEM_UTIL=0.40 bash scripts/start_model.sh ) >> $D/voicechat_start.log 2>&1
if curl -s --max-time 5 http://127.0.0.1:9001/v1/realtime/health | grep -q '"status":"ok"'; then
  timeout 900 /usr/bin/python3 -u $D/measure_voicechat.py --seconds 400 > $D/voicechat_h100.log 2>&1
  say "VoiceChat rc=$?: $(/usr/bin/python3 -c "import json;r=json.load(open('$D/voicechat_h100.json'));print(r['stats_1_stream_last'], r['peak_gpu_gib'])" 2>/dev/null)"
else
  say "VoiceChat did not become healthy; see $D/voicechat_start.log"
fi
sudo docker rm -f nemotron-labs-voicechat >/dev/null 2>&1; say "VoiceChat container removed; GPU: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
say "ALL DONE"
