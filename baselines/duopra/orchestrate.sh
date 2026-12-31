#!/usr/bin/env bash
# Unattended: finish VoiceChat in-house -> free GPU -> Duopra in-house (<= 8-tool subset, 3 catalog groups).
# Duopra continues past its smoke test only if the 2 smoke clips scored and replayed to completion.
set -uo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project}"   # folder holding the sibling checkouts (see README)
R=$PROJECT_ROOT
VCDIR=$R/nemotron-voicechat/inhouse
DI=$R/duopra/inhouse
VCOUT=$R/personaplex-finetuning/eval_outputs/inhouse_voicechat
DOUT=$R/personaplex-finetuning/eval_outputs/inhouse_duopra
LOG=$DI/orchestrate.log
say(){ echo "[orch $(TZ=UTC date '+%F %T') UTC] $*" | tee -a "$LOG"; }

# 1) wait for the VoiceChat run (tmux vc_inhouse) to end
say "waiting for VoiceChat in-house run"
while tmux has-session -t vc_inhouse 2>/dev/null; do sleep 60; done
n=$(ls $VCOUT/clips | wc -l); err=$(grep -l '"error"' $VCOUT/clips/*.json 2>/dev/null | xargs -r grep -L '"metrics": {' | wc -l)
say "VoiceChat done: $n clip records, $err error records"
if [ "$err" -gt 0 ] && curl -s --max-time 5 http://127.0.0.1:9001/v1/realtime/health | grep -q '"status":"ok"'; then
  ids=$(grep -l '"error"' $VCOUT/clips/*.json | xargs -r grep -L '"metrics": {' | xargs -n1 basename | sed 's/.json$//' | paste -sd,)
  say "re-running VoiceChat error clips: $ids"
  ( cd $VCDIR && /usr/bin/python3 -W ignore run_inhouse_vc.py --concurrency 2 --force --ids "$ids" >> run_full.log 2>&1 )
fi
( cd $R/personaplex-finetuning/dataset/inhouse_v8 && /usr/bin/python3 -W ignore compare_external.py > /dev/null 2>&1 ) && say "compare.md updated (VoiceChat)"

# 2) free the GPU
say "stopping VoiceChat container"
sudo docker rm -f nemotron-labs-voicechat >/dev/null 2>&1
sleep 20
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee -a "$LOG"

# 3) Duopra per catalog group
export DUPLEX_CONDA_PREFIX=/home/ubuntu/envs/duopra DUPLEX_MODEL_DIR=$R/duopra/weights DUPLEX_GPU_ID=0 \
       DUPLEX_RUN_DIR=/home/ubuntu/duopra_state DUPLEX_PORT=23479 \
       DUPLEX_EVAL_SCOPE_DISCOVERY=1   # discovery ranks only the clip's declared tools (tool_runtime.py eval patch)
start_duopra(){
  export DUPLEX_CUSTOM_TOOLS=$DI/tools_g$1
  ( cd $R/duopra/repo && setsid nohup bash scripts/start.sh > $DI/server_g$1.log 2>&1 < /dev/null & )
  for i in $(seq 1 120); do
    curl -s --max-time 5 http://127.0.0.1:23479/health 2>/dev/null | grep -q "\"ready\": *true" && return 0
    sleep 10
  done
  return 1
}
stop_duopra(){ pkill -f "backend/local.py" 2>/dev/null; sleep 15; }
vram_sampler(){ while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $DI/vram_g$1.txt; sleep 5; done; }

for g in 0 1 2; do
  say "starting Duopra, catalog group $g"
  if ! start_duopra $g; then say "Duopra did not become ready (group $g); see server_g$g.log"; tail -20 $DI/server_g$g.log >> "$LOG"; stop_duopra; exit 1; fi
  say "Duopra ready: $(curl -s http://127.0.0.1:23479/api/status | head -c 300)"
  vram_sampler $g & VS=$!
  if [ "$g" = 0 ]; then
    say "smoke: 2 clips"
    ( cd $DI && $DUPLEX_CONDA_PREFIX/bin/python -W ignore run_inhouse_duopra.py run --group 0 --limit 2 --force --out $DI/smoke >> $DI/run_g0.log 2>&1 )
    ok=$(/usr/bin/python3 -c "
import json,glob;fs=glob.glob('$DI/smoke/clips/*.json');rs=[json.load(open(f)) for f in fs]
print(int(len(rs)==2 and all(r.get('metrics') is not None and r.get('media_complete') for r in rs)))")
    if [ "$ok" != 1 ]; then say "smoke FAILED; stopping (see $DI/smoke and run_g0.log)"; kill $VS; stop_duopra; exit 1; fi
    say "smoke ok"
  fi
  ( cd $DI && $DUPLEX_CONDA_PREFIX/bin/python -W ignore run_inhouse_duopra.py run --group $g --out $DOUT >> $DI/run_g$g.log 2>&1 )
  kill $VS 2>/dev/null
  say "group $g done: $(ls $DOUT/clips | wc -l) Duopra records so far; peak VRAM $(sort -n $DI/vram_g$g.txt | tail -1) MiB"
  stop_duopra
done
( cd $R/personaplex-finetuning/dataset/inhouse_v8 && /usr/bin/python3 -W ignore compare_external.py > /dev/null 2>&1 ) && say "compare.md updated (VoiceChat + Duopra)"
say "ALL DONE"
