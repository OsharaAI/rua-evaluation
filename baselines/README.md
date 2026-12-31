# Baselines on ToolDuplex

The two open native full-duplex tool callers we compare against. Both hear each clip's user channel
in real time and receive the clip's tool schemas through their own tool interface; both reuse our
scorer (`run_inhouse_vc._score_generation`, a verbatim copy of `training/eval_offline._score_generation`),
so their numbers are directly comparable with the PersonaPlex rows. Per-clip records land in
`personaplex-finetuning/eval_outputs/inhouse_voicechat/` and `…/inhouse_duopra/`, which
`toolduplex/compare_external.py` then scores against ours (`make toolduplex-compare`).

## VoiceChat (`voicechat/`)

NVIDIA Nemotron VoiceChat NIM on the 996 held-out clips (unseen stratum). Start the NIM container
(default `ws://127.0.0.1:9001/v1/realtime`), then:

```bash
python voicechat/run_inhouse_vc.py --limit 3        # smoke
python voicechat/run_inhouse_vc.py --concurrency 4  # full (996 clips, resumable)
```

Tool schemas go in as structured realtime `tools`; the rest of the system prompt becomes
`instructions` (NVIDIA's tool-prompt template, minus the one rule that made it refuse recent-events
questions). See `voicechat/RUNBOOK.md` for container setup.

## Duopra (`duopra/`)

Duopra on the clips declaring <=8 tools (498; Duopra shows at most 8 tools, fp32 as released). The
tool catalog is fixed at server start and some names collide across clips, so clips are split into
groups and the server is restarted per group (`orchestrate.sh`).

```bash
python duopra/run_inhouse_duopra.py build            # write tool dirs + groups.json
python duopra/run_inhouse_duopra.py run --group 0    #   then one run per group (see orchestrate.sh)
```

Both runners import the clip set and scorer from `voicechat/run_inhouse_vc.py`; keep them side by
side (the Duopra runner adds `voicechat/` to `sys.path`).
