# FDB-v3 (tool use) for PersonaPlex

This runs v3's own pipeline (LiveKit agent, mock tools, `process_single`, the three evaluators) with
PersonaPlex as the realtime model. It uses the same LiveKit plugin and `--client-tools` server
as preprod. Nothing in `personaplex-integration/` is changed; code from there is copied in.

```
lk_client.py ──► local livekit-server ◄── pp_agent.py (v3 mock tools, prod PersonaPlex plugin)
 (run_v3.py: ASR, result json)                    │ ws, --client-tools protocol
                                                  ▼
                                    moshi.server (start_model.sh), one model at a time
```

## Setup (once)

| What | How |
|---|---|
| LiveKit env (agent + client) | `.venv-v3lk/`: livekit-agents 1.8.3 (as prod's plugin), sphn 0.2; lock in `requirements.v3lk.lock.txt` |
| LiveKit server | `bash livekit/fetch_livekit_server.sh` (v1.11.0, as prod), then local-only with `livekit/livekit.yaml` |
| Model server code | `bash server/build_server.sh`: prod `--client-tools` server plus `--quant` from the main checkout, in `server/personaplex_srv/` |
| Optimized server code (`*_opt` models) | `bash server/build_server_opt.sh`: the Baseten `personaplex-toolcall` copy (baseten-models `personaplex` branch), i.e. the same prod server plus `patches/personaplex-l4-speed.patch`, in `server/personaplex_srv_opt/`. `bench_v3.sh` builds it if missing |
| Data | `data/fdb_dataset/v3.0/fdb_v3_data_released/` (100 clips; `bench_v3.sh` unzips it if missing) |

## Run

```bash
# smoke test: one model, 3 clips, no eval
bash bench_v3.sh --models v4_step7832 --toolsets "all12 domain" --limit 3 --stages infer

# everything: 4 models x {all12, domain}, then the evaluators with the local Qwen judge
bash bench_v3.sh --gpu 0
# eval only / API judge (real gpt-4o, comparable with the paper's table)
bash eval_v3.sh --judge api pp_v4_step7832_all12 pp_v4_step7832_domain
```

### Faster: several lanes per GPU, on every free GPU (`bench_v3_multi.py`)

One model streams one clip in real time and uses ~25-30% of an H100, so the clips, not the GPU,
set the pace (~80 s per clip, ~2.2 h per provider). `bench_v3_multi.py` runs the same pipeline as
parallel **lanes**: each lane has its own livekit-server, agent and model server on its own ports,
and the lanes pull providers from one queue.

```bash
python3 bench_v3_multi.py --dry-run          # the plan: lanes per GPU from free memory
python3 bench_v3_multi.py                    # every GPU, all models x {all12, domain}, then eval
python3 bench_v3_multi.py --gpus 0           # GPU 0 only
```

- **Lanes:** each GPU gets min(`--lanes-per-gpu` (2), free GB // `--lane-gb` (26)) lanes, so GPU 0
  alone when GPU 1 is busy, both when both are free. The 12 providers take ~2.2 h x 12 / lanes:
  ~13 h on 2 lanes (GPU 0), ~7 h on 4 (both GPUs), instead of ~27 h. Measured with 3 models on one
  H100: `_opt_int8` frames went from 21 ms (alone) to 45-50 ms average, 66 ms worst, and the
  unoptimized model next to them logged no slow frame. 3 per GPU fits, with less margin.
- **Scheduling:** a lane keeps its model for the next provider of that model. When the queue is
  empty, an idle lane helps the provider with the most clips left: `run_v3.py` locks each clip
  (`/tmp/fdbv3_claims`), so runners on one provider split its clips.
- **Real time:** a shared GPU must keep every frame under 80 ms, or latencies shift. Each provider's
  `slow frame` count (and, for `_opt` models, the max `[timing]` frame wall) goes to
  `logs/lanes/summary.jsonl` and the final table. If it is not ~0, re-run with fewer `--lanes-per-gpu`.
- **Next to a running `bench_v3.sh`:** no need to stop it. The queue is then walked from the last
  model; the two meet in the middle and split that provider by clip. Use `--stages infer` and let
  `bench_v3.sh` run the eval. (A `run_v3.py` started before the clip locks existed is left alone.)
- **Logs:** `logs/lanes/lane<k>/` (livekit, agent, model, run logs per lane).

- **Models** (`models.sh`): v4_step4895, v4_step7832, v4_step7832_int8, v4_step7832_fp8,
  v4_step7832_opt, v4_step7832_opt_int8. `base` is
  defined but not in the default run, since it has no action stream and never calls a tool. Add it
  with `--models base` for a before-fine-tuning reference.
- **Optimized mode** (`*_opt`): the step 7832 adapter served with the Baseten deployment's inference
  code and settings: 8 depformer steps (`MOSHI_DEPFORMER_STEPS`), one Mimi, `torch.compile` on, the
  autotuned 8-bit GEMV, and `[timing]` lines (per-frame ms against the 80 ms budget) in
  `logs/model_<model>.log`. `_opt` is bf16 (Baseten's default), `_opt_int8` the L4 setting. Compare
  them with `v4_step7832` / `v4_step7832_int8`: the only code difference is the speed patch.
- **Providers:** `pp_<model>_<toolset>`.
- **Results:** `result_<provider>.json` and `output_<provider>.wav` go in each clip folder. Reports go to `bench_runs/personaplex_v3/<provider>/`, with the table in `bench_runs/personaplex_v3/compare.md`.
- **Logs:** `logs/` (bench, agent, model server, per-clip client logs, `agent_rooms.jsonl` with the exact prompt per room).

## Toolsets

| Toolset | What the model gets | Prompt frames | Comparable to other providers |
|---|---|---|---|
| `all12` | all 12 v3 tools, as every provider gets | 1,296 (3.0× the longest training prompt; fits the 3,000-frame context) | yes |
| `domain` | the clip's 3 domain tools | 303–398 (in distribution) | no, the task is easier |

The serving path has no system-prompt cap. The 1,000-frame cap (`system_max_frames`) applies only to training.

## Differences from v3's stock agent and client, and why

- **Prompt:** no persona, so the plugin uses the Glaive tool intro. v3's text-LLM instructions were never seen in training. The plugin shortens descriptions to plain first sentences, as in prod. Pydantic `"title"` keys are dropped from the schemas (`drop_titles`), because training schemas had none.
- **Call log:** every call the model made is logged, from the server's call event to the result being sent back. This includes calls with arguments LiveKit rejects (logged `is_error`) and calls never answered. Upstream only logs calls whose arguments validated.
- **Ready gate:** the client streams the clip only after the agent reports the server handshake (`fdb_ready=1`). Upstream streams after a fixed 2 s, which with a 1,300-frame prompt would cut off the start of the question. `CAPTURE_DRIFT_S` in the results shows whether the sequentially written output drifted from wall-clock time.
- **Pacing:** the input is streamed against the clock (upstream runs slightly slower than real time).
- **Room input:** raw audio, with no noise cancellation, no AGC and no AEC warmup, as prod does for PersonaPlex.
- **Recording start:** `lk_client.py` opens the agent-audio stream when the recording starts, not at subscription. A LiveKit `AudioStream` queues every frame from its creation, so with the ready gate (12-90 s) the old order prepended the whole wait to every recording and cut off the agent's replies.
- **Tool latency:** v3's mock APIs `time.sleep()` their simulated latency inside the tool call, which freezes the agent's audio on the event loop. `pp_agent.py` keeps the same delays (same profile and draws) but awaits them before the result is sent back to the model.
- **Judge:** `run_eval.py` counts judge calls that errored or returned unparseable output. The upstream evaluators fall back to exact match on those silently; here the wrapper exits 2 when any happen. The local judge is served as `gpt-4o`, the name the evaluators hardcode.

## Tests (no GPU, no LiveKit server)

```bash
../.venv-v3lk/bin/python -m unittest tests.test_agent        # rooms, prompts, plugin session vs fake server, ready gate
(cd server/personaplex_srv && source env.sh && CUDA_VISIBLE_DEVICES= \
   /home/ubuntu/miniconda3/envs/personaplex/bin/python ../../tests/test_prompt_tokens.py)   # SPM frames, server-side tool parsing, context budget
source ../activate_fdb.sh && CUDA_VISIBLE_DEVICES= python -m unittest tests.test_runner      # run_v3 -> evaluators -> compare on 3 real clips
```

The prod suites also pass against the copies:
- `moshi/tests/test_client_tools.py` on `server/personaplex_srv`: 6/6.
- `voice-agent-livekit/tests/test_personaplex_realtime.py` on `agent/personaplex_rt.py`: 20/23. The 3 that fail import prod's agent wiring modules, which are not copied.

Not covered yet: a live LiveKit room and a real model. That is the `--limit 3` smoke test above.
