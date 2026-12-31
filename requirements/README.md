# Environments

Each benchmark runs in its own environment; there is no single pinned set that covers all of them
(the model servers, the LiveKit stack and the BFCL AST checker have conflicting deps). The matrix
below records what each harness needs. Exact pins we used are in the `*.lock.txt` / `*.txt` files
noted in the last column.

| Env | Used by | Key packages | Pins |
|---|---|---|---|
| `personaplex` conda env | FDB v3 model server, BFCL `run_bfcl.py`, ToolDuplex `eval_inhouse.py`, serving `measure_h100.py` | torch (CUDA 12.x) + the `moshi` package from `personaplex-finetuning` (editable), its base-model loaders, `moshi.utils.quant` for int8/fp8 | provided by the `personaplex-finetuning` checkout; build its env first |
| FDB scoring env (`fdb`) | `sweep_tools/score_sweep.py`, FDB v1/v1.5 evaluators, ASR, judge client | parakeet/NeMo ASR, UTMOSv2, openai client, numpy/scipy | `../fdb/requirements.lock.txt` |
| FDB v3 LiveKit env (`v3lk`) | `fdb/v3_personaplex/agent/*.py`, `lk_client.py` | `livekit-agents==1.8.3` (as production's plugin), `sphn==0.2` | `fdb/v3_personaplex/requirements.v3lk.lock.txt` |
| BFCL scorer venv (`.venv-score`) | `bfcl/score_bfcl.py` | `bfcl-eval==2026.3.23` (official AST checker), installed `--no-deps` | `bfcl-score.txt` |
| `domni` conda env | `bfcl/prep_data.py` (resampling) | `datasets`, `soundfile`, `soxr` | — |
| Local judge venv (`.venv-vllmserve`) | the local Qwen3.5-27B-FP8 judge for FDB v1.5/v3 behaviour scoring | `vllm`, `ninja` | — |

## CUDA / torch

The model servers and `measure_h100.py` build the model exactly as `moshi.server` does, so use the
torch/CUDA the `personaplex` env pins. int8/fp8 weights go through `moshi.utils.quant`
(`--quant`), identical to how `moshi.server --quant` serves them. H100 or L4 (serving table) GPUs
were used; any Ampere+/Hopper GPU with >=24 GB works for bf16 and >=16 GB for int8.

## LiveKit server binary (FDB v3)

`fdb/v3_personaplex/livekit/fetch_livekit_server.sh` downloads `livekit-server` v1.11.0 (matches
production). It is git-ignored; fetch it once before `make fdb3`.

## External systems / data not vendored here (see top-level README "Dependencies")

- `personaplex-finetuning` checkout — the `moshi` package, the `training` package and the base
  `nvidia/personaplex-7b-v1` weights; every PersonaPlex harness imports from it.
- Upstream **Full-Duplex-Bench** data (`data/fdb_dataset/…`, including the v3 clip zip).
- **Spoken BFCL** audio (`voice-tool-bench/data/spoken_bfcl`) consumed by `bfcl/prep_data.py`.
- The **VoiceChat** NIM container (`baselines/voicechat`) and the **Duopra** server
  (`baselines/duopra`) for the baseline runs.
