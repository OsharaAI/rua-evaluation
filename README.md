# rua-evaluation

The evaluation suite for the PersonaPlex-Tools paper: every harness, baseline runner, scorer,
serving measurement and statistics script used to produce the paper's tables, in one repo, with a
single command per benchmark.

It evaluates a trained **PersonaPlex-Tools** adapter on:

- **ToolDuplex** (our held-out full-duplex tool-calling benchmark; the paper's `\bench`) — 996
  synthetic clips + a 200-clip human-recorded subset.
- **Full-Duplex-Bench v1.0 / v1.5** — turn-taking.
- **Full-Duplex-Bench v3** — live tool calling over a LiveKit session.
- **Spoken BFCL v3** — single/multi/parallel tool calling, scored with BFCL's official AST checker.
- **Serving / efficiency** — per-frame time and GPU memory on L4 and H100.

plus the two open native duplex tool callers we compare against, **VoiceChat** and **Duopra**.

> **Benchmark names are intentional and correct here.** The whole purpose of this repo is to
> evaluate on FDB v3, spoken BFCL and ToolDuplex, so the harnesses keep their benchmark references.

## Layout

```
fdb/                     Full-Duplex-Bench harnesses
  v1_v1.5/               v1.0 + v1.5 scoring evaluators + ASR (our fork of upstream FDB)
  v3/                    upstream FDB v3 harness (mock APIs, pass-rate/tool-call/latency evaluators)
  v3_personaplex/        OUR live-session harness: LiveKit agent, server build, run_v3, bench/eval
  sweep_tools/           batched FDB v1/v1.5 generation + scoring + aggregation
  bench_personaplex.sh   one PersonaPlex model end-to-end on FDB v1.0/v1.5
bfcl/                    spoken BFCL v3: prep_data, run_bfcl (stream+parse), score_bfcl (AST checker)
toolduplex/              ToolDuplex: in-house eval entrypoints + deterministic scorers + paper tables
  training_eval/         eval_inhouse / eval_batched / eval_offline / eval_probe (run via PP_FT)
  inhouse_paper.py       PersonaPlex paper tables from eval_outputs
  compare_external.py    head-to-head vs VoiceChat & Duopra (tab:head_to_head, paired McNemar)
  compare_human.py       human-read subset scoring (tab:head_to_head human block, app:human)
baselines/
  voicechat/             VoiceChat on ToolDuplex (NVIDIA NIM); its scorer is reused by Duopra
  duopra/                Duopra on ToolDuplex (<=8-tool clips)
serving/                 measure_h100.py (frame time + memory), measure_voicechat.py
analysis/                paper statistics: bootstrap CIs, KL call-timing, FDB v3 latency, v1.5 paired
requirements/            environment matrix + pins
Makefile                 single-command reproduction per benchmark
```

## Dependencies (not vendored — reference these on the box)

These harnesses import heavy upstream/sibling code; the repo references it instead of vendoring GBs.

- **`personaplex-finetuning` checkout** (`PP_FT`, default `$PROJECT_ROOT/personaplex-finetuning`)
  — provides the `moshi` package, the `training` package and the base `nvidia/personaplex-7b-v1`
  weights. Every PersonaPlex harness imports from it; `fdb/v3_personaplex/server/build_server*.sh`
  copies the production `--client-tools` server out of it, and `make toolduplex` runs its
  `training.eval_inhouse`.
- **Checkpoint release** — the adapter `.pt` under test. Weights are git-ignored here; obtain them
  from the separate checkpoint release and pass `CKPT=/path/to/adapter_final.pt`.
- **Upstream Full-Duplex-Bench data** — `fdb/data/fdb_dataset/…` (the v3 clip zip is unpacked by
  `bench_v3.sh`). Install under `fdb/data/` or point the harness env vars at it.
- **Spoken BFCL audio** — `voice-tool-bench/data/spoken_bfcl` (consumed by `bfcl/prep_data.py`).
- **VoiceChat NIM** and **Duopra server** — for the baseline runs (`baselines/*/`; see their notes).
- **LiveKit server binary** — `fdb/v3_personaplex/livekit/fetch_livekit_server.sh` (v1.11.0).

Environment matrix and pins: [`requirements/README.md`](requirements/README.md). The harness scripts
expect the sibling checkouts, caches and data under one folder, `PROJECT_ROOT`. The Makefile defaults it to
the parent of this repo; export it (`export PROJECT_ROOT=/path/to/project`) before running a script directly.

## Quick start

```bash
# 1. sibling checkout + its conda env (moshi, training, base weights)
export PROJECT_ROOT=/path/to/project
export PP_FT=$PROJECT_ROOT/personaplex-finetuning
# 2. the adapter under test (from the checkpoint release)
CKPT=$PP_FT/runs/toolcalling_v6_final/adapter_final.pt

make smoke      CKPT=$CKPT        # 3 FDB v3 clips, inference only — fast sanity check
make fdb3       CKPT=$CKPT        # Full-Duplex-Bench v3 (live LiveKit session)
make fdb1       CKPT=$CKPT        # Full-Duplex-Bench v1.0 + v1.5 (turn-taking)
make bfcl       CKPT=$CKPT        # spoken BFCL v3
make toolduplex CKPT=$CKPT        # ToolDuplex, 996 synthetic clips (PersonaPlex rows)
make serving    CKPT=$CKPT        # frame time + GPU memory (int8 by default)
```

`make help` lists every target and override (`GPU=`, `QUANT=int8|fp8`, `JUDGE=local|api`,
`RUN_DIR=`, `PP_FT=`). Baselines and the head-to-head table:

```bash
python baselines/voicechat/run_inhouse_vc.py --concurrency 4     # VoiceChat on ToolDuplex
python baselines/duopra/run_inhouse_duopra.py build              # Duopra tool catalog
python baselines/duopra/run_inhouse_duopra.py run --group 0      #   then per group
make toolduplex-compare                                          # tab:head_to_head + human subset
```

## Paper table → command

| Paper table / number | Benchmark | Command |
|---|---|---|
| Tab. `head_to_head` (main, 996 + human) | ToolDuplex vs VoiceChat/Duopra | `make toolduplex` + the two baselines, then `make toolduplex-compare` |
| Tab. `buckets` (ToolDuplex by bucket) | ToolDuplex | `make toolduplex`, then `toolduplex/inhouse_paper.py` |
| Tab. `bench` (ToolDuplex at a glance) | ToolDuplex | dataset stats; `toolduplex/inhouse_paper.py` |
| Tab. `fdb3_main` (Pass@1, Tool F1, Args) | FDB v3 | `make fdb3` (bf16); `QUANT=int8` / `QUANT=fp8` for the serving rows; `JUDGE=api` for numbers next to the published table |
| Tab. `fdb3_breakdown`, `fdb3_calls` | FDB v3 | `make fdb3`, then `fdb/v3_personaplex/compare_v3.py` + `analysis/v3_latency.py` |
| Tab. `kl_timing`, `kl_buckets` | FDB v3 (ablations) | `make fdb3` per ablation checkpoint, then `analysis/kl_call_timing.py` |
| Tab. `arg_errors` | FDB v3 | `make fdb3`; manual categorisation from the judge verdicts |
| Tab. `bfcl`, `bfcl_full`, `bfcl_seeds` | spoken BFCL v3 | `make bfcl` (bf16); `QUANT=int8`/`fp8` for the served rows; `bfcl/run_full.sh` runs both seeds |
| Tab. `duplex`, `fdb1` (FDB v1.0) | FDB v1.0 | `make fdb1`, then `fdb/sweep_tools/compare_models.py` |
| Tab. `fdb15`, `data_effect` (FDB v1.5) | FDB v1.5 | `make fdb1` (same run), then `analysis/v15_base_vs_trained.py` |
| Tab. `kl_ablation` (anchoring buys/costs) | FDB v1.5 + v3 + ToolDuplex | the three harnesses per ablation checkpoint; `analysis/bootstrap_cis.py` for CIs |
| Tab. `head_ablation` (action head) | FDB v3 + ToolDuplex | `make fdb3` + `make toolduplex` per head variant |
| Tab. `quant` (8-bit quality) | FDB v3 + BFCL + v1.0 | the three harnesses with `QUANT=int8` and `QUANT=fp8` |
| Tab. `efficiency`, `memory_budget`, `frame_breakdown` | serving | `make serving` (PersonaPlex int8/bf16); `serving/measure_voicechat.py` for the VoiceChat row |
| App. `human` (human-read subset) | ToolDuplex human | `toolduplex/compare_human.py` (via `make toolduplex-compare`) |

Pooled CIs and all paired McNemar tests quoted in the captions come from `analysis/` over the
`eval_outputs/` the harnesses write.

## Notes / honesty

- These targets drive **real GPU / LiveKit / NIM runs** and were validated statically here (syntax,
  structure), not re-executed end-to-end in this consolidation.
- Several scripts carry **absolute NFS paths** and expect the research box's layout; `analysis/` and
  the paper-table scorers read specific `eval_outputs/<run-name>/…` directories pinned in the source.
- `make toolduplex` runs the in-house evaluator **from `PP_FT`** (the training package and `moshi`
  live there); `toolduplex/training_eval/` is the consolidated source of record of those entrypoints.

## Licensing

`fdb/LICENSE` is Full-Duplex-Bench's; `fdb/v3/` and `fdb/v1_v1.5/evaluation` are our fork of the
upstream FDB harness. The BFCL AST checker (`bfcl-eval`) and the VoiceChat/Duopra systems are
third-party, obtained separately (see `baselines/` and `requirements/`). Our harnesses, runners,
scorers and analysis scripts are released under Apache 2.0 (see `LICENSE` and `NOTICE`).
