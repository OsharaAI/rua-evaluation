# Spoken BFCL v3 eval for PersonaPlex tool-calling adapters

Runs a PersonaPlex adapter (e.g. `personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt`)
on spoken BFCL v3 and scores it with BFCL's official AST checker. It covers bf16 and the served
8-bit + optimized path. Everything for this eval lives in this folder; the finetuning repo is only
imported, never modified.

| File | Env | What it does |
|---|---|---|
| `prep_data.py` | `domni` conda env | Converts the 5 spoken BFCL v3 splits (`voice-tool-bench/data/spoken_bfcl`, 16 kHz) to **24 kHz** WAVs (soxr VHQ) plus `data/manifest.jsonl`, with each record's tools rendered into the system prompt in the v6 training layout |
| `run_bfcl.py` | `personaplex` conda env | Streams each clip through the model (`--quant int8\|fp8`, `--optimized` as in `moshi.server`), parses every call on the action stream and writes `runs/<name>/results.jsonl` plus `run_meta.json` (frame ms, peak GPU memory). Resumable |
| `score_bfcl.py` | `.venv-score` (bfcl-eval, `--no-deps`) | Official `ast_checker` per clip; writes `runs/<name>/scores.json` and prints a table |

Data: simple 400, multiple 200, parallel 200, parallel_multiple 200, irrelevance 240 (1,240 clips).

## Commands

```bash
cd $PROJECT_ROOT/bfcl-personaplex-eval
PY=/home/ubuntu/miniconda3/envs/personaplex/bin/python
AD=$PROJECT_ROOT/personaplex-finetuning/runs/toolcalling_v6_final/adapter_final.pt

/home/ubuntu/miniconda3/envs/domni/bin/python prep_data.py          # once

# smoke (6 random clips per category)
$PY run_bfcl.py --adapter $AD --out runs/smoke_v6_bf16      --per-category 6
$PY run_bfcl.py --adapter $AD --out runs/smoke_v6_int8_opt  --per-category 6 --quant int8 --optimized

# full
$PY run_bfcl.py --adapter $AD --out runs/v6_bf16
$PY run_bfcl.py --adapter $AD --out runs/v6_int8_opt --quant int8 --optimized

.venv-score/bin/python score_bfcl.py runs/v6_bf16 runs/v6_int8_opt
```

## Protocol (state these in the paper)

- **Conversation layout:** `[voice prompt][0.5 s silence][<system> tools <system>][0.5 s silence][question][silent tail]`.
  - The system prompt is whitespace-compacted, as served with `--compact-system-prompt`.
  - The voice is `serena.wav`, the same as the FDB v3 harness.
  - Sampling uses the `LMGen` defaults (text 0.7/25, audio 0.8/250, action 0.3/50), seed 42424242, reset per clip.
  - Action logits use the grammar constraint, as served.
- **Tool prompt:** the glaive intro, then each tool's JSON. BFCL types are normalised by the datagen's `normalize_schema` (dict→object, float→number). Names are verbatim.
- **Tool results:** BFCL tools aren't executable, so every call gets `{"status": "success"}` injected one token per frame (`--tool-result` to change). That lets the model continue to its next call in the parallel categories. The text stream is held at PAD during injection, as in `moshi/offline.py`.
- **Parsing:** strict. A call is `<|toolcall_begin|> {"function": ..., "arguments": {...}} <|toolcall_end|>` with valid JSON. The server's fuzzy tool-name normalisation is deliberately **not** used. Unparseable bursts are logged as `invalid_bursts`.
- **When a clip stops:** 10 s after the last action-stream activity once a call was made, or 15 s after the question ends when no call was made, or at a 40 s cap after the question.
- **Scoring:** the official BFCL AST checker with the record's category; irrelevance passes when there is no valid call. AST average = unweighted mean of the four AST categories.
