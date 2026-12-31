# ToolDuplex (the paper's `\bench`)

Our held-out full-duplex tool-calling benchmark: 996 audited synthetic clips (held-out stratum) and
a 200-clip human-recorded subset. Scoring is deterministic (call/no-call decision, first-function,
exact-argument) and needs no LLM judge.

## Running PersonaPlex on it

`training_eval/` holds the in-house eval entrypoints as the consolidated source of record. They are
a Python package inside `personaplex-finetuning/training/` (relative imports, `moshi`), so they run
**from that checkout**, not standalone. `make toolduplex` does exactly this:

```bash
cd $PP_FT && source env.sh
NO_TORCH_COMPILE=1 PYTHONPATH=$PWD/moshi:$PWD python -m training.eval_inhouse \
    --run-dir runs/toolcalling_v6_final --adapter runs/toolcalling_v6_final/adapter_final.pt \
    --out eval_outputs/toolduplex_custom [--quant int8|fp8 --optimized]
```

- `eval_inhouse.py` — standalone one-adapter eval with the batched evaluator that produced the
  in-training numbers (teacher-forced loss + batched free-running generation + per-bucket tables);
  `--quant` serves the merged, quantized model as `moshi.server --quant` does.
- `eval_batched.py` — the batched `LMGen` generation it uses.
- `eval_offline.py` — the core scorer, including `_score_generation` (reused verbatim by the
  VoiceChat and Duopra runners so every system is scored identically).
- `eval_probe.py` — single-clip probe primitives the batched path mirrors.

Output: `<out>/eval/step<N>_epoch<E>/buckets/ALL_data.json` (per-clip records the scorers read).

## Paper tables

- `inhouse_paper.py` — the PersonaPlex paper rows (`tab:bench`, `tab:buckets`) from the
  `eval_outputs/<run>/eval/*/buckets/ALL_data.json` of each model it names.
- `compare_external.py` — head-to-head vs VoiceChat & Duopra, ALL (996) and LE8 (<=8 tools),
  paired McNemar vs ours (`tab:head_to_head`, upper two blocks). Needs the baseline `eval_outputs`.
- `compare_human.py` — the 200-clip human-read subset plus the synthetic control on the same ids
  (`tab:head_to_head` human block, `app:human`).
- `assemble_subset.py` — assembles the human-read subset clips (trim, loudness-match, place).

These scorers read from `personaplex-finetuning/eval_outputs/…` with absolute NFS paths.
