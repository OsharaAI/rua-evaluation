"""FDB generation (v1.0 or v1.5) for one PersonaPlex model with the batched research engine:
personaplex-finetuning/training/lora_scale_sweep.py, the engine every bench_runs/personaplex row
was generated with (same sampling, voice NATM1.pt, seeds and frame alignment). Only what is
generated differs: the subsets, inputs, linked files and per-subset prompts come from fdb_sets.py,
so v1.0 runs the same way v1.5 did.

Models:
  --adapter X                 bf16 backbone + LoRA adapter at scale 1.0 (as trained)
  --adapter X --quant int8    adapter merged, LM quantized like moshi.server --quant
                              (needs personaplex-quant's moshi first on PYTHONPATH)
  --base                      plain PersonaPlex (reference row)

Output: <out>/<subset>/<id>/{output.wav, gen.json, linked inputs/annotations}; resumable (clips
with an output are skipped). A CUDA OOM is not retried in-process (streaming / CUDA-graph state
would be left batch-shaped); the wrapper relaunches with a smaller --fdb-batch.

Run from personaplex-finetuning with its env (wrappers do this):
  cd personaplex-finetuning && source env.sh && conda activate personaplex
  NO_TORCH_COMPILE=1 PYTHONPATH=$PWD:$PYTHONPATH python -u <fdb>/sweep_tools/gen_fdb_batched.py \
      --version v1.0 --run-dir runs/toolcalling_v5 --adapter runs/toolcalling_v5/keep/adapter_epoch02_step2934.pt \
      --fdb-root <fdb>/data/fdb_dataset/v1.0 --out <fdb>/bench_runs/personaplex_v1.0/v5_step2934
"""
from __future__ import annotations

import os

os.environ.setdefault("NO_TORCH_COMPILE", "1")

import argparse
import json
import sys
import time
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_sets import SETS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", choices=sorted(SETS), required=True)
    p.add_argument("--run-dir", required=True, help="training run dir with config.json")
    p.add_argument("--adapter", default=None)
    p.add_argument("--base", action="store_true")
    p.add_argument("--quant", choices=["int8", "fp8"], default=None)
    p.add_argument("--fdb-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subsets", nargs="+", default=None)
    p.add_argument("--prompt", default=None, help="one prompt for every subset (default: fdb_sets.py)")
    p.add_argument("--fdb-batch", type=int, default=16)
    p.add_argument("--fdb-seed", type=int, default=3000)
    p.add_argument("--limit", type=int, default=None, help="first N ids per subset (smoke test)")
    cli = p.parse_args()
    if cli.base == bool(cli.adapter):
        p.error("exactly one of --base / --adapter")
    if cli.base and cli.quant:
        p.error("--quant needs --adapter")

    import torch
    import sentencepiece
    import moshi.models.loaders as loaders
    from training import lora_scale_sweep as lss
    from training.lora import load_adapter_state_dict, merge_adapter_into_model, pin_action_pad_embedding

    S = SETS[cli.version]
    subsets = cli.subsets or S["subsets"]
    with open(os.path.join(cli.run_dir, "config.json")) as f:
        args = Namespace(**json.load(f))
    args.grad_ckpt = False
    os.makedirs(cli.out, exist_ok=True)
    with open(os.path.join(cli.out, "gen_config.json"), "w") as f:
        json.dump({"engine": "lora_scale_sweep (batched)", "cli": vars(cli), "argv": sys.argv,
                   "voice": args.eval_voice_prompt,
                   "prompts": {s: cli.prompt or S["prompt"][s] for s in subsets},
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    t0 = time.time()
    if cli.base:
        model = loaders.get_moshi_lm(args.ckpt, action_card=None, device=device, dtype=dtype)
        desc = "plain PersonaPlex"
    elif cli.quant:
        # As lora_scale_sweep --quant / moshi.server --quant: bf16 on CPU -> merge -> 8-bit on GPU.
        from moshi.utils.quant import quantize_lm
        ckpt = torch.load(cli.adapter, map_location="cpu")
        model = loaders.get_moshi_lm(args.ckpt, action_card=ckpt.get("action_card"), device="cpu",
                                     dtype=dtype)
        n = merge_adapter_into_model(model, ckpt["adapter"], r=ckpt["lora"]["r"],
                                     alpha=ckpt["lora"]["alpha"])
        pin_action_pad_embedding(model)
        del ckpt
        quantize_lm(model, cli.quant, device)
        desc = f"{cli.quant}, adapter merged into {n} modules"
    else:
        from training.train import build_model
        model = build_model(args, device, dtype)
        ckpt = torch.load(cli.adapter, map_location="cpu")
        load_adapter_state_dict(model, ckpt["adapter"], strict=True)
        pin_action_pad_embedding(model)
        del ckpt
        n = lss.set_lora_scale(model, 1.0)
        desc = f"bf16 + LoRA at scale 1.0 on {n} modules"
    model.eval()
    mimi = loaders.get_mimi(args.mimi, device=device)
    mimi.eval()
    spm = sentencepiece.SentencePieceProcessor(args.tokenizer)
    print(f"[gen] {desc}; loaded in {time.time() - t0:.0f}s "
          f"({cli.adapter or args.ckpt}); {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated",
          flush=True)

    # lora_scale_sweep reads these module globals at call time.
    lss.FDB_VARIANTS = S["variants"]
    lss.LINK_FILES = S["link_files"]
    clips = []
    for sub in subsets:
        lss.FDB_SUBSETS = [sub]
        clips += lss.load_fdb_clips(cli.fdb_root, mimi, spm, cli.prompt or S["prompt"][sub], cli.limit)
    # One pass over every subset: clips carry their own prompt tokens, and run_fdb batches by length.
    lss.run_fdb(model, mimi, spm, clips, args.eval_voice_prompt, device, cli.out, cli.fdb_batch,
                cli.fdb_seed, use_cuda_graphs=not args.eval_no_cuda_graph)
    missing = [c for c in clips if not os.path.exists(os.path.join(cli.out, c["subset"], c["id"], c["out_name"]))]
    if missing:
        sys.exit(f"[gen] {len(missing)} outputs missing after the run")
    with open(os.path.join(cli.out, f"DONE_gen_{cli.version}"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"[gen] done: {len(clips)} outputs in {cli.out}", flush=True)


if __name__ == "__main__":
    main()
