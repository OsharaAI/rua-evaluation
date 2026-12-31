"""Standalone in-house test-set eval of ONE adapter with the batched evaluator that produced the in-training
numbers (``InTrainingEvaluator``: teacher-forced loss + batched free-running generation, per-bucket tables),
optionally on the quantized model, like the server serves it.

  --quant int8|fp8   adapter merged into the bf16 base, LM weights quantized (moshi.utils.quant), exactly as
                     lora_scale_sweep.py --quant and moshi.server --quant build it. The teacher-forced loss pass
                     is skipped (it is defined for the LoRA model, not the merged/quantized one): generation only.
  --optimized        LMGen samples 8 of the 16 depformer steps (moshi.server --optimized). NOTE: this covers the
                     sampling change only; the other serving changes (one Mimi, torch.compile, GEMV kernels,
                     compact prompt handling) are speed, not behaviour, and are not part of this harness.

Output: <out>/eval/step<N>_epoch<E>/{summary.json,...}, <out>/eval_history.json (as in training).

  source env.sh; NO_TORCH_COMPILE=1 PYTHONPATH=$PWD/moshi:$PWD python -m training.eval_inhouse \
      --run-dir runs/toolcalling_v6_final --adapter runs/toolcalling_v6_final/adapter_final.pt \
      --out eval_outputs/inhouse_v6final_int8 --quant int8 --optimized
"""
from __future__ import annotations

import os

os.environ.setdefault("NO_TORCH_COMPILE", "1")

import argparse
import json
import sys
import time
from argparse import Namespace

import torch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="run dir whose config.json built the adapter")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-data", default=None, help="default: the run config's eval_data")
    p.add_argument("--voice-map", default=None, help="override the run config's system_voice_map")
    p.add_argument("--quant", choices=["int8", "fp8"], default=None)
    p.add_argument("--optimized", action="store_true")
    p.add_argument("--no-loss", action="store_true", help="skip the teacher-forced loss pass (implied by --quant)")
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--gen-batch", type=int, default=None)
    cli = p.parse_args(argv)

    from .train import build_model, build_tokenizer, loss_weights_from_args, parse_args as parse_train_args
    from .eval_in_training import InTrainingEvaluator
    from .lora import load_adapter_state_dict, pin_action_pad_embedding
    from . import eval_batched

    base = vars(parse_train_args(["--mode", "toolcall", "--train-data", "unused"]))
    with open(os.path.join(cli.run_dir, "config.json")) as f:
        base.update(json.load(f))
    args = Namespace(**base)
    args.out = cli.out
    args.grad_ckpt = False
    if cli.eval_data:
        args.eval_data = cli.eval_data
    if cli.voice_map:
        args.system_voice_map = cli.voice_map
    if cli.max_clips:
        args.eval_max_clips = cli.max_clips
    if cli.gen_batch:
        args.eval_gen_batch = cli.gen_batch
    args.eval_no_loss = bool(cli.no_loss or cli.quant)
    args.eval_no_generate = False
    os.makedirs(cli.out, exist_ok=True)
    if cli.optimized:
        eval_batched.DEPFORMER_STEPS = 8

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.manual_seed(args.seed)
    t0 = time.time()
    ckpt = torch.load(cli.adapter, map_location="cpu")
    if cli.quant:
        import moshi.models.loaders as loaders
        from moshi.utils.quant import quantize_lm
        from .lora import merge_adapter_into_model
        model = loaders.get_moshi_lm(args.ckpt, action_card=ckpt.get("action_card"), device="cpu", dtype=dtype)
        n = merge_adapter_into_model(model, ckpt["adapter"], r=ckpt["lora"]["r"], alpha=ckpt["lora"]["alpha"])
        pin_action_pad_embedding(model)
        quantize_lm(model, cli.quant, device)
        print(f"[inhouse] {cli.quant}: adapter merged into {n} modules, LM quantized, "
              f"{torch.cuda.memory_allocated() / 1e9:.1f} GB allocated", flush=True)
    else:
        model = build_model(args, device, dtype)
        load_adapter_state_dict(model, ckpt["adapter"], strict=True)
        pin_action_pad_embedding(model)
    model.eval()
    _, mimi, spm = build_tokenizer(args, model, device, user_noise_prob=0.0)
    weights = loss_weights_from_args(args)
    evaluator = InTrainingEvaluator(args, model, mimi, spm, weights, device, use_amp=args.dtype == "bf16")
    print(f"[inhouse] ready in {time.time() - t0:.0f}s: {cli.adapter} quant={cli.quant} optimized={cli.optimized}", flush=True)
    evaluator.run(ckpt.get("step") or 0, ckpt.get("epoch"), adapter=os.path.basename(cli.adapter),
                  adapter_path=cli.adapter)
    with open(os.path.join(cli.out, "DONE"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("[inhouse] done", flush=True)


if __name__ == "__main__":
    main()
