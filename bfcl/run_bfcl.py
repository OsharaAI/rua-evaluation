"""Run a PersonaPlex tool-calling adapter over spoken BFCL v3 and record every tool call it makes.

Each clip runs as one streamed conversation, exactly as the model is served:
  [voice prompt][silence][<system> BFCL tools <system>][silence][spoken question][silent tail]
The user channel is the 24 kHz question (prep_data.py) followed by a silent tail. Agent text, audio
and the action stream are sampled frame by frame. Every call on the action stream is parsed and
recorded. The call then gets a fixed tool result (default {"status": "success"}) injected one token
per frame, as the runtime does, so the model can go on to its next call (parallel categories).
While a result is being injected, the text stream is held at PAD, as in moshi/offline.py.

Serving modes (mirroring moshi.server):
  default            bf16 weights, upstream inference path (16 depformer steps)
  --quant int8|fp8   weight-only 8-bit (moshi.utils.quant.quantize_lm)
  --optimized        agent-only depformer (8 steps), skipped unused sampling, torch.compile,
                     autotuned 8-bit GEMV; the model is built on the GPU when it fits
Neither flag changes how calls are parsed or scored.

Calls are parsed by this file's own strict parser, NOT moshi.utils.tool_exec.ActionToolRunner. The
server runner fuzzy-maps unknown names to its built-in tools (e.g. anything containing "search").
That is right for live serving but would silently rename BFCL functions.

Launch from anywhere (paths are absolute):
  PY=/home/ubuntu/miniconda3/envs/personaplex/bin/python
  $PY run_bfcl.py --adapter <adapter.pt> --out runs/v6_bf16 [--quant int8 --optimized]
                  [--per-category 10 --sample-seed 0] [--categories simple,parallel]
Resumable: clips already in <out>/results.jsonl are skipped.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
FT = PROJECT_ROOT + "/personaplex-finetuning"
sys.path[:0] = [os.path.join(FT, "moshi"), FT]
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HF_SNAP = (PROJECT_ROOT + "/hf_cache/hub/models--nvidia--personaplex-7b-v1/snapshots/"
           "fdaf4090a61cb315c138a1faee287ffd6c716309")
DEFAULT_VOICE = os.path.join(FT, "voices", "serena.wav")   # the FDB v3 harness's PP_VOICE
DEFAULT_RESULT = '{"status": "success"}'


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="LoRA/action adapter .pt (e.g. runs/toolcalling_v6_final/adapter_final.pt)")
    ap.add_argument("--out", required=True, help="output dir (results.jsonl, run_meta.json, run.log)")
    ap.add_argument("--manifest", default=os.path.join(HERE, "data", "manifest.jsonl"))
    ap.add_argument("--quant", choices=["int8", "fp8"], default=None)
    ap.add_argument("--optimized", action="store_true")
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--categories", default="", help="comma list; default all five")
    ap.add_argument("--per-category", type=int, default=0, help="random sample of N clips per category (0 = all)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma list of BFCL ids (overrides sampling)")
    ap.add_argument("--seed", type=int, default=42424242, help="sampling seed, reset per clip")
    ap.add_argument("--tool-result", default=DEFAULT_RESULT, help="result injected after every call")
    ap.add_argument("--max-tail", type=float, default=40.0, help="max seconds run after the question ends")
    ap.add_argument("--idle-stop", type=float, default=10.0,
                    help="after >=1 call: stop this long after the last action-stream activity")
    ap.add_argument("--nocall-stop", type=float, default=15.0,
                    help="no call yet: stop this long after the question ends")
    ap.add_argument("--save-audio", action="store_true", help="also decode and save the agent's speech")
    return ap.parse_args()


ARGS = parse_args()
if not ARGS.optimized:
    os.environ.setdefault("NO_TORCH_COMPILE", "1")   # the bf16 FDB/server path ran with it set

import numpy as np  # noqa: E402
import sentencepiece  # noqa: E402
import sphn  # noqa: E402
import torch  # noqa: E402

from moshi.models import loaders  # noqa: E402
from moshi.models.lm import LMGen  # noqa: E402
from moshi.models.action_tokens import (  # noqa: E402
    ACTION_END, ACTION_PAD, PLAN, TEXT_CARD, TOOLCALL_BEGIN, TOOLCALL_END, TOOL_RESULT_BEGIN,
    TOOL_RESULT_END, encode_result)
from moshi.utils.compile import enable_inference_compile  # noqa: E402
from moshi.utils.quant import check_quant_support, quantize_lm  # noqa: E402
from training.lora import merge_adapter_into_model, resolve_adapter_path  # noqa: E402
from training.system_prefix import compact  # noqa: E402

TEXT_PAD = 3
TEXT_CONTROL = {0: "EPAD", 1: "BOS", 2: "EOS", 3: "PAD"}
OPT_DEPFORMER_STEPS = 8   # moshi.server OPTIMIZED_DEPFORMER_STEPS


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(ARGS.out, "run.log"), "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------- model loading
def load(args):
    device = torch.device("cuda")
    if args.quant:
        check_quant_support(args.quant, device, args.optimized)
    if args.optimized:
        enable_inference_compile()
    mimi_w = os.path.join(HF_SNAP, "tokenizer-e351c8d8-checkpoint125.safetensors")
    moshi_w = os.path.join(HF_SNAP, "model.safetensors")
    sp = sentencepiece.SentencePieceProcessor(os.path.join(HF_SNAP, "tokenizer_spm_32k_3.model"))
    mimi = loaders.get_mimi(mimi_w, device)

    ckpt = torch.load(resolve_adapter_path(args.adapter), map_location="cpu")
    build = device
    if args.quant:   # as moshi.server: on the GPU when the bf16 copy fits (optimized), else CPU
        if args.optimized:
            need = os.path.getsize(moshi_w) * 1.15 + 2 * 1024 ** 3
            build = device if torch.cuda.mem_get_info(0)[0] >= need else "cpu"
        else:
            build = "cpu"
    lm = loaders.get_moshi_lm(moshi_w, device=build, action_card=ckpt.get("action_card"))
    lora = ckpt["lora"]
    n = merge_adapter_into_model(lm, ckpt["adapter"], r=lora["r"], alpha=lora["alpha"])
    log(f"merged adapter step={ckpt.get('step')} r={lora['r']} into {n} modules (built on {build})")
    meta = {"adapter_step": ckpt.get("step"), "action_card": ckpt.get("action_card")}
    del ckpt
    if args.quant:
        quantize_lm(lm, args.quant, device, autotune=args.optimized)
        torch.cuda.empty_cache()
    lm.eval()
    assert getattr(lm, "has_action", False), "adapter has no action stream"
    gen = LMGen(lm, audio_silence_frame_cnt=int(0.5 * mimi.frame_rate), sample_rate=mimi.sample_rate,
                device=device, frame_rate=mimi.frame_rate, text_tokenizer=sp,
                constrain_action=os.environ.get("MOSHI_CONSTRAIN_ACTION", "1") != "0",
                depformer_steps=OPT_DEPFORMER_STEPS if args.optimized else None,
                skip_unused_sampling=args.optimized)
    mimi.streaming_forever(1)
    gen.streaming_forever(1)
    return device, sp, mimi, lm, gen, meta


# ------------------------------------------------------------------------------- action parsing
class CallParser:
    """Strict reader of the trained burst  <|plan|> plan <|toolcall_begin|> {json} <|toolcall_end|>.
    A call is emitted at <|toolcall_end|> (or <|action_end|>) when the JSON body parses to
    {"function": str, "arguments": dict}. Anything else is kept as an invalid burst."""

    def __init__(self, sp):
        self.sp = sp
        self.plan, self.body, self.mode = [], [], None

    def feed(self, tok: int):
        if tok == PLAN:
            self.plan, self.body, self.mode = [], [], "plan"
            return None
        if tok == TOOLCALL_BEGIN:
            self.body, self.mode = [], "json"
            return None
        if tok in (TOOLCALL_END, ACTION_END):
            out = self._close() if self.body else None
            self.plan, self.body, self.mode = [], [], None
            return out
        if tok < TEXT_CARD and self.mode is not None:
            (self.plan if self.mode == "plan" else self.body).append(tok)
        return None

    def _close(self):
        raw = self.sp.decode(self.body)
        rec = {"plan": self.sp.decode(self.plan).strip(), "raw": raw}
        try:
            obj = json.loads(raw)
            fn, a = obj.get("function"), obj.get("arguments", {})
            if isinstance(fn, str) and fn and isinstance(a, dict):
                rec.update(valid=True, name=fn, arguments=a)
                return rec
            rec.update(valid=False, error="missing function/arguments")
        except Exception as e:   # noqa: BLE001
            rec.update(valid=False, error=f"{type(e).__name__}: {e}")
        return rec

    def pending_body(self):
        return self.sp.decode(self.body) if self.body else ""


# ---------------------------------------------------------------------------------------- per clip
def run_clip(row, device, sp, mimi, lm, gen, result_tokens, timing):
    fr = mimi.frame_rate
    torch.manual_seed(ARGS.seed)
    np.random.seed(ARGS.seed % 2**32)
    random.seed(ARGS.seed)
    if gen.voice_prompt != ARGS.voice:
        if ARGS.voice.endswith(".pt"):
            gen.load_voice_prompt_embeddings(ARGS.voice)
        else:
            gen.load_voice_prompt(ARGS.voice)
    prompt = f"<system> {compact(row['system_prompt'])} <system>"
    gen.text_prompt_tokens = sp.encode(prompt)
    mimi.reset_streaming()
    gen.reset_streaming()
    t0 = time.time()
    gen.step_system_prompts(mimi)
    mimi.reset_streaming()
    t_prompt = time.time() - t0

    audio, _ = sphn.read(row["wav"], sample_rate=mimi.sample_rate)
    audio = audio[:1]                                            # (1, T) mono
    fs = int(mimi.sample_rate / fr)
    q_frames = -(-audio.shape[-1] // fs)
    tail_frames = int(ARGS.max_tail * fr)
    total = q_frames + tail_frames
    pcm = np.zeros((1, total * fs), dtype=np.float32)
    pcm[:, : audio.shape[-1]] = audio
    pcm_t = torch.from_numpy(pcm).to(device)

    parser = CallParser(sp)
    inject: deque = deque()
    holding = False
    calls, invalid, text, frame_log = [], [], [], []
    last_activity = None
    out_pcm = []
    stop_reason = "max_tail"
    frame = 0
    for frame in range(total):
        chunk = pcm_t[:, frame * fs:(frame + 1) * fs].view(1, 1, fs)
        if timing is not None:
            torch.cuda.synchronize()
            ts = time.perf_counter()
        codes = mimi.encode(chunk)
        forced = inject.popleft() if inject else None
        f_act = torch.tensor([forced], device=device, dtype=torch.long) if forced is not None else None
        f_txt = torch.tensor([TEXT_PAD], device=device, dtype=torch.long) if holding else None
        tokens = gen.step(codes, text_token=f_txt, action_token=f_act)
        if tokens is None:
            continue
        if ARGS.save_audio:
            out_pcm.append(mimi.decode(tokens[:, 1:9]).detach().cpu().numpy()[0, 0])
        t_tok = int(tokens[0, 0, 0].item())
        a_tok = int(tokens[0, lm.action_index, 0].item())
        if timing is not None:
            timing.append((time.perf_counter() - ts) * 1000)   # includes the .item() syncs
        text.append(TEXT_CONTROL.get(t_tok) or sp.id_to_piece(t_tok).replace("▁", " "))
        if forced == TOOL_RESULT_END:
            holding = False
        if forced is None:
            if a_tok != ACTION_PAD:
                last_activity = frame
                frame_log.append((frame, a_tok))
            rec = parser.feed(a_tok)
            if rec is not None:
                rec["frame"] = frame
                rec["t_after_question"] = round((frame - q_frames) / fr, 2)
                if rec["valid"]:
                    calls.append(rec)
                    inject.extend(result_tokens)
                    holding = True
                else:
                    invalid.append(rec)
        else:
            last_activity = frame
        # stopping rules (only once the question has been fully streamed, nothing in flight)
        if frame >= q_frames and not inject and parser.mode is None:
            since_q = (frame - q_frames) / fr
            if calls or invalid:
                if last_activity is not None and (frame - last_activity) / fr >= ARGS.idle_stop:
                    stop_reason = "idle_after_call"
                    break
            elif since_q >= ARGS.nocall_stop and (last_activity is None or
                                                  (frame - last_activity) / fr >= ARGS.idle_stop):
                stop_reason = "no_call"
                break
    pend = parser.pending_body()
    if pend:
        invalid.append({"valid": False, "raw": pend, "error": "unterminated burst at stop"})
    answer = "".join(t for t in text if t not in TEXT_CONTROL.values()).strip()
    if ARGS.save_audio and out_pcm:
        os.makedirs(os.path.join(ARGS.out, "audio"), exist_ok=True)
        sphn.write_wav(os.path.join(ARGS.out, "audio", f"{row['id']}.wav"),
                       np.concatenate(out_pcm), mimi.sample_rate)
    return {
        "id": row["id"], "category": row["category"],
        "calls": [{k: c[k] for k in ("name", "arguments", "plan", "raw", "frame", "t_after_question")}
                  for c in calls],
        "invalid_bursts": invalid,
        "answer": answer,
        "prompt_tokens": len(gen.text_prompt_tokens),
        "question_sec": round(audio.shape[-1] / mimi.sample_rate, 2),
        "frames_run": frame + 1, "stop_reason": stop_reason,
        "prompt_load_sec": round(t_prompt, 2), "wall_sec": round(time.time() - t0, 2),
    }


def select_rows(rows):
    if ARGS.ids:
        want = set(ARGS.ids.split(","))
        return [r for r in rows if r["id"] in want]
    cats = [c for c in ARGS.categories.split(",") if c] or None
    if cats:
        rows = [r for r in rows if r["category"] in cats]
    if ARGS.per_category:
        rng = random.Random(ARGS.sample_seed)
        by = {}
        for r in rows:
            by.setdefault(r["category"], []).append(r)
        rows = [r for c in by for r in rng.sample(by[c], min(ARGS.per_category, len(by[c])))]
    return rows


def main():
    os.makedirs(ARGS.out, exist_ok=True)
    rows = select_rows([json.loads(line) for line in open(ARGS.manifest)])
    res_path = os.path.join(ARGS.out, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        done = {json.loads(line)["id"] for line in open(res_path)}
    todo = [r for r in rows if r["id"] not in done]
    log(f"{len(rows)} clips selected, {len(done)} already done, {len(todo)} to run; "
        f"quant={ARGS.quant or 'bf16'} optimized={ARGS.optimized}")
    if not todo:
        return
    t_load = time.time()
    torch.cuda.reset_peak_memory_stats()
    device, sp, mimi, lm, gen, meta = load(ARGS)
    load_peak = torch.cuda.max_memory_allocated() / 2**30
    log(f"model ready in {time.time() - t_load:.0f}s; peak GPU mem during load {load_peak:.2f} GiB "
        f"(includes the bf16 build before quantizing)")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()   # from here on: the serving footprint
    result_tokens = encode_result(ARGS.tool_result, sp)
    timing: list[float] = []
    with torch.no_grad():
        for i, row in enumerate(todo, 1):
            rec = run_clip(row, device, sp, mimi, lm, gen, result_tokens, timing)
            with open(res_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            calls = "; ".join(f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})" for c in rec["calls"])
            log(f"[{i}/{len(todo)}] {rec['id']}: {len(rec['calls'])} call(s), {len(rec['invalid_bursts'])} invalid, "
                f"{rec['stop_reason']}, {rec['wall_sec']}s | {calls[:300]}")
    t = np.array(timing) if timing else np.array([np.nan])
    run_meta = {
        "adapter": os.path.abspath(ARGS.adapter), **meta,
        "quant": ARGS.quant or "bf16", "optimized": ARGS.optimized, "voice": ARGS.voice,
        "tool_result": ARGS.tool_result, "seed": ARGS.seed,
        "stops": {"max_tail": ARGS.max_tail, "idle_stop": ARGS.idle_stop, "nocall_stop": ARGS.nocall_stop},
        "selection": {"categories": ARGS.categories, "per_category": ARGS.per_category,
                      "sample_seed": ARGS.sample_seed, "ids": ARGS.ids},
        "n_clips_this_session": len(todo),
        "frame_ms": {"mean": float(np.nanmean(t)), "p50": float(np.nanpercentile(t, 50)),
                     "p95": float(np.nanpercentile(t, 95)), "n": int(len(timing))},
        "peak_gpu_mem_gib_load": round(load_peak, 2),
        "peak_gpu_mem_gib_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_gpu_mem_gib_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "peak_gpu_mem_note": "allocated/reserved = after load (serving footprint, torch allocator only)",
        "gpu": torch.cuda.get_device_name(0),
    }
    with open(os.path.join(ARGS.out, "run_meta.json"), "w") as f:
        json.dump(run_meta, f, indent=2)
    log(f"done. frame ms mean {run_meta['frame_ms']['mean']:.1f} p95 {run_meta['frame_ms']['p95']:.1f}; "
        f"peak mem {run_meta['peak_gpu_mem_gib_reserved']} GiB reserved")


if __name__ == "__main__":
    main()
