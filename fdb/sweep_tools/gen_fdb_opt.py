"""FDB generation (v1.0 or v1.5) for a PersonaPlex adapter on the OPTIMIZED inference code: the
Baseten personaplex-toolcall copy built by v3_personaplex/server/build_server_opt.sh (prod server +
patches/personaplex-l4-speed.patch), i.e. the `*_opt` models of the v3 bench.

The batched research engine (lora_scale_sweep.py) cannot stand in for this: the speed patch
changes the sampling path (8 depformer steps, system prompts without sampling, one Mimi,
torch.compile, autotuned 8-bit GEMV), and on v3 the opt servers behaved differently, not just
faster. So this builds the model exactly as that copy's moshi.server main() does (adapter merged,
then --quant, LMGen with depformer_steps / constrain_action, compact system prompt, warmup) and
runs each clip as one live session would: reset, step_system_prompts, then one Mimi encode ->
LMGen.step -> Mimi decode per 80 ms frame of user audio.

Kept identical to the batched engine so rows compare: voice (run config eval_voice_prompt,
NATM1.pt), prompts (fdb_sets.py), sampling temperatures (LMGen defaults = the same values), tool
calls detected and recorded in gen.json but never executed (nothing injected, as in
lora_scale_sweep), output trimmed / padded to the input length, written at Mimi's sample rate.
Differs by design: batch 1 and the opt sampling path; per-clip seed = --seed + clip index.

Output: <out>/<subset>/<id>/{output.wav[, clean_output.wav], gen.json, linked inputs}; resumable.
--shard K/N splits the (subset, id) list so several processes (one per GPU) can share a run; both
variants of an id stay in one shard because they share gen.json.

Run with the opt copy's env (the wrapper does this):
  cd v3_personaplex/server/personaplex_srv_opt && . ./env.sh
  CUDA_VISIBLE_DEVICES=1 /home/ubuntu/miniconda3/envs/personaplex/bin/python -u \
      <fdb>/sweep_tools/gen_fdb_opt.py --version v1.5 --run-dir <run> --adapter <pt> --quant int8 \
      --fdb-root <fdb>/data/fdb_dataset/v1.5 --out <out>/fdb/scale_1.00
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_sets import SETS  # noqa: E402


class CallRecorder:
    """Text and action-stream bursts of one clip, recorded like training/eval_batched._ClipRun
    (burst = <|plan|>/<|toolcall_begin|> ... <|action_end|> or 6 pads), nothing executed."""

    def __init__(self, spm):
        self.spm = spm
        self.words, self.calls = [], []
        self.capturing, self.burst, self.apad_run = False, [], 0

    def _finalize(self, ids):
        from moshi.models.action_tokens import ACTION_PAD, TOOLCALL_BEGIN, TOOLCALL_END, decode_action
        ids = [t for t in ids if t != ACTION_PAD]
        if not ids:
            return
        body = ""
        if TOOLCALL_BEGIN in ids:
            s = ids.index(TOOLCALL_BEGIN) + 1
            e = ids.index(TOOLCALL_END) if TOOLCALL_END in ids else len(ids)
            body = self.spm.decode([t for t in ids[s:e] if t < 32000])
        call = {"burst": decode_action(ids, self.spm), "json": body,
                "has_toolcall_begin": TOOLCALL_BEGIN in ids, "valid": False, "function": None,
                "arguments": None, "error": None}
        if body:
            try:
                obj = json.loads(body)
                call.update(valid=True, function=obj.get("function") if isinstance(obj, dict) else None,
                            arguments=obj.get("arguments") if isinstance(obj, dict) else None)
            except Exception as ex:
                call["error"] = f"{type(ex).__name__}: {ex}"
        self.calls.append(call)

    def consume(self, text_tok, action_tok):
        from moshi.models.action_tokens import ACTION_END, ACTION_PAD, PLAN, TOOLCALL_BEGIN
        if text_tok not in (0, 3):
            self.words.append(self.spm.id_to_piece(text_tok).replace("▁", " "))
        if action_tok is None:
            return
        a = action_tok
        if not self.capturing and a in (PLAN, TOOLCALL_BEGIN):
            self.capturing, self.burst, self.apad_run = True, [a], 0
        elif self.capturing:
            self.burst.append(a)
            if a == ACTION_END:
                self._finalize(self.burst)
                self.capturing, self.burst = False, []
            elif a == ACTION_PAD:
                self.apad_run += 1
                if self.apad_run >= 6:
                    self._finalize(self.burst)
                    self.capturing, self.burst = False, []
            else:
                self.apad_run = 0

    def result(self):
        if self.capturing and self.burst:
            self._finalize(self.burst)
            self.capturing, self.burst = False, []
        return {"text": "".join(self.words).strip(), "calls": self.calls,
                "n_toolcall_bursts": sum(c["has_toolcall_begin"] for c in self.calls)}


def list_clips(fdb_root, S, subsets, limit):
    items = []  # (subset, id) -> [(in_name, out_name)]
    for sub in subsets:
        root = os.path.join(fdb_root, sub)
        ids = sorted((d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))), key=int)
        for sid in ids[:limit]:
            v = [(i, o) for i, o in S["variants"] if os.path.exists(os.path.join(root, sid, i))]
            if v:
                items.append((sub, sid, v))
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", choices=sorted(SETS), required=True)
    p.add_argument("--run-dir", required=True, help="training run dir: config.json gives ckpt/mimi/tokenizer/voice")
    p.add_argument("--adapter", required=True)
    p.add_argument("--quant", choices=["none", "int8", "fp8"], default="int8")
    p.add_argument("--fdb-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subsets", nargs="+", default=None)
    p.add_argument("--prompt", default=None, help="one prompt for every subset (default: fdb_sets.py)")
    p.add_argument("--voice", default=None, help="default: run config eval_voice_prompt")
    p.add_argument("--depformer-steps", type=int, default=int(os.environ.get("MOSHI_DEPFORMER_STEPS", "8")))
    p.add_argument("--seed", type=int, default=3000)
    p.add_argument("--shard", default="0/1", help="K/N: this process does (subset, id) items i %% N == K")
    p.add_argument("--limit", type=int, default=None, help="first N ids per subset (smoke test)")
    cli = p.parse_args()
    K, N = (int(x) for x in cli.shard.split("/"))

    import numpy as np
    import sentencepiece
    import sphn
    import torch
    import moshi
    # The opt copy's server.py ends with `with torch.no_grad(): main()` at module level (it is only ever
    # run as a script), so a plain import would start the server. Load it without that last call.
    import re
    import types
    _spath = os.path.join(os.path.dirname(moshi.__file__), "server.py")
    _src = re.sub(r"\nwith torch\.no_grad\(\):\n\s+main\(\)\s*$", "\n", open(_spath).read())
    srv = types.ModuleType("moshi.server")
    srv.__file__, srv.__package__ = _spath, "moshi"
    sys.modules["moshi.server"] = srv
    exec(compile(_src, _spath, "exec"), srv.__dict__)
    from moshi.models import LMGen, loaders
    from moshi.utils.quant import check_quant_support, quantize_lm
    from training.lora import merge_adapter_into_model

    # Must be the optimized copy, not the training checkout's moshi.
    if "MOSHI_DEPFORMER_STEPS" not in open(srv.__file__).read():
        sys.exit(f"moshi at {moshi.__file__} has no speed patch: source the personaplex_srv_opt env.sh")

    S = SETS[cli.version]
    subsets = cli.subsets or S["subsets"]
    with open(os.path.join(cli.run_dir, "config.json")) as f:
        cfg = json.load(f)
    voice = cli.voice or cfg["eval_voice_prompt"]
    quant = None if cli.quant == "none" else cli.quant
    device = torch.device("cuda")
    os.makedirs(cli.out, exist_ok=True)
    meta = {"engine": "personaplex_srv_opt (streaming, batch 1)", "moshi": moshi.__file__,
            "cli": vars(cli), "argv": sys.argv, "voice": voice,
            "prompts": {s: cli.prompt or S["prompt"][s] for s in subsets},
            "torch_compile": not os.environ.get("NO_TORCH_COMPILE"),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(cli.out, f"gen_config.shard{K}of{N}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    items = [it for i, it in enumerate(list_clips(cli.fdb_root, S, subsets, cli.limit)) if i % N == K]
    todo = [it for it in items
            if not all(os.path.exists(os.path.join(cli.out, it[0], it[1], o)) for _, o in it[2])]
    print(f"[opt] shard {K}/{N}: {len(todo)}/{len(items)} ids to generate -> {cli.out}", flush=True)
    if not todo:
        return

    # ---- model, exactly as the opt copy's moshi.server main() builds it ------------------------
    t0 = time.time()
    lm_dtype = torch.bfloat16
    if quant:
        check_quant_support(quant, device, lm_dtype)
    ckpt = torch.load(cli.adapter, map_location="cpu")
    build_device = srv._quant_build_device(str(device), cfg["ckpt"]) if quant else device
    lm = loaders.get_moshi_lm(cfg["ckpt"], device=build_device, dtype=lm_dtype,
                              action_card=ckpt.get("action_card"))
    if ckpt.get("full"):
        sys.exit("full-finetune checkpoints are not handled here")
    n = merge_adapter_into_model(lm, ckpt["adapter"], r=ckpt["lora"]["r"], alpha=ckpt["lora"]["alpha"])
    del ckpt
    if quant:
        quantize_lm(lm, quant, device)
        torch.cuda.empty_cache()
    lm.eval()
    mimi = loaders.get_mimi(cfg["mimi"], device)
    spm = sentencepiece.SentencePieceProcessor(cfg["tokenizer"])
    lm_gen = LMGen(lm, audio_silence_frame_cnt=int(0.5 * mimi.frame_rate), sample_rate=mimi.sample_rate,
                   device=device, frame_rate=mimi.frame_rate, save_voice_prompt_embeddings=False,
                   text_tokenizer=spm,
                   constrain_action=os.environ.get("MOSHI_CONSTRAIN_ACTION", "1") != "0",
                   depformer_steps=cli.depformer_steps)
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    srv.COMPACT_SYSTEM_PROMPT = True  # start_model.sh passes --compact-system-prompt
    frame_size = int(mimi.sample_rate / mimi.frame_rate)
    has_action = bool(getattr(lm, "has_action", False))
    ai = lm.action_index if has_action else None
    with torch.no_grad():  # ServerState.warmup
        for _ in range(4):
            codes = mimi.encode(torch.zeros(1, 1, frame_size, dtype=torch.float32, device=device))
            for c in range(codes.shape[-1]):
                tokens = lm_gen.step(codes[:, :, c:c + 1])
                if tokens is not None:
                    mimi.decode(tokens[:, 1:9])
    torch.cuda.synchronize()
    print(f"[opt] {quant or 'bf16'}, adapter merged into {n} modules, depformer_steps "
          f"{cli.depformer_steps}, has_action {has_action}, compile "
          f"{'on' if meta['torch_compile'] else 'off'}; ready in {time.time() - t0:.0f}s, "
          f"{torch.cuda.memory_allocated() / 1e9:.1f} GB allocated", flush=True)
    if voice.endswith(".pt"):
        lm_gen.load_voice_prompt_embeddings(voice)
    else:
        lm_gen.load_voice_prompt(voice)

    @torch.no_grad()
    def run_clip(in_path, prompt, seed):
        torch.manual_seed(seed)
        lm_gen.text_prompt_tokens = spm.encode(srv.wrap_with_system_tags(prompt)) if prompt else None
        mimi.reset_streaming()
        lm_gen.reset_streaming()
        lm_gen.step_system_prompts(mimi)
        mimi.reset_streaming()
        wav, sr = sphn.read(in_path)
        user = wav[1] if wav.shape[0] >= 2 else wav[0]          # as encode_user_audio
        user = sphn.resample(user[None], src_sample_rate=sr, dst_sample_rate=mimi.sample_rate)[0]
        target = user.shape[-1]
        nf = math.ceil(target / frame_size)
        user = np.pad(user, (0, nf * frame_size - target)).astype(np.float32)
        rec, out, frame_ms = CallRecorder(spm), [], []
        for f in range(nf):
            t = time.perf_counter()
            chunk = torch.from_numpy(user[f * frame_size:(f + 1) * frame_size]).to(device)[None, None]
            codes = mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = lm_gen.step(codes[:, :, c:c + 1])
                if tokens is None:
                    continue
                out.append(mimi.decode(tokens[:, 1:9]).cpu()[0, 0].numpy())
                row = tokens[0, :, 0].tolist()
                rec.consume(row[0], row[ai] if ai is not None else None)
            frame_ms.append((time.perf_counter() - t) * 1000)
        pcm = np.concatenate(out) if out else np.zeros(0, np.float32)
        pcm = pcm[:target] if pcm.shape[-1] >= target else np.pad(pcm, (0, target - pcm.shape[-1]))
        r = rec.result()
        r["frames"] = nf
        r["frames_decoded"] = len(out)
        r["frame_ms_mean"] = round(float(np.mean(frame_ms)), 2)
        r["frame_ms_max"] = round(float(np.max(frame_ms)), 2)
        return pcm.astype(np.float32), r

    t_all, done = time.time(), 0
    order = {(s, i): k for k, (s, i, _) in enumerate(list_clips(cli.fdb_root, S, subsets, cli.limit))}
    for sub, sid, variants in todo:
        src = os.path.join(cli.fdb_root, sub, sid)
        d = os.path.join(cli.out, sub, sid)
        os.makedirs(d, exist_ok=True)
        for fn in S["link_files"]:
            if os.path.exists(os.path.join(src, fn)) and not os.path.lexists(os.path.join(d, fn)):
                os.symlink(os.path.join(src, fn), os.path.join(d, fn))
        gen_path = os.path.join(d, "gen.json")
        gen = json.load(open(gen_path)) if os.path.exists(gen_path) else {}
        for vi, (in_name, out_name) in enumerate(variants):
            if os.path.exists(os.path.join(d, out_name)):
                continue
            t = time.time()
            pcm, r = run_clip(os.path.join(src, in_name), cli.prompt or S["prompt"][sub],
                              cli.seed + 2 * order[(sub, sid)] + vi)
            gen[out_name] = r
            with open(gen_path, "w") as f:
                json.dump(gen, f, indent=1)
            tmp = os.path.join(d, out_name + ".partial.wav")
            sphn.write_wav(tmp, pcm, mimi.sample_rate)
            os.replace(tmp, os.path.join(d, out_name))
            print(f"[opt] {sub}/{sid}/{out_name}: {r['frames']} frames in {time.time() - t:.0f}s "
                  f"(frame mean {r['frame_ms_mean']} ms, max {r['frame_ms_max']} ms), "
                  f"{r['n_toolcall_bursts']} tool-call bursts", flush=True)
        done += 1
        el = time.time() - t_all
        print(f"[opt] shard {K}/{N}: {done}/{len(todo)} ids | eta {el / done * (len(todo) - done) / 60:.0f} min",
              flush=True)
    with open(os.path.join(cli.out, f"DONE_gen_{cli.version}.shard{K}of{N}"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"[opt] shard {K}/{N} done", flush=True)


if __name__ == "__main__":
    main()
