#!/usr/bin/env python3
"""H100 serving measurements for the paper (one process per setting, run from a server copy's PYTHONPATH).

Builds the model exactly as that copy's moshi/server.py main() does (same loaders, adapter merge, quantize_lm,
ServerState), then streams real user audio (FDB v3 recordings, concatenated) through the server's per-frame work
as fast as possible: Mimi encode (both codecs if the copy has two), LMGen.step, Mimi decode + copy to host.
Frame times are wall times per 80 ms frame (the .cpu() of the decoded audio synchronises), like the server's.
Peak = whole-process GPU memory (nvidia-smi per-PID, sampled every 0.2 s), as in tab:efficiency.
Also reports the GPU bytes of each model component (parameters + buffers) for tab:memory_budget.

  PYTHONPATH=<copy>/moshi:<copy> python measure_h100.py --tag ref_bf16 --frames 7500
  ... --tag tools_int8 --adapter <adapter_final.pt> --quant int8 --frames 3000
"""
import argparse, glob, inspect, json, os, subprocess, threading, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter", default=None)
ap.add_argument("--quant", default=None)
ap.add_argument("--frames", type=int, default=7500)          # 7500 x 80 ms = 10 min of audio
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
ap.add_argument("--voice", default=PROJECT_ROOT + "/personaplex-finetuning/voices/serena.wav")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
a = ap.parse_args()

PID = os.getpid(); peak = {"mib": 0}; stop = threading.Event()


def sampler():
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.strip().splitlines():
                p, m = [x.strip() for x in line.split(",")]
                if int(p) == PID:
                    peak["mib"] = max(peak["mib"], int(m))
        except Exception:
            pass
        time.sleep(0.2)


threading.Thread(target=sampler, daemon=True).start()

import sentencepiece, sphn                                    # noqa: E402
from huggingface_hub import hf_hub_download                   # noqa: E402
from moshi.models import loaders                              # noqa: E402
import importlib.util, sys, moshi                             # noqa: E402


def _load_server():
    # server.py ends with a bare `with torch.no_grad(): main()` (no __main__ guard), so a plain import
    # starts the web server and its argparse rejects our flags. Load the module without that call.
    path = os.path.join(os.path.dirname(moshi.__file__), "server.py")
    src = open(path).read().rstrip()
    tail = "with torch.no_grad():\n    main()"
    assert src.endswith(tail), f"unexpected end of {path}"
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("moshi.server", loader=None, origin=path))
    mod.__file__, mod.__package__ = path, "moshi"
    sys.modules["moshi.server"] = mod
    exec(compile(src[:-len(tail)], path, "exec"), mod.__dict__)
    return mod


srv = _load_server()

dev = "cuda"
mimi_w = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
mimi = loaders.get_mimi(mimi_w, dev)
params = inspect.signature(srv.ServerState.__init__).parameters
other = loaders.get_mimi(mimi_w, dev) if "other_mimi" in params else None
tok = sentencepiece.SentencePieceProcessor(hf_hub_download(loaders.DEFAULT_REPO, loaders.TEXT_TOKENIZER_NAME))
moshi_w = hf_hub_download(loaders.DEFAULT_REPO, loaders.MOSHI_NAME)
ck, card = None, None
if a.adapter:
    from training.lora import resolve_adapter_path, merge_adapter_into_model
    ck = torch.load(resolve_adapter_path(a.adapter), map_location="cpu"); card = ck.get("action_card")
lm = loaders.get_moshi_lm(moshi_w, device="cpu" if a.quant else dev, action_card=card)
if ck is not None:
    merge_adapter_into_model(lm, ck["adapter"], r=ck["lora"]["r"], alpha=ck["lora"]["alpha"]); del ck
if a.quant:
    srv.quantize_lm(lm, a.quant, dev)
lm.eval()
kw = dict(mimi=mimi, text_tokenizer=tok, lm=lm, device=dev)
if other is not None:
    kw["other_mimi"] = other
for k in ("voice_prompt_dir", "save_voice_prompt_embeddings"):
    if k in params:
        kw[k] = None if k == "voice_prompt_dir" else False
st = srv.ServerState(**kw)
torch.cuda.synchronize(); after_load = torch.cuda.memory_allocated()


def nbytes(mod):
    return sum(t.numel() * t.element_size() for t in list(mod.parameters()) + list(mod.buffers()) if t.is_cuda)


comp = {}
for name, child in lm.named_children():
    comp[name] = nbytes(child)
comp["_lm_direct"] = sum(t.numel() * t.element_size() for n, t in list(lm.named_parameters(recurse=False)) +
                         list(lm.named_buffers(recurse=False)) if t.is_cuda)
comp["_mimi_all"] = nbytes(mimi) + (nbytes(other) if other is not None else 0)

# user audio: FDB v3 recordings back to back, 24 kHz mono
fs = st.frame_size; need = a.frames * fs; chunks = []
for f in sorted(glob.glob(PROJECT_ROOT + "/full-duplex-bench/data/fdb_dataset/v3.0/fdb_v3_data_released/*/input.wav")):
    w, sr = sphn.read(f); u = w.mean(0) if w.shape[0] > 1 else w[0]
    chunks.append(sphn.resample(u[None], src_sample_rate=sr, dst_sample_rate=mimi.sample_rate)[0])
    if sum(len(c) for c in chunks) >= need:
        break
audio = np.concatenate(chunks)[:need].astype(np.float32)

times = []
with torch.no_grad():
    lg = st.lm_gen
    st.mimi.reset_streaming(); lg.reset_streaming()
    if other is not None:
        other.reset_streaming()
    lg.load_voice_prompt(a.voice)
    # as ServerState does for a session: the server's default text prompt in system tags
    prompt = getattr(srv, "DEFAULT_TEXT_PROMPT", None) or "You enjoy having a good conversation."
    lg.text_prompt_tokens = tok.encode(srv.wrap_with_system_tags(prompt))
    lg.step_system_prompts(st.mimi)
    st.mimi.reset_streaming()
    for j in range(a.frames):
        t0 = time.perf_counter()
        chunk = torch.from_numpy(audio[j * fs:(j + 1) * fs]).to(dev)[None, None]
        codes = st.mimi.encode(chunk)
        if other is not None:
            _ = other.encode(chunk)
        for c in range(codes.shape[-1]):
            tokens = lg.step(codes[:, :, c:c + 1])
            if tokens is None:
                continue
            pcm = st.mimi.decode(tokens[:, 1:9]).cpu()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t0))
time.sleep(1.0); stop.set()
t = np.array(times[50:])                                       # drop the first 50 frames (warm-up)
res = {"tag": a.tag, "adapter": a.adapter, "quant": a.quant, "frames": len(t), "audio_min": a.frames * 0.08 / 60,
       "mean_ms": round(float(t.mean()), 2), "p95_ms": round(float(np.percentile(t, 95)), 2),
       "max_ms": round(float(t.max()), 2), "rtf": round(float(t.mean()) / 80, 3),
       "frames_over_80ms": int((t > 80).sum()), "peak_process_gib": round(peak["mib"] / 1024, 2),
       "torch_alloc_after_load_gib": round(after_load / 2 ** 30, 2),
       "torch_max_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
       "torch_max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
       "components_gib": {k: round(v / 2 ** 30, 3) for k, v in comp.items()},
       "env": {k: os.environ.get(k) for k in ("NO_TORCH_COMPILE", "MOSHI_DEPFORMER_STEPS", "PYTHONPATH")}}
json.dump(res, open(f"{a.out}/{a.tag}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
