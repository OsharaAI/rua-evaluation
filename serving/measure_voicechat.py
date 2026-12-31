#!/usr/bin/env python3
"""VoiceChat serving cost on the H100, one conversation (tab:efficiency).

Starts after a FRESH container (NVIDIA's default memory fractions LLM 0.45 / TTS 0.40), streams one session of
real user audio (FDB v3 recordings back to back, 24 kHz mono, 80 ms chunks, real-time pacing) for --seconds
(VoiceChat caps a session at MAX_SESSION_DURATION=420 s), with no tools. Step times come from the NIM's own
log: per 160 ms inference step, the "1 stream(s)" line of its "=== Inference Stats" block (since container start,
so only this session), plus every logged per-step time of this client. Peak = whole-GPU memory used (nvidia-smi,
every 0.5 s); the container is the only GPU process.

  /usr/bin/python3 measure_voicechat.py --seconds 400
"""
import argparse, asyncio, base64, glob, json, os, re, subprocess, sys, threading, time
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
sys.path.insert(0, PROJECT_ROOT + "/nemotron-voicechat/inhouse")
from run_inhouse_vc import user_pcm24, RATE, CHUNK_MS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=400)
ap.add_argument("--ws", default="ws://127.0.0.1:9001/v1/realtime")
ap.add_argument("--container", default="nemotron-labs-voicechat")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
a = ap.parse_args()
CHUNK = RATE * 2 * CHUNK_MS // 1000

peak = {"mib": 0, "idle_mib": None}; stop = threading.Event()


def gpu_mib():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                              capture_output=True, text=True).stdout.split()[0])


def sampler():
    while not stop.is_set():
        try:
            peak["mib"] = max(peak["mib"], gpu_mib())
        except Exception:
            pass
        time.sleep(0.5)


pcm = b""
for f in sorted(glob.glob(PROJECT_ROOT + "/full-duplex-bench/data/fdb_dataset/v3.0/fdb_v3_data_released/*/input.wav")):
    pcm += user_pcm24(f)
    if len(pcm) >= a.seconds * RATE * 2:
        break
pcm = pcm[:int(a.seconds * RATE * 2) // CHUNK * CHUNK]


async def session():
    import websockets
    n_rx = {"audio": 0}
    async with websockets.connect(a.ws, max_size=None, open_timeout=60, ping_interval=20, ping_timeout=120) as ws:
        sess = {"audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE}},
                          "output": {"format": {"type": "audio/pcm", "rate": RATE}}},
                "instructions": "You are a helpful assistant.", "tools": []}
        await ws.send(json.dumps({"type": "session.update", "session": sess}))

        async def rx():
            async for raw in ws:
                if isinstance(raw, str) and '"response.output_audio.delta"' in raw:
                    n_rx["audio"] += 1
        t = asyncio.create_task(rx())
        await asyncio.sleep(1.0)
        t0 = time.monotonic()
        for k, i in enumerate(range(0, len(pcm), CHUNK)):
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + CHUNK]).decode()}))
            d = t0 + (k + 1) * CHUNK_MS / 1000 - time.monotonic()
            if d > 0:
                await asyncio.sleep(d)
        await asyncio.sleep(3.0)
        t.cancel()
    return n_rx["audio"], time.monotonic() - t0


peak["idle_mib"] = gpu_mib()
threading.Thread(target=sampler, daemon=True).start()
since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
err = None; t_start = time.monotonic()
try:
    n_audio, wall = asyncio.run(session())
except Exception as e:                                  # keep the container log and the elapsed time on failure
    err = f"{type(e).__name__}: {e}"; n_audio, wall = None, time.monotonic() - t_start
    print("SESSION FAILED after %.1f s: %s" % (wall, err), flush=True)
time.sleep(70)                                          # the NIM prints its stats block about once a minute
stop.set()
logs = subprocess.run(["sudo", "docker", "logs", "--since", since, a.container], capture_output=True, text=True)
logs = logs.stdout + logs.stderr
one = re.findall(r"1 stream\(s\): n=(\d+), mean=([\d.]+)ms, min=([\d.]+)ms, max=([\d.]+)ms, p95=([\d.]+)ms", logs)
steps = [float(x) for x in re.findall(r"[Ii]nference #\d+: ([\d.]+)ms", logs)]
res = {"error": err, "seconds_audio": len(pcm) / (RATE * 2), "wall_s": round(wall, 1), "audio_deltas_received": n_audio,
       "step_ms_budget": 160,
       "stats_1_stream_last": dict(zip(["n", "mean_ms", "min_ms", "max_ms", "p95_ms"], map(float, one[-1]))) if one else None,
       "logged_step_times": {"n": len(steps), "mean_ms": round(sum(steps) / len(steps), 1) if steps else None,
                             "max_ms": max(steps) if steps else None},
       "peak_gpu_gib": round(peak["mib"] / 1024, 2), "idle_before_session_gib": round(peak["idle_mib"] / 1024, 2),
       "memory_note": "vLLM preallocates LLM_GPU_MEM_UTIL / TTS_GPU_MEM_UTIL fractions of the GPU at start",
       "container_env": subprocess.run(["sudo", "docker", "inspect", a.container, "--format", "{{json .Config.Env}}"],
                                       capture_output=True, text=True).stdout[:400]}
json.dump(res, open(f"{a.out}/voicechat_h100.json", "w"), indent=1)
open(f"{a.out}/voicechat_h100_container.log", "w").write(logs)
print(json.dumps(res, indent=1))
sys.exit(1 if err else 0)
