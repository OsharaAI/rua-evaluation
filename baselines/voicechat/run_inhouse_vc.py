#!/usr/bin/env python3
"""NVIDIA Nemotron VoiceChat on our audited in-house test (held-out stratum, 996 clips).

Same clips, same user channel and same scoring as the PersonaPlex rows (inhouse_paper.py):
  * clip set: inhouse_v7/test.jsonl minus parallel clips + inhouse_v8/test_new.jsonl, stratum == unseen
  * input: the clip's USER (right) channel, streamed in real time (80 ms chunks, 24 kHz), then a silent tail
  * tools: the JSON schemas in the clip's system prompt are passed as structured realtime `tools`;
    the remaining prompt text becomes `instructions` (ASCII-normalised, as our VoiceChat proxy does)
  * tool results: a call whose function matches an unused reference call gets that call's RECORDED result
    (same rule as training/eval_offline._make_tool_executor); anything else gets {"error": "unavailable"}
  * scoring: training/eval_offline._score_generation, copied verbatim below (no torch import needed)

Connects to the NIM directly (default ws://127.0.0.1:9001/v1/realtime) with ONE complete session.update.
Per-clip records go to OUT/clips/<id>.json (resumable: existing records are skipped unless --force).

  python3 run_inhouse_vc.py --limit 3            # smoke
  python3 run_inhouse_vc.py --concurrency 4      # full
"""
import argparse, asyncio, audioop, base64, json, os, random, time, unicodedata, wave

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
P = PROJECT_ROOT + "/personaplex-finetuning"
DS = f"{P}/dataset"
OUT_DEFAULT = f"{P}/eval_outputs/inhouse_voicechat"
RATE, CHUNK_MS = 24000, 80
CHUNK = RATE * CHUNK_MS // 1000 * 2


# ---- clip set (identical to inhouse_paper.py) ------------------------------------------------------
def clip_rows():
    _mf = os.environ.get("INHOUSE_MANIFEST")
    if _mf:
        rows = [json.loads(l) for l in open(_mf)]
        for r in rows:
            r["id"] = os.path.basename(r["path"])[:-4]
            r["manifest_category"] = r.get("category")
            r["category"] = eval_category(r)
        return [r for r in rows if r.get("stratum", "unseen") == "unseen"]
    par = set(json.loads(l)["path"].split("/")[-1][:-4]
              for l in open(f"{DS}/inhouse_v8/test.jsonl") if json.loads(l).get("parallel"))
    rows = [json.loads(l) for l in open(f"{DS}/inhouse_v7/test.jsonl")]
    rows = [r for r in rows if os.path.basename(r["path"])[:-4] not in par]
    rows += [json.loads(l) for l in open(f"{DS}/inhouse_v8/test_new.jsonl")]
    for r in rows:
        r["id"] = os.path.basename(r["path"])[:-4]
        r["manifest_category"] = r.get("category")
        r["category"] = eval_category(r)
    return [r for r in rows if r["stratum"] == "unseen"]


def eval_category(r):
    """Category exactly as training/eval_offline._read_manifest derives it (not the manifest's own label)."""
    data = json.load(open(os.path.splitext(r["path"])[0] + ".json"))
    if any(a.get("function") for a in (data.get("actions") or [])):
        return "tool_call"
    return "no_tools" if r.get("kind") == "nontoolcall" else "tool_declined"


# ---- prompt -> instructions + structured tools -----------------------------------------------------
_ASCII = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
          "…": "...", " ": " "}


def ascii_(v):
    if isinstance(v, str):
        for k, x in _ASCII.items():
            v = v.replace(k, x)
        return unicodedata.normalize("NFKD", v).encode("ascii", "ignore").decode()
    if isinstance(v, dict):
        return {k: ascii_(x) for k, x in v.items()}
    if isinstance(v, list):
        return [ascii_(x) for x in v]
    return v


def split_prompt(system):
    """Pull every top-level JSON object that looks like a function schema out of the prompt."""
    dec, tools, keep, i = json.JSONDecoder(), [], [], 0
    while i < len(system):
        j = system.find("{", i)
        if j < 0:
            keep.append(system[i:]); break
        try:
            obj, end = dec.raw_decode(system, j)
        except ValueError:
            keep.append(system[i:j + 1]); i = j + 1; continue
        if isinstance(obj, dict) and obj.get("name") and ("parameters" in obj or "description" in obj):
            keep.append(system[i:j]); i = end
            t = {"type": "function", "name": obj["name"], "description": obj.get("description", ""),
                 "parameters": obj.get("parameters") or {"type": "object", "properties": {}}}
            tools.append(t)
        else:
            keep.append(system[i:end]); i = end
    instr = " ".join("".join(keep).split()).rstrip(" -:")
    return instr, tools


# ---- audio --------------------------------------------------------------------------------------
def user_pcm24(path):
    w = wave.open(path, "rb"); sw, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
    d = w.readframes(w.getnframes())
    if ch >= 2:
        d = audioop.tomono(d, sw, 0.0, 1.0)          # right channel = user (eval_batched.py)
    if sw != 2:
        d = audioop.lin2lin(d, sw, 2)
    if sr != RATE:
        d, _ = audioop.ratecv(d, 2, 1, sr, RATE, None)
    return d


# ---- scoring (verbatim from training/eval_offline.py) ---------------------------------------------
def _canon(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _score_generation(category, ref_actions, calls, answer, timeline, result_spans):
    attempted = [c for c in calls if c["has_toolcall_begin"]]
    valid = [c for c in attempted if c["valid"] and c["function"]]
    pred_fns = [c["function"] for c in valid]
    exp_fns = [a["function"] for a in ref_actions]
    fired = bool(valid)
    m = {
        "expected_call": category == "tool_call",
        "fired": fired,
        "attempted": bool(attempted),
        "decision_correct": fired == (category == "tool_call"),
        "n_bursts": len(calls),
        "n_toolcall_bursts": len(attempted),
        "n_valid_json": len(valid),
        "valid_json_rate": (len(valid) / len(attempted)) if attempted else None,
        "functions_predicted": pred_fns,
        "functions_expected": exp_fns,
        "non_verbal": not answer.strip(),
        "n_text_tokens": len(timeline),
        "n_results_injected": len(result_spans),
    }
    if category == "tool_call":
        m["first_function_correct"] = bool(pred_fns) and pred_fns[0] == exp_fns[0]
        m["functions_exact"] = sorted(pred_fns) == sorted(exp_fns)
        remaining = [(c["function"], _canon(c["arguments"])) for c in valid]
        hits = 0
        for a in ref_actions:
            sig = (a["function"], _canon(a.get("arguments")))
            if sig in remaining:
                remaining.remove(sig)
                hits += 1
        m["args_exact_frac"] = hits / len(ref_actions)
    return m


# ---- one session ----------------------------------------------------------------------------------
async def run_clip(ws_url, r, tail, idle_timeout):
    import websockets
    data = json.load(open(os.path.splitext(r["path"])[0] + ".json"))
    system = data.get("system", "") or ""
    instr, tools = split_prompt(system)
    ref = [a for a in (data.get("actions") or []) if a.get("function")]
    used = [False] * len(ref)
    calls, events, transcript, user_tr = [], [], [], []
    t0 = [None]
    last_rx = [time.monotonic()]

    def now():
        return round(time.monotonic() - t0[0], 3) if t0[0] else 0.0

    async with websockets.connect(ws_url, max_size=None, open_timeout=30, ping_interval=20,
                                  ping_timeout=60) as ws:
        sess = {"audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE}},
                          "output": {"format": {"type": "audio/pcm", "rate": RATE}}},
                "instructions": ascii_(instr) or "You are a helpful assistant.", "tools": ascii_(tools)}
        await ws.send(json.dumps({"type": "session.update", "session": sess}))

        async def rx():
            async for raw in ws:
                last_rx[0] = time.monotonic()
                if isinstance(raw, bytes):
                    continue
                try:
                    m = json.loads(raw)
                except Exception:
                    continue
                t = m.get("type", "")
                if t == "response.output_audio_transcript.delta":
                    transcript.append((now(), m.get("delta", "")))
                elif t.startswith("conversation.item.input_audio_transcription") and m.get("transcript"):
                    user_tr.append((now(), m["transcript"]))
                elif t == "error":
                    events.append({"t": now(), "type": "error", "error": m.get("error")})
                elif t == "response.function_call_arguments.done":
                    name, a = m.get("name") or "", m.get("arguments") or ""
                    try:
                        args, ok = json.loads(a) if a.strip() else {}, True
                    except Exception:
                        args, ok = None, False
                    if ok and not isinstance(args, dict):
                        ok = False
                    res, src = json.dumps({"error": "unavailable"}), "none"
                    for i, x in enumerate(ref):
                        if not used[i] and x["function"] == name and x.get("result") is not None:
                            used[i] = True
                            res = x["result"] if isinstance(x["result"], str) else _canon(x["result"])
                            src = f"reference#{i}"
                            break
                    calls.append({"t": now(), "burst": json.dumps({"function": name, "arguments": a}),
                                  "json": a, "has_toolcall_begin": True, "valid": ok and bool(name),
                                  "function": name, "arguments": args if ok else None,
                                  "error": None if ok else "bad_json", "result_source": src})
                    await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                        "type": "function_call_output", "call_id": m.get("call_id"), "output": ascii_(res)}}))
        rxt = asyncio.create_task(rx())
        await asyncio.sleep(1.0)       # let the NIM build its prompt from the session.update

        pcm = user_pcm24(r["path"]) + b"\x00" * int(RATE * 2 * tail)
        t0[0] = time.monotonic()
        for k, i in enumerate(range(0, len(pcm), CHUNK)):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i + CHUNK]).decode()}))
            d = t0[0] + (k + 1) * CHUNK_MS / 1000 - time.monotonic()
            if d > 0:
                await asyncio.sleep(d)
            if rxt.done():
                break
        stalled = time.monotonic() - last_rx[0] > idle_timeout
        rxt.cancel()
    answer = "".join(x for _, x in transcript)
    return {"clip_id": r["id"], "category": r["category"], "bucket": r["bucket"], "kind": r.get("kind"),
            "path": r["path"], "duration": r.get("duration"), "stratum": r["stratum"],
            "instructions": instr, "tools": [t["name"] for t in tools],
            "reference_actions": ref, "calls": calls, "answer": answer,
            "transcript_timeline": transcript, "user_transcript_model": user_tr, "events": events,
            "stalled": stalled,
            "metrics": _score_generation(r["category"], ref, calls, answer, [], [])}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default="ws://127.0.0.1:9001/v1/realtime")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--tail", type=float, default=10.0, help="seconds of silence after the clip")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated clip ids")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/clips", exist_ok=True)
    rows = clip_rows()
    if a.ids:
        want = set(a.ids.split(",")); rows = [r for r in rows if r["id"] in want]
    if a.limit:
        random.Random(0).shuffle(rows); rows = rows[:a.limit]
    todo = [r for r in rows if a.force or not os.path.exists(f"{a.out}/clips/{r['id']}.json")]
    print(f"[vc-inhouse] {len(rows)} clips, {len(todo)} to run, concurrency {a.concurrency}", flush=True)
    sem, done, t_start = asyncio.Semaphore(a.concurrency), [0], time.time()

    async def one(r):
        async with sem:
            for attempt in range(a.retries + 1):
                try:
                    rec = await run_clip(a.ws, r, a.tail, idle_timeout=20)
                    if rec["stalled"] and not rec["answer"] and not rec["calls"] and attempt < a.retries:
                        print(f"  {r['id']}: stalled with no output, retry", flush=True)
                        await asyncio.sleep(5); continue
                    break
                except Exception as e:
                    print(f"  {r['id']}: {type(e).__name__}: {e} (attempt {attempt + 1})", flush=True)
                    rec = {"clip_id": r["id"], "category": r["category"], "bucket": r["bucket"],
                           "error": f"{type(e).__name__}: {e}", "metrics": None}
                    await asyncio.sleep(10)
            json.dump(rec, open(f"{a.out}/clips/{r['id']}.json", "w"), indent=1)
            done[0] += 1
            m = rec.get("metrics") or {}
            print(f"[{done[0]}/{len(todo)}] {r['id']} fired={m.get('fired')} "
                  f"fn={m.get('first_function_correct')} calls={[c['function'] for c in rec.get('calls', [])]} "
                  f"({(time.time() - t_start) / 60:.1f} min)", flush=True)
            await asyncio.sleep(1)

    await asyncio.gather(*(one(r) for r in todo))
    print(f"[vc-inhouse] finished in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
