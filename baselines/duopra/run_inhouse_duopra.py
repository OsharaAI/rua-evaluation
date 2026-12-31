#!/usr/bin/env python3
"""Duopra on our audited in-house test: held-out clips that declare at most 8 tools (498 clips).

Matches the PersonaPlex / VoiceChat protocol as far as Duopra's runtime allows:
  * same clip set and stratum (run_inhouse_vc.clip_rows), restricted to <= 8 declared tools so every tool
    is visible from the start (Duopra shows at most 8; no discovery step is needed)
  * input: the clip's USER (right) channel, uploaded to the running session and replayed by Duopra in real
    time on its own 1 s input clock (+20 s silent post-roll added by Duopra)
  * tools: each clip's declared tools are Duopra custom tools, renamed to Duopra's required dotted form
    ('api.' + snake_case; convert_tools.dname) and mapped back for scoring; schemas sanitised to the keywords
    Duopra's validator enforces; all are read-only, so no personal authorisation is involved
  * tool results: a local endpoint returns the clip's RECORDED result for a call whose function matches an
    unused reference call (same rule as eval_offline), else {"error": "unavailable"}; non-object results are
    wrapped as {"result": ...} because Duopra requires object results
  * scoring: run_inhouse_vc._score_generation (verbatim copy of eval_offline._score_generation).
    Accepted calls ('submitted') are valid calls with their arguments; calls Duopra's runtime rejects but that
    name a tool ('rejected' with requested_tool) count as valid calls to that function with unknown arguments
    (our scorer counts a parseable call regardless of argument types); other rejections are invalid attempts.

The catalog is fixed at server start and 26 tool names occur with two different schemas in the subset, so the
clips are split into groups (build_groups) and the server is restarted per group (see run_duopra_inhouse.sh).

  python3 run_inhouse_duopra.py build                 # write tool dirs + groups.json
  python3 run_inhouse_duopra.py run --group 0 [--limit 3]
"""
import argparse, asyncio, io, json, os, sys, threading, time, wave, audioop, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
sys.path.insert(0, PROJECT_ROOT + "/nemotron-voicechat/inhouse")
from convert_tools import subset, dname, clean                      # noqa: E402
from run_inhouse_vc import _score_generation, _canon                  # noqa: E402

OUT_DEFAULT = PROJECT_ROOT + "/personaplex-finetuning/eval_outputs/inhouse_duopra"
EP_PORT = 8765

# ---- catalog groups ------------------------------------------------------------------------------
def build_groups():
    groups = []          # each: {"variants": {dname: schema_json}, "clips": [ids]}
    for r, d, tools in subset():
        need = {dname(t["name"]): json.dumps({"orig": t["name"], "description": t.get("description") or "",
                                              "parameters": clean(t["parameters"])}, sort_keys=True)
                for t in tools}
        for g in groups:
            if all(g["variants"].get(k, v) == v for k, v in need.items()):
                g["variants"].update(need); g["clips"].append(r["id"]); break
        else:
            groups.append({"variants": dict(need), "clips": [r["id"]]})
    return groups


def write_tool_dirs(groups):
    meta = []
    for gi, g in enumerate(groups):
        d = f"{HERE}/tools_g{gi}"
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        for name, sj in g["variants"].items():
            s = json.loads(sj)
            desc = " ".join((s["description"] or f"Function {s['orig']}.").split())[:600]
            entry = {"name": name, "description": desc, "parameters": s["parameters"],
                     "returns": {"type": "object"}, "endpoint": f"http://127.0.0.1:{EP_PORT}/call/{name}",
                     "read_only": True, "timeout_s": 10, "domain": "inhouse"}
            json.dump(entry, open(f"{d}/{name}.json", "w"), indent=1)
        meta.append({"group": gi, "dir": d, "n_tools": len(g["variants"]), "clips": g["clips"]})
    json.dump(meta, open(f"{HERE}/groups.json", "w"), indent=1)
    return meta


# ---- result endpoint -----------------------------------------------------------------------------
STATE = {"ref": [], "used": [], "d2o": {}, "log": []}
LOCK = threading.Lock()


class EP(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        name = urllib.parse.unquote(self.path.rsplit("/", 1)[-1])
        n = int(self.headers.get("content-length") or 0)
        try:
            args = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            args = None
        with LOCK:
            orig = STATE["d2o"].get(name, name)
            res, src = {"error": "unavailable"}, "none"
            for i, a in enumerate(STATE["ref"]):
                if not STATE["used"][i] and a["function"] == orig and a.get("result") is not None:
                    STATE["used"][i] = True
                    v = a["result"]
                    if isinstance(v, str):
                        try:
                            v = json.loads(v)
                        except Exception:
                            pass
                    res = v if isinstance(v, dict) else {"result": v}
                    src = f"reference#{i}"
                    break
            STATE["log"].append({"t": time.time(), "tool": name, "orig": orig, "arguments": args, "source": src})
        body = json.dumps(res).encode()
        self.send_response(200); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)


def start_endpoint():
    srv = ThreadingHTTPServer(("127.0.0.1", EP_PORT), EP)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---- audio ---------------------------------------------------------------------------------------
def user_wav16k(path):
    w = wave.open(path, "rb"); sw, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
    d = w.readframes(w.getnframes())
    if ch >= 2:
        d = audioop.tomono(d, sw, 0.0, 1.0)          # right channel = user
    if sw != 2:
        d = audioop.lin2lin(d, sw, 2)
    if sr != 16000:
        d, _ = audioop.ratecv(d, 2, 1, sr, 16000, None)
    b = io.BytesIO(); o = wave.open(b, "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000)
    o.writeframes(d); o.close()
    return b.getvalue(), len(d) / 32000


# ---- one session ---------------------------------------------------------------------------------
async def run_clip(base, r, d, tools, max_wait_extra=60):
    import websockets, urllib.request
    names = [dname(t["name"]) for t in tools]
    ref = [a for a in (d.get("actions") or []) if a.get("function")]
    with LOCK:
        STATE.update(ref=ref, used=[False] * len(ref), d2o={dname(t["name"]): t["name"] for t in tools}, log=[])
    q = urllib.parse.urlencode({"initial_tools": json.dumps(names), "personal_authorized": "false"})
    events, texts, other = [], [], []
    wav, dur = user_wav16k(r["path"])
    t0 = None
    # Duopra's local (development) mode accepts state-changing requests only with a localhost Origin equal to Host
    origin = f"http://{base}"
    async with websockets.connect(f"ws://{base}/ws?{q}", max_size=None, open_timeout=60, origin=origin,
                                  ping_interval=20, ping_timeout=120) as ws:
        ready = None
        while ready is None:
            m = json.loads(await asyncio.wait_for(ws.recv(), 600))
            if m.get("type") == "ready":
                ready = m
            elif m.get("type") == "fatal_error":
                raise RuntimeError(f"fatal_error: {m}")
        sid, tok = ready["session_id"], ready["upload_token"]
        req = urllib.request.Request(f"http://{base}/api/sessions/{sid}/audio", data=wav, method="POST",
                                     headers={"x-venus-session-token": tok, "content-type": "audio/wav", "origin": origin})
        resp = await asyncio.to_thread(lambda: urllib.request.urlopen(req, timeout=60).read())
        t0 = time.monotonic()
        deadline = t0 + dur + 20 + max_wait_extra
        complete = False
        while time.monotonic() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), max(1.0, deadline - time.monotonic()))
            except asyncio.TimeoutError:
                break
            m = json.loads(raw)
            t, now = m.get("type"), round(time.monotonic() - t0, 3)
            if t == "tool_event":       # two envelopes: {'event': {...}} (publish_tool_events) or flattened (tool_event)
                ev = m["event"] if isinstance(m.get("event"), dict) else {k: v for k, v in m.items() if k != "type"}
                events.append({"t": now, **ev})
            elif t in ("text", "playback"):   # spoken text rides on 'playback' chunks; 'text' only when no audio
                if m.get("text"):
                    texts.append((now, m["text"]))
            elif t == "playback_cancel":
                other.append({"t": now, "type": t, "utterance_ids": m.get("utterance_ids"), "reason": m.get("reason")})
            elif t == "media_status" and m.get("state") == "complete":
                complete = True
                break
            elif t in ("fatal_error", "command_error"):
                other.append({"t": now, **m})
    with LOCK:
        ep_log = list(STATE["log"])
    calls = []
    d2o = {dname(t["name"]): t["name"] for t in tools}
    for e in events:
        if e.get("type") == "submitted":
            calls.append({"t": e["t"], "has_toolcall_begin": True, "valid": True,
                          "function": d2o.get(e.get("tool"), e.get("tool")), "dotted": e.get("tool"),
                          "arguments": e.get("arguments"), "error": None, "source_event": "submitted"})
        elif e.get("type") == "rejected":
            rt = e.get("requested_tool")
            calls.append({"t": e["t"], "has_toolcall_begin": True, "valid": bool(rt),
                          "function": d2o.get(rt, rt) if rt else None, "dotted": rt, "arguments": None,
                          "error": e.get("code"), "source_event": "rejected"})
    answer = ""                                       # per-unit text increments; new utterances lack a leading space
    for _, x in texts:
        answer += (" " if answer and not answer.endswith(" ") and not x.startswith(" ") else "") + x
    answer = answer.strip()
    return {"clip_id": r["id"], "category": r["category"], "bucket": r["bucket"], "kind": r.get("kind"),
            "path": r["path"], "duration": r.get("duration"), "stratum": r["stratum"],
            "tools": [t["name"] for t in tools], "tools_dotted": names, "reference_actions": ref,
            "calls": calls, "answer": answer, "text_timeline": texts, "tool_events": events,
            "endpoint_log": ep_log, "errors": other, "media_complete": complete,
            "upload_response": resp.decode(errors="replace") if isinstance(resp, bytes) else str(resp),
            "metrics": _score_generation(r["category"], ref, calls, answer, [], [])}


async def run_group(a):
    meta = json.load(open(f"{HERE}/groups.json"))[a.group]
    want = set(meta["clips"])
    rows = [(r, d, t) for r, d, t in subset() if r["id"] in want]
    if a.ids:
        rows = [x for x in rows if x[0]["id"] in set(a.ids.split(","))]
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(f"{a.out}/clips", exist_ok=True)
    todo = [x for x in rows if a.force or not os.path.exists(f"{a.out}/clips/{x[0]['id']}.json")]
    print(f"[duopra-inhouse] group {a.group}: {len(rows)} clips, {len(todo)} to run", flush=True)
    start_endpoint()
    t_start = time.time()
    for k, (r, d, tools) in enumerate(todo):
        rec = None
        for attempt in range(a.retries + 1):
            try:
                rec = await run_clip(a.base, r, d, tools)
                break
            except Exception as e:
                print(f"  {r['id']}: {type(e).__name__}: {e} (attempt {attempt + 1})", flush=True)
                rec = {"clip_id": r["id"], "category": r["category"], "bucket": r["bucket"],
                       "error": f"{type(e).__name__}: {e}", "metrics": None}
                await asyncio.sleep(15)
        json.dump(rec, open(f"{a.out}/clips/{r['id']}.json", "w"), indent=1)
        m = rec.get("metrics") or {}
        print(f"[{k + 1}/{len(todo)}] {r['id']} fired={m.get('fired')} fn={m.get('first_function_correct')} "
              f"calls={[c.get('function') for c in rec.get('calls', [])]} ({(time.time() - t_start) / 60:.1f} min)",
              flush=True)
        await asyncio.sleep(3)          # let the server release the single native KV-cache session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--base", default="127.0.0.1:23479")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "build":
        for m in write_tool_dirs(build_groups()):
            print(f"group {m['group']}: {len(m['clips'])} clips, {m['n_tools']} tools -> {m['dir']}")
    else:
        asyncio.run(run_group(a))


if __name__ == "__main__":
    main()
