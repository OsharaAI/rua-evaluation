#!/usr/bin/env python3
"""FDB-v3 inference for one PersonaPlex model and toolset: v3/run_tool_benchmark_all_released.py
with only the LiveKit step replaced.

Everything after inference is upstream's ``process_single`` unchanged (parakeet ASR of input and
output, latency from audio, tool calls from /tmp/agent_tool_calls.log by room), so the
result_<provider>.json files are what v3's evaluators expect. ``run_livekit_inference`` is swapped
for one that:
  * names the room fdbv3-<toolset>-<domain>-<hex>, which tells pp_agent.py which tools to offer;
  * runs lk_client.py (ready gate, see there) with the LiveKit env's python;
  * waits for the agent's "closed" record for the room, so every call is in the log before
    process_single reads it.
Then a few bench fields are added to the result (toolset, domain, tools offered, handshake and
ready wait, capture drift) -- extra keys the evaluators ignore.

Each clip is claimed with a lock (FDB_V3_CLAIM_DIR) while it runs, so several runners on the same
provider (bench_v3_multi.sh lanes, or a lane next to bench_v3.sh) split its clips instead of
running one twice: a clip another runner holds is skipped, and its result is there afterwards.

    python run_v3.py --provider pp_v4s7832_all12 --toolset all12 [--limit 3] [--force]
"""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
FDB = HERE.parent
V3 = FDB / "v3"
sys.path[:0] = [str(HERE / "agent"), str(V3)]

import run_tool_benchmark as rtb  # noqa: E402
import run_tool_benchmark_all_released as released  # noqa: E402

DEFAULT_ROOT = FDB / "data" / "fdb_dataset" / "v3.0" / "fdb_v3_data_released"
LK_PYTHON = os.environ.get("FDB_V3_LK_PYTHON", str(FDB / ".venv-v3lk" / "bin" / "python"))
CLIENT = HERE / "agent" / "lk_client.py"
ROOMS_LOG = Path(os.environ.get("FDB_V3_ROOMS_LOG", HERE / "logs" / "agent_rooms.jsonl"))
CLAIM_DIR = Path(os.environ.get("FDB_V3_CLAIM_DIR", "/tmp/fdbv3_claims"))   # local disk: flock
CLOSE_WAIT_S = 20.0
TOOLSETS = ("all12", "domain")
DOMAINS = ("travel_identity", "finance_billing", "housing_location", "ecommerce_support")
_CLIENT_KEYS = ("STREAM_START_TIME", "READY_WAIT_S", "CAPTURE_WRITTEN_S", "CAPTURE_DRIFT_S")


def room_records(room: str) -> list[dict]:
    if not ROOMS_LOG.exists():
        return []
    out = []
    with open(ROOMS_LOG, encoding="utf-8") as f:
        for line in f:
            if f'"{room}"' in line:
                rec = json.loads(line)
                if rec.get("room") == room:
                    out.append(rec)
    return out


def claim_clip(provider: str, clip_dir: Path):
    """An open, locked file while this process owns the clip, or None if another runner does.
    flock is released with the process, so a crashed runner leaves no stale claim."""
    d = CLAIM_DIR / provider
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / f"{clip_dir.name}.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def parse_client_stdout(stdout: str) -> dict:
    vals = {}
    for line in stdout.splitlines():
        for key in _CLIENT_KEYS:
            if line.startswith(key + ": "):
                vals[key] = float(line[len(key) + 2:])
    return vals


class Inference:
    """Replacement for rtb.run_livekit_inference; the runner sets .toolset and .domain per clip."""

    def __init__(self, toolset: str, log_dir: Path):
        self.toolset, self.domain = toolset, ""
        self.log_dir = log_dir
        self.last: dict = {}

    def __call__(self, input_path, output_path, provider):
        room = f"fdbv3-{self.toolset}-{self.domain}-{uuid.uuid4().hex[:8]}"
        self.last = {"room": room}
        print(f"  🔗 PersonaPlex via lk_client.py, room {room}")
        cmd = [LK_PYTHON, str(CLIENT), "-i", str(input_path), "-o", str(output_path), "--room", room]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        log_path = self.log_dir / f"{room}.client.log"
        log_path.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        vals = parse_client_stdout(proc.stdout)
        if proc.returncode != 0:
            # The LiveKit SDK sometimes aborts inside room.disconnect() (a Rust panic, exit -6),
            # after the capture is complete and saved: keep such a clip, note the exit.
            if "CAPTURE_DRIFT_S" in vals and Path(output_path).exists() and "Saved " in proc.stderr:
                print(f"  ⚠️  lk_client.py exit {proc.returncode} after saving the output, kept")
                self.last["client_exit"] = proc.returncode
            else:
                print(f"  ❌ lk_client.py exit {proc.returncode}, see {log_path}")
                self.last["client_error"] = proc.stderr.strip().splitlines()[-1:] or [""]
                return None, None
        self.last.update(vals)
        t_end = time.time() + CLOSE_WAIT_S
        while time.time() < t_end and not any(r.get("event") == "closed" for r in room_records(room)):
            time.sleep(0.25)
        return room, vals.get("STREAM_START_TIME")


def bench_fields(inf: Inference, toolset: str, domain: str) -> dict:
    fields = {"toolset": toolset, "domain": domain, "client": {
        k.lower(): v for k, v in inf.last.items() if k in _CLIENT_KEYS}}
    for rec in room_records(inf.last.get("room", "")):
        if rec.get("event") == "started":
            fields.update(tools_offered=rec.get("tools"), handshake_s=rec.get("handshake_s"),
                          prompt_chars=len(rec.get("prompt") or ""), agent_error=rec.get("error"))
        elif rec.get("event") == "closed":
            fields["agent_closed"] = True
            fields["unanswered_calls"] = rec.get("unanswered_calls", 0)
    if "client_error" in inf.last:
        fields["client_error"] = inf.last["client_error"]
    if "client_exit" in inf.last:
        fields["client_exit"] = inf.last["client_exit"]
    return fields


def run_clip(args, inf: Inference, speaker_id, example_id, input_path: Path, data, asr_model):
    """One clip, while its claim is held: process_single plus the bench fields."""
    out_wav = input_path.parent / f"output_{args.provider}.wav"
    if out_wav.exists() and not (input_path.parent / f"result_{args.provider}.json").exists():
        # An output without a result is from an interrupted run: process_single would reuse
        # it without a room, i.e. with no tool calls. Run that clip again instead.
        out_wav.unlink()
    result = rtb.process_single(speaker_id, example_id, input_path, args.provider, data,
                                asr_model, force=args.force)
    if result is not None and inf.last:   # inference ran (not an existing output reused)
        result["bench"] = bench_fields(inf, args.toolset, inf.domain)
        res_path = input_path.parent / f"result_{args.provider}.json"
        with open(res_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, cls=rtb.NpEncoder)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--provider", required=True,
                   help="result/output file suffix, e.g. pp_v4s7832_all12")
    p.add_argument("--toolset", required=True, choices=TOOLSETS)
    p.add_argument("--root_dir", default=str(DEFAULT_ROOT))
    p.add_argument("--limit", type=int, default=None, help="first N clips (smoke test)")
    p.add_argument("--examples", nargs="*", default=None, help="only these example ids")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.provider):
        sys.exit(f"bad --provider {args.provider!r}")

    data = released.load_data_released()
    inputs = released.discover_inputs_released(args.root_dir)
    data = {**data, **released._PER_FOLDER_DATA}       # as the upstream released runner does
    if args.examples:
        inputs = [x for x in inputs if x[1] in set(args.examples)]
    inputs = inputs[:args.limit]
    if not inputs:
        sys.exit(f"no input.wav under {args.root_dir}")

    log_dir = HERE / "logs" / "clients" / args.provider
    log_dir.mkdir(parents=True, exist_ok=True)
    inf = Inference(args.toolset, log_dir)
    rtb.run_livekit_inference = inf

    print(f"🚀 FDB-v3 PersonaPlex: provider={args.provider} toolset={args.toolset} "
          f"clips={len(inputs)} root={args.root_dir}")
    asr_model = rtb.load_asr_model()
    stats = {"completed": 0, "failed": 0, "skipped": 0}
    t0 = time.time()
    for i, (speaker_id, example_id, input_path) in enumerate(inputs, 1):
        item = data.get(example_id) or {}
        domain = item.get("domain", "")
        if domain not in DOMAINS:
            print(f"[{i}/{len(inputs)}] {example_id}: unknown domain {domain!r}, skipped")
            stats["skipped"] += 1
            continue
        inf.domain, inf.last = domain, {}
        print(f"\n[{i}/{len(inputs)}] {example_id} ({domain}) speaker {speaker_id[:8]}")
        lock = claim_clip(args.provider, input_path.parent)
        if lock is None:
            print("  ⏭️  claimed by another runner, skipped")
            stats["skipped"] += 1
            continue
        try:
            result = run_clip(args, inf, speaker_id, example_id, input_path, data, asr_model)
        finally:
            lock.close()
        if result is None:
            stats["skipped"] += 1
            continue
        ok = result.get("status") == "completed"
        stats["completed" if ok else "failed"] += 1
        n_calls = len(result.get("actual_tool_calls", []))
        print(f"  -> {result.get('status')}, {n_calls} tool call(s): "
              f"{[c.get('function') for c in result.get('actual_tool_calls', [])]}")
    print(f"\n🏁 {args.provider}: {stats} in {(time.time() - t0) / 60:.1f} min")
    sys.exit(1 if stats["failed"] else 0)


if __name__ == "__main__":
    main()
