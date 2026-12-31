#!/usr/bin/env python3
"""FDB-v3 (tool use) for PersonaPlex on every free GPU slot at once: bench_v3.sh's pipeline, run as
parallel lanes. Same models, servers, agent, runner and evaluators; only the scheduling differs.

    lane = its own livekit-server + pp_agent.py + one moshi.server (start_model.sh) on one GPU

One model streams one clip in real time and uses ~25-30% of an H100, so a GPU holds several
lanes. At launch each GPU gets min(--lanes-per-gpu (2), free memory // --lane-gb) lanes: GPU 0 alone
when GPU 1 is busy, both when both are free. Lanes pull providers (model x toolset) from one
queue, preferring the model they already have loaded. When the queue is empty, an idle lane helps
the provider with the most clips left (run_v3.py claims each clip with a lock, so runners on one
provider split its clips). Resumable like bench_v3.sh: finished clips are skipped.

Sharing a GPU must not cost real time: a frame over its 80 ms budget makes the server log
"slow frame", which would shift the latencies the bench measures. Every provider's count is in
logs/lanes/summary.jsonl and the final table; if it is not ~0, use fewer --lanes-per-gpu.

    python3 bench_v3_multi.py                        # every GPU, all models x {all12, domain}, eval
    python3 bench_v3_multi.py --gpus 0 --dry-run     # show the lane plan only
    python3 bench_v3_multi.py --models v4_step7832_opt --toolsets all12 --limit 3 --stages infer

Next to a running bench_v3.sh (no need to stop it): the queue is walked from the last model, so
the two meet in the middle and split that provider by clip; providers run by a run_v3.py older
than the clip locks are left alone. Pass --stages infer there and let bench_v3.sh run the eval.
"""

import argparse
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FDB = HERE.parent
LOGS = HERE / "logs" / "lanes"
ROOT = FDB / "data" / "fdb_dataset" / "v3.0" / "fdb_v3_data_released"
LK_PY = FDB / ".venv-v3lk" / "bin" / "python"
LIVEKIT_BIN = HERE / "livekit" / "bin" / "livekit-server"
RUN_V3 = HERE / "run_v3.py"
CLAIM_DIR = Path(os.environ.get("FDB_V3_CLAIM_DIR", "/tmp/fdbv3_claims"))
TOOLSETS = ("all12", "domain")
# Lane k's ports, clear of bench_v3.sh's (livekit 7890/7891, rtc udp 51000-51200, model 8998,
# agent 8081) and of anything else listening.
LK_PORT, LK_TCP, LK_UDP, LK_UDP_N, MODEL_PORT, AGENT_PORT = 7900, 7901, 52000, 100, 9010, 8090
SLOW_RE = re.compile(r"slow frame: (\d+)ms")
TIMING_RE = re.compile(r"\[timing\].*frame wall [\d.]+ \(max ([\d.]+)")

stop = threading.Event()
print_lock = threading.Lock()


def say(msg: str) -> None:
    with print_lock:
        print(f"[multi {time.strftime('%F %T')}] {msg}", flush=True)


def bash_lines(script: str) -> list[str]:
    out = subprocess.run(["bash", "-c", script], cwd=HERE, capture_output=True, text=True, check=True)
    return out.stdout.split("\n")


def load_models() -> tuple[list[str], set[str]]:
    """(default model list, every known key) from models.sh."""
    lines = bash_lines('source models.sh; echo "${PP_MODELS[*]}"; echo "${!PP_MODEL_ARGS[*]}"')
    return lines[0].split(), set(lines[1].split())


def bench_env() -> dict:
    """os.environ plus bench.env (LiveKit key/secret, voice, judge port). Each lane then sets its
    own LIVEKIT_URL / PERSONAPLEX_URL."""
    out = subprocess.run(["bash", "-c", "set -a; . ./bench.env; env -0"], cwd=HERE,
                         capture_output=True, check=True).stdout
    return dict(kv.decode().split("=", 1) for kv in out.split(b"\0") if b"=" in kv)


def gpu_free_gb(gpu: int) -> float:
    out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return float(out.stdout.strip()) / 1024


def all_gpus() -> list[int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True)
    return [int(x) for x in out.stdout.split()]


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def lane_ports(k: int) -> dict:
    return {"lk": LK_PORT + 10 * k, "lk_tcp": LK_TCP + 10 * k, "udp": LK_UDP + LK_UDP_N * k,
            "model": MODEL_PORT + k, "agent": AGENT_PORT + k}


def clips(limit: int | None) -> list[Path]:
    """Clip folders in run_v3.py's order (discover_inputs_released: sorted, with an input.wav)."""
    dirs = [d for d in sorted(ROOT.iterdir())
            if d.is_dir() and not d.name.startswith(".") and (d / "input.wav").exists()]
    return dirs[:limit]


def bench_sh_running() -> bool:
    """A bench_v3.sh (the one-model-at-a-time runner) is running on this box."""
    for p in Path("/proc").iterdir():
        try:
            args = (p / "cmdline").read_bytes().split(b"\0") if p.name.isdigit() else []
        except OSError:
            continue
        if len(args) > 1 and args[0].endswith(b"bash") and args[1].endswith(b"bench_v3.sh"):
            return True
    return False


def runv3_procs() -> list[tuple[int, str, float]]:
    """(pid, provider, start time) of every run_v3.py running on the box."""
    procs = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = (p / "cmdline").read_bytes().split(b"\0")
            started = p.stat().st_ctime
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in argv]
        if any(a.endswith("run_v3.py") for a in args) and "--provider" in args:
            i = args.index("--provider")
            if i + 1 < len(args):
                procs.append((int(p.name), args[i + 1], started))
    return procs


class Scheduler:
    """Hands providers to lanes: the queue first, then help on the provider with most clips left."""

    def __init__(self, models, toolsets, limit, force, steal_min):
        self.order = [(m, t) for m in models for t in toolsets]
        self.clip_dirs = clips(limit)
        self.force, self.steal_min = force, steal_min
        self.claimed: set[str] = set()
        self.failed_models: set[str] = set()
        self.lock = threading.Lock()
        self.runv3_mtime = RUN_V3.stat().st_mtime

    def missing(self, provider: str) -> int:
        return sum(not (d / f"result_{provider}.json").exists() for d in self.clip_dirs)

    def lockless(self) -> set[str]:
        """Providers some run_v3.py older than the clip locks is running: never run them too."""
        return {prov for _, prov, t0 in runv3_procs() if t0 < self.runv3_mtime}

    def next(self, loaded: str | None) -> tuple[str, str] | None:
        with self.lock:
            busy = self.lockless()
            open_ = [(m, t) for m, t in self.order
                     if pp(m, t) not in self.claimed and pp(m, t) not in busy
                     and m not in self.failed_models and (self.force or self.missing(pp(m, t)))]
            if open_:
                pick = next(((m, t) for m, t in open_ if m == loaded), open_[0])
                self.claimed.add(pp(*pick))
                return pick
            if self.force:      # --force re-runs every clip: two runners would redo each other's
                return None
            runners = {}
            for _, prov, _ in runv3_procs():
                runners[prov] = runners.get(prov, 0) + 1
            best, best_left = None, 0
            for m, t in self.order:
                prov = pp(m, t)
                if prov in busy or m in self.failed_models:
                    continue
                left = self.missing(prov) - runners.get(prov, 0)   # each runner holds <= 1 clip
                # helping with another model costs a model load: only worth it for a few clips
                if left >= (1 if m == loaded else self.steal_min) and left > best_left:
                    best, best_left = (m, t), left
            return best


def pp(model: str, toolset: str) -> str:
    return f"pp_{model}_{toolset}"


class Lane(threading.Thread):
    def __init__(self, k, gpu, sched, env, args):
        super().__init__(name=f"lane{k}", daemon=True)
        self.k, self.gpu, self.sched, self.args = k, gpu, sched, args
        self.ports = lane_ports(k)
        self.dir = LOGS / f"lane{k}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.env = dict(env, LIVEKIT_URL=f"ws://127.0.0.1:{self.ports['lk']}",
                        PERSONAPLEX_URL=f"http://127.0.0.1:{self.ports['model']}",
                        FDB_V3_AGENT_PORT=str(self.ports["agent"]),
                        CUDA_VISIBLE_DEVICES=str(self.gpu))     # run_v3.py's ASR on the lane's GPU
        self.procs: list[subprocess.Popen] = []
        self.model: str | None = None
        self.model_proc: subprocess.Popen | None = None
        self.results: list[dict] = []

    def log(self, msg):
        say(f"lane{self.k} gpu{self.gpu}: {msg}")

    def spawn(self, cmd, log_name, **kw) -> subprocess.Popen:
        f = open(self.dir / log_name, "a")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=self.env,
                             start_new_session=True, **kw)
        f.close()
        self.procs.append(p)
        return p

    def kill(self, p: subprocess.Popen | None, grace=20):
        if p is None or p.poll() is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        except ProcessLookupError:
            pass

    def wait_until(self, cond, timeout, proc=None) -> bool:
        t_end = time.time() + timeout
        while time.time() < t_end and not stop.is_set():
            if cond():
                return True
            if proc is not None and proc.poll() is not None:
                return False
            time.sleep(1)
        return False

    def start_infra(self):
        p = self.ports
        cfg = self.dir / "livekit.yaml"
        key, secret = self.env["LIVEKIT_API_KEY"], self.env["LIVEKIT_API_SECRET"]
        cfg.write_text(
            f"# lane {self.k}, written by bench_v3_multi.py (as livekit/livekit.yaml, own ports)\n"
            f"port: {p['lk']}\nbind_addresses:\n  - 127.0.0.1\nrtc:\n  tcp_port: {p['lk_tcp']}\n"
            f"  port_range_start: {p['udp']}\n  port_range_end: {p['udp'] + LK_UDP_N - 1}\n"
            f"  use_external_ip: false\n  node_ip: 127.0.0.1\nkeys:\n  {key}: {secret}\n"
            f"logging:\n  level: info\n")
        lk = self.spawn([str(LIVEKIT_BIN), "--config", str(cfg)], "livekit.log")
        if not self.wait_until(lambda: port_in_use(p["lk"]), 30, lk):
            raise RuntimeError(f"livekit-server did not come up, see {self.dir}/livekit.log")
        self.spawn([str(LK_PY), "-u", "pp_agent.py", "start"], "agent.log", cwd=HERE / "agent")
        self.log(f"livekit :{p['lk']} + agent up, model port {p['model']}")

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.env['PERSONAPLEX_URL']}/health", timeout=3) as r:
                return r.status == 200
        except OSError:
            return False

    def load(self, model: str) -> bool:
        if self.model == model and self.model_proc and self.model_proc.poll() is None:
            return True
        self.kill(self.model_proc)
        self.model, self.model_proc = None, None
        self.wait_until(lambda: not port_in_use(self.ports["model"]), 60)
        # One model start per GPU at a time, after a free-memory check: two lanes loading at once
        # would both see the memory free.
        CLAIM_DIR.mkdir(parents=True, exist_ok=True)
        with open(CLAIM_DIR / f"gpu{self.gpu}.start", "w") as gl:
            fcntl.flock(gl, fcntl.LOCK_EX)
            waited = 0.0
            while gpu_free_gb(self.gpu) < self.args.lane_gb and not stop.is_set():
                if waited % 600 == 0:
                    self.log(f"waiting for {self.args.lane_gb} GB free on GPU {self.gpu} "
                             f"({gpu_free_gb(self.gpu):.1f} GB now)")
                time.sleep(30)
                waited += 30
            if stop.is_set():
                return False
            self.log(f"starting {model}")
            proc = self.spawn(["bash", str(HERE / "start_model.sh"), model,
                               str(self.ports["model"]), str(self.gpu)], f"model_{model}.log")
            ok = self.wait_until(self.health, 1800, proc)
        if not ok:
            self.kill(proc)
            if not stop.is_set():
                self.log(f"{model} failed to start, see {self.dir}/model_{model}.log")
            return False
        self.model, self.model_proc = model, proc
        return True

    def model_log_stats(self, model: str, offset: int) -> tuple[int, int, float | None]:
        """(new offset, slow frames, max frame wall ms from [timing]) since offset."""
        path = self.dir / f"model_{model}.log"
        with open(path, "rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
            end = f.tell()
        walls = [float(x) for x in TIMING_RE.findall(text)]
        return end, len(SLOW_RE.findall(text)), max(walls) if walls else None

    def run_provider(self, model: str, toolset: str):
        prov = pp(model, toolset)
        log_path = self.dir / f"model_{model}.log"
        offset = log_path.stat().st_size if log_path.exists() else 0
        self.log(f"run {prov} ({self.sched.missing(prov)} clips without a result)")
        cmd = (f'source "{FDB}/activate_fdb.sh" && exec python -u "{RUN_V3}" --provider {prov} '
               f'--toolset {toolset} --root_dir "{ROOT}"'
               + (f" --limit {self.args.limit}" if self.args.limit else "")
               + (" --force" if self.args.force else ""))
        t0 = time.time()
        p = self.spawn(["bash", "-c", cmd], f"run_{prov}.log")
        while p.poll() is None:          # not p.wait(): a provider runs for hours, stop must not
            if stop.is_set():
                self.kill(p, grace=10)   # the clip in flight is lost; its claim goes with it
                break
            time.sleep(1)
        rc = p.wait()
        self.procs.remove(p)
        if stop.is_set():
            self.log(f"{prov}: stopped")
            return
        _, slow, wall_max = self.model_log_stats(model, offset)
        last = ""
        with open(self.dir / f"run_{prov}.log", errors="replace") as f:
            for line in f:
                if line.startswith("🏁"):
                    last = line.strip()
        rec = {"provider": prov, "lane": self.k, "gpu": self.gpu, "rc": rc,
               "minutes": round((time.time() - t0) / 60, 1), "slow_frames": slow,
               "frame_wall_max_ms": wall_max, "summary": last}
        with open(LOGS / "summary.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.results.append(rec)
        warn = f"  !! {slow} slow frames: GPU shared too thinly?" if slow else ""
        self.log(f"{prov}: rc {rc}, {rec['minutes']} min, {last}{warn}")

    def run(self):
        try:
            self.start_infra()
            while not stop.is_set():
                pick = self.sched.next(self.model)
                if pick is None:
                    break
                model, toolset = pick
                if not self.load(model):
                    if not stop.is_set():
                        with self.sched.lock:
                            self.sched.failed_models.add(model)
                    continue
                self.run_provider(model, toolset)
            self.log("no work left")
        except Exception as e:  # noqa: BLE001 - one lane's failure must not take the others down
            self.log(f"FAILED: {e!r}")
        finally:
            for p in reversed(self.procs):
                self.kill(p, grace=10)


def main():
    default_models, known = load_models()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--gpus", default=None, help='GPU ids to use, e.g. "0 1" (default: every GPU)')
    ap.add_argument("--lanes-per-gpu", type=int, default=2,
                    help="max lanes per GPU (default 2; 3 measured at up to 66 ms per 80 ms frame)")
    ap.add_argument("--lane-gb", type=float, default=26,
                    help="GPU memory one lane needs: bf16 model ~19.5 GB + ASR ~4 GB (default 26)")
    ap.add_argument("--models", default=" ".join(default_models), help="keys of models.sh")
    ap.add_argument("--toolsets", default="all12 domain")
    ap.add_argument("--stages", default="infer eval")
    ap.add_argument("--limit", type=int, default=None, help="first N clips (smoke test)")
    ap.add_argument("--force", action="store_true", help="re-run clips that have results")
    ap.add_argument("--reverse", action="store_true",
                    help="walk the models from the last one (automatic next to a running bench_v3.sh)")
    ap.add_argument("--steal-min", type=int, default=8,
                    help="clips left before an idle lane loads another model to help (default 8)")
    ap.add_argument("--judge", default=None, help="passed to eval_v3.sh (local|api)")
    ap.add_argument("--judge-url", default=None, help="passed to eval_v3.sh")
    ap.add_argument("--dry-run", action="store_true", help="print the lane plan and exit")
    args = ap.parse_args()

    models, toolsets = args.models.split(), args.toolsets.split()
    for m in models:
        if m not in known:
            sys.exit(f"unknown model {m} (models.sh: {' '.join(sorted(known))})")
    for t in toolsets:
        if t not in TOOLSETS:
            sys.exit(f"unknown toolset {t}")
    stages = args.stages.split()
    providers = [pp(m, t) for m in models for t in toolsets]
    LOGS.mkdir(parents=True, exist_ok=True)

    if bench_sh_running() and not args.reverse:
        say("bench_v3.sh is running: walking the models from the last one to meet it in the middle")
        args.reverse = True
    if args.reverse:
        models = models[::-1]

    if "infer" in stages:
        if not ROOT.is_dir():
            sys.exit(f"no v3 data at {ROOT}: run bench_v3.sh once, or unzip it")
        for path, hint in ((LIVEKIT_BIN, "livekit/fetch_livekit_server.sh"), (LK_PY, "README")):
            if not path.exists():
                sys.exit(f"missing {path} (see {hint})")
        for srv, build in (("personaplex_srv", "build_server.sh"),
                           ("personaplex_srv_opt", "build_server_opt.sh")):
            used = bash_lines(f'source models.sh; for m in {" ".join(models)}; do pp_server $m; done')
            if srv in used and not (HERE / "server" / srv / "moshi" / "moshi" / "server.py").exists():
                subprocess.run(["bash", str(HERE / "server" / build)], check=True)

        # Lanes: per GPU, as many as its free memory holds (up to --lanes-per-gpu), then ports.
        gpus = [int(g) for g in args.gpus.split()] if args.gpus else all_gpus()
        plan = []
        for g in gpus:
            free = gpu_free_gb(g)
            n = max(0, min(args.lanes_per_gpu, int(free // args.lane_gb)))
            say(f"GPU {g}: {free:.1f} GB free -> {n} lane(s)")
            plan += [g] * n
        if not plan:
            sys.exit(f"no GPU has {args.lane_gb} GB free; nothing to run on")
        lanes, k = [], 0
        sched = Scheduler(models, toolsets, args.limit, args.force, args.steal_min)
        env = bench_env()
        for g in plan:
            while any(port_in_use(p) for p in lane_ports(k).values()):
                k += 1
            lanes.append(Lane(k, g, sched, env, args))
            k += 1
        say(f"{len(lanes)} lane(s): " + ", ".join(f"lane{l.k}@gpu{l.gpu}" for l in lanes)
            + f"; queue: {' '.join(pp(m, t) for m, t in sched.order)}")
        if args.dry_run:
            return

        def on_signal(signum, _frame):
            if stop.is_set():            # second Ctrl-C: don't wait for the graceful stop
                say("second signal: killing every lane process now")
                for lane in lanes:
                    for p in lane.procs:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                os._exit(130)
            say(f"signal {signum}: stopping the lanes (Ctrl-C again to kill at once)")
            stop.set()
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

        for i, lane in enumerate(lanes):
            lane.start()
            time.sleep(2 if i + 1 < len(lanes) else 0)
        while any(lane.is_alive() for lane in lanes):
            time.sleep(1)
        if stop.is_set():
            sys.exit(130)

        rows = sorted((r for lane in lanes for r in lane.results), key=lambda r: r["provider"])
        say("done: provider / lane / minutes / slow frames / max frame ms / result")
        for r in rows:
            say(f"  {r['provider']:34s} lane{r['lane']}@gpu{r['gpu']} {r['minutes']:6.1f} "
                f"{r['slow_frames']:5d} {r['frame_wall_max_ms'] or '-':>6} {r['summary']}")
        if sum(r["slow_frames"] for r in rows):
            say("WARNING: slow frames above: those runs fell behind real time; re-run them with "
                "fewer --lanes-per-gpu (delete their result files or use --force)")

    if "eval" in stages:
        while (others := runv3_procs()) and not stop.is_set():
            say(f"waiting for {len(others)} other run_v3.py ({', '.join(sorted({p for _, p, _ in others}))})"
                " to finish before the eval")
            time.sleep(300)
        gpus = [int(g) for g in args.gpus.split()] if args.gpus else all_gpus()
        gpu = max(gpus, key=gpu_free_gb)
        cmd = ["bash", str(HERE / "eval_v3.sh"), "--gpu", str(gpu)]
        if args.judge:
            cmd += ["--judge", args.judge]
        if args.judge_url:
            cmd += ["--judge-url", args.judge_url]
        say(f"eval on GPU {gpu}: {' '.join(providers)}")
        ev = subprocess.Popen(cmd + providers)
        try:
            sys.exit(ev.wait())
        except KeyboardInterrupt:
            # Ctrl-C reached eval_v3.sh too (same process group); let it stop its judge rather
            # than killing it mid-cleanup, which would orphan the judge on the GPU.
            say("stopping the eval (its judge is shut down first)")
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            sys.exit(ev.wait() or 130)


if __name__ == "__main__":
    main()
