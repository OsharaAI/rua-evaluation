"""run_v3.py -> v3 evaluators -> compare_v3.py on real clips, without GPU or LiveKit (FDB env).

lk_client.py is replaced by a fake that writes a tone where the agent "speaks", logs the
scenario's expected tool calls (one clip with a wrong argument, one with a missing call) the way
pp_agent.py does, and the agent's rooms records; parakeet is replaced by fixed word timings.
Everything else is the real code: upstream process_single, evaluate_tool_calls /
evaluate_pass_rate without the LLM judge (exact match), compare_v3.

    cd v3_personaplex && source ../activate_fdb.sh && CUDA_VISIBLE_DEVICES= python -m unittest tests.test_runner -v
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
FDB = BENCH.parent
DATA = FDB / "data" / "fdb_dataset" / "v3.0" / "fdb_v3_data_released"
CLIPS = ("travel_01_62a885d5b6af18b3d4579e1b",            # 1 call, logged right
         "ecommerce_25_65e8cf8f4c7424fa062e54a3",         # 3 calls, one argument wrong
         "housing_01_62a885d5b6af18b3d4579e1b")           # its calls minus the last one
TOOL_LOG = Path("/tmp/agent_tool_calls.log")              # hardcoded in run_tool_benchmark.py

FAKE_CLIENT = r'''
import argparse, json, os, sys, time, wave
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("-i"); p.add_argument("-o"); p.add_argument("--room")
a = p.parse_args()
with wave.open(a.i) as w:
    dur = w.getnframes() / w.getframerate()
sr = 24000
pcm = np.zeros(int(dur * sr), dtype=np.int16)
t = np.arange(int(2 * sr)) / sr
pcm[int(4.5 * sr):int(6.5 * sr)] = (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)
with wave.open(a.o, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
start = time.time()
calls = json.loads(os.environ["FAKE_CALLS"])[os.path.basename(os.path.dirname(a.i))]
with open("/tmp/agent_tool_calls.log", "a") as f:
    for k, c in enumerate(calls):
        f.write(json.dumps({"room": a.room, "call": {"function": c["function"], "args": c["args"],
                "timestamp_start": start + 3.5 + k, "timestamp_end": start + 3.6 + k}}) + "\n")
with open(os.environ["FDB_V3_ROOMS_LOG"], "a") as f:
    f.write(json.dumps({"room": a.room, "event": "started", "tools": ["x"], "handshake_s": 1.5,
                        "prompt": "p" * 42}) + "\n")
    f.write(json.dumps({"room": a.room, "event": "closed", "unanswered_calls": 0}) + "\n")
print(f"READY_WAIT_S: 1.250\nSTREAM_START_TIME: {start}\nCAPTURE_WRITTEN_S: {dur:.3f}\nCAPTURE_DRIFT_S: 0.000")
'''


def fake_asr(_model, audio_path):
    if "input" in Path(audio_path).name:
        words = [("could", 1.0, 1.4), ("you", 1.4, 1.6), ("help", 1.6, 3.0)]
    else:
        words = [("sure", 4.5, 4.9), ("done", 5.0, 5.5)]
    return {"text": " ".join(w for w, _, _ in words),
            "chunks": [{"text": w, "timestamp": [s, e]} for w, s, e in words]}


class RunnerTest(unittest.TestCase):
    PROVIDER = "pp_unittest_all12"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fdbv3_test_"))
        self.root = self.tmp / "data"
        bench = json.loads((FDB / "v3" / "benchmark_data_v2.json").read_text())["scenarios"]
        by_id = {s["id"]: s for s in bench}
        calls = {}
        for clip in CLIPS:
            (self.root / clip).mkdir(parents=True)
            for f in ("input.wav", "metadata.json"):
                shutil.copy(DATA / clip / f, self.root / clip / f)
            exp = [dict(c) for c in by_id[clip.rsplit("_", 1)[0]]["expected_tool_calls"]]
            if clip.startswith("ecommerce_25"):
                exp[0] = {"function": "track_order", "args": {"order_id": "DOG"}}
            if clip.startswith("housing_01"):
                exp = exp[:-1] or [{"function": "book_flight", "args": {"passenger_name": "x"}}]
            calls[clip] = exp
        self.calls = calls
        (self.tmp / "fake_client.py").write_text(FAKE_CLIENT)
        os.environ["FAKE_CALLS"] = json.dumps(calls)
        os.environ["FDB_V3_ROOMS_LOG"] = str(self.tmp / "rooms.jsonl")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_runner(self):
        sys.path.insert(0, str(BENCH))
        import run_v3
        run_v3.ROOMS_LOG = Path(os.environ["FDB_V3_ROOMS_LOG"])
        run_v3.LK_PYTHON = sys.executable
        run_v3.CLIENT = self.tmp / "fake_client.py"
        run_v3.rtb.load_asr_model = lambda: None
        run_v3.rtb.run_asr = fake_asr
        sys.argv = ["run_v3.py", "--provider", self.PROVIDER, "--toolset", "all12",
                    "--root_dir", str(self.root)]
        with self.assertRaises(SystemExit) as cm:
            run_v3.main()
        return cm.exception.code

    def test_end_to_end(self):
        self.assertEqual(self.run_runner(), 0)
        for clip in CLIPS:
            res = json.loads((self.root / clip / f"result_{self.PROVIDER}.json").read_text())
            self.assertEqual(res["status"], "completed")
            got = [(c["function"], c["args"]) for c in res["actual_tool_calls"]]
            self.assertEqual(got, [(c["function"], c["args"]) for c in self.calls[clip]])
            first = res["actual_tool_calls"][0]
            self.assertAlmostEqual(first["timestamp_start"], 3.5, delta=0.05)  # relative to stream
            self.assertEqual(res["user_speech_end_rel"], 3.0)
            self.assertAlmostEqual(res["perceived_total_latency"], 1.5, places=3)
            b = res["bench"]
            self.assertEqual((b["toolset"], b["handshake_s"], b["prompt_chars"]), ("all12", 1.5, 42))
            self.assertTrue(b["agent_closed"])
            self.assertEqual(b["client"]["ready_wait_s"], 1.25)
            self.assertGreater(res["latency"]["first_speech_s"], 4.0)   # the tone at 4.5 s

        out = self.tmp / "reports" / self.PROVIDER
        out.mkdir(parents=True)
        env = {**os.environ, "OPENAI_API_KEY": "unused-no-llm"}
        for mod, rep in (("evaluate_tool_calls", "evaluation_report.json"),
                         ("evaluate_pass_rate", "pass_rate_report.json")):
            r = subprocess.run([sys.executable, str(BENCH / "run_eval.py"), mod,
                                "--benchmark", str(FDB / "v3" / "benchmark_data_v2.json"),
                                "--results-dir", str(self.root), "--provider", self.PROVIDER,
                                "--output", str(out / rep)], cwd=FDB / "v3", env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        pr = json.loads((out / "pass_rate_report.json").read_text())
        self.assertEqual((pr["total_scenarios"], pr["passed"]), (3, 1))
        ev = json.loads((out / "evaluation_report.json").read_text())
        self.assertEqual(ev["total_scenarios"], 3)
        self.assertLess(ev["by_metric"]["tool_selection_acc"], 1.0)     # the missing call
        self.assertLess(ev["by_metric"]["argument_acc"], 1.0)           # DOG != CAT
        r = subprocess.run([sys.executable, str(BENCH / "compare_v3.py"), "--root",
                            str(self.tmp / "reports"), self.PROVIDER], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"| {self.PROVIDER} | 3 | 33.3% |", r.stdout)
        print("\n" + r.stdout)


if __name__ == "__main__":
    unittest.main()
