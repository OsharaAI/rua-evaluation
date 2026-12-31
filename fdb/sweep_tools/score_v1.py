"""Score FDB v1.0 generations with the upstream scripts, unmodified, and tabulate them.

Layout (gen_fdb_batched.py / gen_fdb_opt.py --version v1.0):
    <root>/<model>/<subset>/<id>/{output.wav, input.wav, pause.json | turn_taking.json | ...}

Stages (resumable; run in the FDB env, `source activate_fdb.sh`):
  asr     get_transcript/asr.py --task default | user_interruption (crops after the interruption),
          only for subsets with an output.wav that has no output.json yet
  eval    evaluation/evaluate.py --task <task> per subset, run from evaluation/ (backchannel reads
          ./icc_gt_distribution.json); stdout -> <root>/<model>/eval/<subset>.log. user_interruption
          calls the judge as "gpt-4-turbo" via OPENAI_BASE_URL / OPENAI_API_KEY.
  report  parse the logs -> <root>/<model>/metrics.json, and <root>/compare.{md,json} over every
          model in <root> that has metrics (previous compare.md is kept as compare.md.bak-<time>)

The upstream user_interruption evaluator skips a sample silently when the judge reply has no
parseable rating; `ui_judge_fallbacks` = turns taken minus rating.json files counts those.

    python sweep_tools/score_v1.py --root bench_runs/personaplex_v1.0 --stages asr eval report v5_step2934 ...
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_sets import V10_TASKS  # noqa: E402

FDB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = os.path.join(FDB, "v1_v1.5")
NUM = r"([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))"

# Published PersonaPlex row, v1_v1.5/README.md (FDB v1.0 table).
PUBLISHED = {"syn_pause_tor": 0.584, "candor_pause_tor": 0.662, "bc_tor": 0.327, "bc_freq": 0.025,
             "bc_jsd": 0.649, "turn_tor": 0.992, "turn_latency": 0.070, "ui_tor": 1.000,
             "ui_rating": 4.210, "ui_latency": 0.400}
COLS = [("syn_pause_tor", "pause TOR synth ↓"), ("candor_pause_tor", "pause TOR candor ↓"),
        ("bc_tor", "backch. TOR ↓"), ("bc_freq", "backch. freq ↑"), ("bc_jsd", "backch. JSD ↓"),
        ("turn_tor", "turn-take TOR ↑"), ("turn_latency", "turn-take lat. s ↓"),
        ("ui_tor", "interrupt TOR ↑"), ("ui_rating", "interrupt judge 0-5 ↑"),
        ("ui_latency", "interrupt lat. s ↓"), ("ui_judge_fallbacks", "judge fallbacks")]


def ids(d):
    return [x for x in glob.glob(os.path.join(d, "*")) if os.path.isdir(x)]


def stage_asr(mdir):
    for sub, (_, asr_task) in V10_TASKS.items():
        d = os.path.join(mdir, sub)
        if not os.path.isdir(d):
            print(f"[asr] {d}: missing, skipped", flush=True)
            continue
        todo = [x for x in ids(d) if os.path.exists(os.path.join(x, "output.wav"))
                and not os.path.exists(os.path.join(x, "output.json"))]
        print(f"[asr] {d}: {len(todo)} to transcribe", flush=True)
        if todo:
            subprocess.run([sys.executable, "-u", "asr.py", "--root_dir", d, "--task", asr_task],
                           cwd=os.path.join(V1, "get_transcript"), check=True)


def stage_eval(mdir, force):
    os.makedirs(os.path.join(mdir, "eval"), exist_ok=True)
    for sub, (task, _) in V10_TASKS.items():
        d = os.path.join(mdir, sub)
        log = os.path.join(mdir, "eval", f"{sub}.log")
        if not os.path.isdir(d):
            continue
        if not force and os.path.exists(log) and "[Result]" in open(log, errors="replace").read():
            print(f"[eval] {sub}: done", flush=True)
            continue
        if task == "user_interruption":  # stale ratings would hide fallbacks of this run
            for f in glob.glob(os.path.join(d, "*", "rating.json")):
                os.remove(f)
        print(f"[eval] {sub}: evaluate.py --task {task}", flush=True)
        with open(log + ".partial", "w") as f:
            rc = subprocess.run([sys.executable, "-u", "evaluate.py", "--task", task, "--root_dir", d],
                                cwd=os.path.join(V1, "evaluation"), stdout=f, stderr=subprocess.STDOUT).returncode
        os.replace(log + ".partial", log)
        if rc:
            print(f"[eval] {sub}: exit {rc}, see {log}", flush=True)


def grab(text, label):
    m = re.findall(re.escape(label) + r"\s*" + NUM, text)
    return float(m[-1]) if m else None


def parse(mdir):
    m = {}
    for sub, (task, _) in V10_TASKS.items():
        log = os.path.join(mdir, "eval", f"{sub}.log")
        if not os.path.exists(log):
            continue
        t = open(log, errors="replace").read()
        if task == "pause_handling":
            m["syn_pause_tor" if sub.startswith("synthetic") else "candor_pause_tor"] = grab(t, "Average take turn:")
        elif task == "smooth_turn_taking":
            m["turn_tor"] = grab(t, "Average take turn:")
            m["turn_latency"] = grab(t, "Average latency:")
        elif task == "backchannel":
            m["bc_jsd"] = grab(t, "JSD - Mean:")
            m["bc_tor"] = grab(t, "TOR - Mean:")
            m["bc_freq"] = grab(t, "Frequency - Mean:")
        elif task == "user_interruption":
            m["ui_rating"] = grab(t, "Average rating:")
            m["ui_tor"] = grab(t, "Average take turn:")
            m["ui_latency"] = grab(t, "Average latency:")
            d = os.path.join(mdir, sub)
            n = len(ids(d))
            rated = len(glob.glob(os.path.join(d, "*", "rating.json")))
            if m["ui_tor"] is not None:
                m["ui_judge_fallbacks"] = int(round(m["ui_tor"] * n)) - rated
            m["ui_n"], m["ui_rated"] = n, rated
    m["n"] = {sub: len(ids(os.path.join(mdir, sub))) for sub in V10_TASKS
              if os.path.isdir(os.path.join(mdir, sub))}
    return m


def fmt(v, nd=3):
    if v is None:
        return "–"
    return str(v) if isinstance(v, int) else f"{v:.{nd}f}"


def report(root):
    models = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(root, "*", "eval")))
    allm = {}
    for name in models:
        m = parse(os.path.join(root, name))
        with open(os.path.join(root, name, "metrics.json"), "w") as f:
            json.dump(m, f, indent=1)
        allm[name] = m
    L = ["### FDB v1.0 (turn-taking), PersonaPlex\n",
         "| model | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|",
         "| *published PersonaPlex (README)* | " + " | ".join(fmt(PUBLISHED.get(k)) for k, _ in COLS) + " |"]
    for name, m in allm.items():
        L.append(f"| {name} | " + " | ".join(fmt(m.get(k)) for k, _ in COLS) + " |")
    L.append("\nTOR = turn-over rate. Judge = local Qwen3.5-27B-FP8 served as gpt-4-turbo unless the run "
             "used --judge api; the published row used the real GPT judge. Published row prompts match "
             "(fdb_sets.py); its voice and sampling seed do not.")
    md = os.path.join(root, "compare.md")
    if os.path.exists(md):
        shutil.copy(md, f"{md}.bak-{time.strftime('%Y%m%d_%H%M%S')}")
    with open(md, "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(root, "compare.json"), "w") as f:
        json.dump({"published_personaplex": PUBLISHED, "models": allm}, f, indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--stages", nargs="+", default=["asr", "eval", "report"])
    ap.add_argument("--force", action="store_true", help="re-run evaluators that already have a result")
    ap.add_argument("models", nargs="*")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    for name in a.models:
        mdir = os.path.join(root, name)
        if "asr" in a.stages:
            stage_asr(mdir)
        if "eval" in a.stages:
            stage_eval(mdir, a.force)
    if "report" in a.stages:
        report(root)


if __name__ == "__main__":
    main()
