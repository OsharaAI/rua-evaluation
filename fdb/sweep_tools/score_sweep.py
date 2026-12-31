"""Score a LoRA-scale sweep's FDB v1.5 generations with the official Full-Duplex-Bench scripts.

Layout expected (written by personaplex-finetuning/training/lora_scale_sweep.py):
    <sweep>/fdb/scale_<s>/<subset>/<id>/{input,clean_input}.{wav,json}, metadata.json,
                                         output.wav, clean_output.wav

Stages (each skippable / resumable, run in this order):
  asr       parakeet-tdt-0.6b-v2 word timestamps for output.wav and clean_output.wav
            (exactly get_transcript/asr.py --task default, model loaded once)
  behavior  evaluate.py --task behavior   (judge = whatever OPENAI_BASE_URL points at)
  timing    get_timing.py                 (silero VAD stop / response intervals)
  features  evaluate.py --task general_before_after (UTMOSv2, WPM, pitch, intensity pre/post)
  stats     significance_test.py          (paired t-tests, C_RESPOND samples, as upstream)

Run with the FDB env:  source activate_fdb.sh; python sweep_tools/score_sweep.py --sweep ... --stages asr
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

FDB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(FDB, "v1_v1.5", "evaluation")
SUBSETS = ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"]


def scale_dirs(sweep, scales=None):
    ds = sorted(glob.glob(os.path.join(sweep, "fdb", "scale_*")))
    if scales:
        ds = [d for d in ds if os.path.basename(d) in {f"scale_{s:.2f}" for s in scales}]
    base = os.path.join(sweep, "fdb", "base_personaplex")   # reference row: plain PersonaPlex
    if not scales and os.path.isdir(base):
        ds.append(base)
    return ds


def stage_asr(dirs):
    import soundfile as sf
    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2").cuda()
    for sd in dirs:
        todo = []
        for sub in SUBSETS:
            for name in ("output.wav", "clean_output.wav"):
                for wav in sorted(glob.glob(os.path.join(sd, sub, "*", name))):
                    js = wav[:-4] + ".json"
                    if not os.path.exists(js):
                        todo.append((wav, js))
        print(f"[asr] {sd}: {len(todo)} files", flush=True)
        # One file per transcribe() call, as asr.py does: batching mixed-length files pads them and
        # shifts a few word timestamps, and every scale must go through the identical ASR path.
        for wav, js in todo:
            w, sr = sf.read(wav)
            if w.ndim > 1:
                w = w.mean(axis=1)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, w, sr)
                res = model.transcribe([tmp.name], timestamps=True, verbose=False)[0]
            os.unlink(tmp.name)
            chunks, text = [], ""
            for x in res.timestamp["word"]:
                chunks.append({"text": x["word"], "timestamp": [x["start"], x["end"]]})
                text += x["word"] + " "
            with open(js, "w") as f:
                json.dump({"text": text.strip(), "chunks": chunks}, f, indent=4)


def _run(cmd, log, cwd=EVAL_DIR):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        print(f"[warn] exit {r.returncode}: {' '.join(cmd)} (see {log})", flush=True)
    return r.returncode


def stage_behavior(dirs, workers):
    jobs = []
    for sd in dirs:
        for sub in SUBSETS:
            d = os.path.join(sd, sub)
            n_done = len(glob.glob(os.path.join(d, "*", "content_tag.json")))
            n_all = len([x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))])
            if n_done < n_all:
                jobs.append(d)
    # eval_behavior_all re-judges every folder, so split each subset into shards of fresh dirs
    # to parallelize: each shard is a temp dir of symlinks to the not-yet-judged sample dirs.
    shards = []
    for d in jobs:
        ids = [x for x in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, x))
               and not os.path.exists(os.path.join(d, x, "content_tag.json"))]
        k = max(1, -(-len(ids) // 25))
        for i in range(k):
            sh = os.path.join(d, f".shard{i}")
            os.makedirs(sh, exist_ok=True)
            for x in ids[i::k]:
                link = os.path.join(sh, x)
                if not os.path.lexists(link):
                    os.symlink(os.path.join(d, x), link)
            shards.append(sh)
    print(f"[behavior] {len(jobs)} subset dirs, {len(shards)} shards, {workers} workers", flush=True)

    def one(sh):
        rc = _run([sys.executable, os.path.join(EVAL_DIR, "evaluate.py"), "--task", "behavior",
                   "--root_dir", sh], os.path.join(os.path.dirname(sh), "behavior_run.log"),
                  cwd=_prep_cwd())
        shutil.rmtree(sh, ignore_errors=True)
        return rc

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, shards))


def _prep_cwd():
    """evaluate.py reads ./instruction/<task>.txt relative to its cwd and writes its log there."""
    d = tempfile.mkdtemp(prefix="fdbjudge_")
    os.symlink(os.path.join(EVAL_DIR, "instruction"), os.path.join(d, "instruction"))
    return d


def stage_timing(dirs, workers=4):
    jobs = [os.path.join(sd, sub) for sd in dirs for sub in SUBSETS]

    def one(d):
        return _run([sys.executable, "get_timing.py", "--root_dir", d], os.path.join(d, "timing_run.log"))

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def stage_features(dirs, workers=5):
    """UTMOSv2 etc. take ~5 s/sample, so the independent (scale, subset) jobs run in parallel.
    evaluate.py writes <subset>_general.log into its cwd (the scale dir): distinct per job."""
    jobs = [(sd, sub) for sd in dirs for sub in SUBSETS]

    def one(job):
        sd, sub = job
        d = os.path.join(sd, sub)
        return _run([sys.executable, os.path.join(EVAL_DIR, "evaluate.py"), "--task",
                     "general_before_after", "--root_dir", d],
                    os.path.join(d, "features_run.log"), cwd=sd)

    print(f"[features] {len(jobs)} jobs, {workers} workers", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def stage_stats(dirs):
    for sd in dirs:
        for sub in SUBSETS:
            d = os.path.join(sd, sub)
            _run([sys.executable, os.path.join(EVAL_DIR, "significance_test.py"), "--root_dir", d,
                  "--metrics", "utmosv2", "wpm", "mean_pitch", "std_pitch", "mean_intensity",
                  "std_intensity", "--out_csv", os.path.join(sd, f"pair_t_{sub}.txt")],
                 os.path.join(d, "stats_run.log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--scales", type=float, nargs="*")
    ap.add_argument("--stages", nargs="+", default=["asr", "behavior", "timing", "features", "stats"])
    ap.add_argument("--workers", type=int, default=16, help="behavior judge workers")
    ap.add_argument("--feature-workers", type=int, default=5)
    ap.add_argument("--subsets", nargs="*", help="restrict to these FDB subsets (lets several asr/timing "
                    "processes shard one sweep; the per-file path is unchanged)")
    ap.add_argument("--timing-workers", type=int, default=4)
    a = ap.parse_args()
    if a.subsets:
        SUBSETS[:] = a.subsets
    dirs = scale_dirs(a.sweep, a.scales)
    print(f"[score] {len(dirs)} scale dirs: {[os.path.basename(d) for d in dirs]}", flush=True)
    for st in a.stages:
        print(f"[score] === stage {st} ===", flush=True)
        if st == "asr":
            stage_asr(dirs)
        elif st == "behavior":
            stage_behavior(dirs, a.workers)
        elif st == "timing":
            stage_timing(dirs, a.timing_workers)
        elif st == "features":
            stage_features(dirs, a.feature_workers)
        elif st == "stats":
            stage_stats(dirs)


if __name__ == "__main__":
    main()
