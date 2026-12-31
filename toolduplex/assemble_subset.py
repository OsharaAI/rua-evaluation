#!/usr/bin/env python3
"""Assemble the human-read benchmark clips from recorded takes (run where the original WAVs are).

    python3 assemble_subset.py \
        --segments segments.csv --manifest manifest.csv \
        --takes takes/ --data $PROJECT_ROOT/personaplex-finetuning/dataset \
        --json-root $PROJECT_ROOT/personaplex-finetuning/dataset \
        --out human_v1/

Inputs
  takes/<speaker>/<clip_id>__sNN.wav   one take per user segment (any PCM WAV: 16/24/32-bit, any rate,
                                       mono or stereo; stereo is averaged to mono)
  takes/<speaker>/roomtone.wav         >= 5 s of the room with nobody speaking (same device, same place)

Outputs (under --out)
  clips/<clip_id>.wav    24 kHz, 16-bit stereo; LEFT = original reference agent channel, RIGHT = human user
  clips/<clip_id>.json   the original clip JSON with times remapped, the user's words retimed to the takes
                         ("user_word_times": "approx" until forced alignment is re-run) and a "human" block
  test_human.jsonl       manifest rows in the original format (path replaced, human_read=true), so the
                         existing evaluation scripts run unchanged
  qc.csv                 one row per take: duration ratio, clipping, SNR, placement shift, status
  missing.txt            takes that were expected but not found (the clip is skipped)

Placement rule. Each take is trimmed to its speech (50 ms margin), normalised to -24 dBFS RMS over speech
(peak capped at -1 dBFS) and placed at the original segment's start time. If it runs past the next user
segment's start (minus 150 ms), the overflow is inserted as silence into BOTH channels at the first point
after the segment where the reference agent is silent, so every later word, call and result moves by the
same amount and the two channels stay aligned. The user channel carries the speaker's room tone at its
recorded level between takes, so it is never digitally silent (as in the synthetic clips).
"""
import argparse, csv, json, math, os, wave
import numpy as np

SR = 24000
MIN_GAP = 0.15
TARGET_RMS_DB, PEAK_DB = -24.0, -1.0


# ---------------------------------------------------------------- audio io
def read_wav(path):
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    return x.reshape(-1, ch), sr


def write_wav(path, stereo):
    y = np.clip(stereo, -1.0, 1.0)
    y = (y * 32767.0).round().astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(y.shape[1]); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(y.tobytes())


def resample(x, sr_in, sr_out=SR):
    """FFT resampling of a short mono signal (takes are a few seconds, so this is cheap and exact enough)."""
    if sr_in == sr_out:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    X = np.fft.rfft(x)
    m = n_out // 2 + 1
    Y = np.zeros(m, dtype=complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    return (np.fft.irfft(Y, n_out) * (n_out / len(x))).astype(np.float32)


# ---------------------------------------------------------------- take processing
def frame_db(x, hop):
    n = len(x) // hop
    if n == 0:
        return np.array([-120.0])
    f = x[: n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def trim_and_measure(x):
    hop = SR // 100                                   # 10 ms frames
    db = frame_db(x, hop)
    floor = np.percentile(db, 10)
    speech = db > max(floor + 12.0, -55.0)
    if not speech.any():
        return None, {"snr_db": 0.0, "speech_s": 0.0}
    i0, i1 = np.argmax(speech), len(speech) - np.argmax(speech[::-1])
    pad = 5                                           # 50 ms
    a, b = max(0, (i0 - pad) * hop), min(len(x), (i1 + pad) * hop)
    sp_db = db[speech]
    snr = float(np.mean(sp_db) - floor)
    return x[a:b], {"snr_db": round(snr, 1), "speech_s": round(speech.sum() * hop / SR, 2)}


def normalise(y):
    hop = SR // 100
    db = frame_db(y, hop)
    sp = db > (db.max() - 30)
    rms = np.sqrt(np.mean(y[: len(db) * hop].reshape(len(db), hop)[sp] ** 2)) + 1e-9
    g = 10 ** (TARGET_RMS_DB / 20) / rms
    peak = np.abs(y).max() * g
    if peak > 10 ** (PEAK_DB / 20):
        g *= 10 ** (PEAK_DB / 20) / peak
    return y * g, g


# ---------------------------------------------------------------- time map
class TimeMap:
    """Maps an original time to the assembled time, given silences inserted at original times."""
    def __init__(self):
        self.ins = []                                  # (orig_time, seconds)

    def add(self, t, sec):
        self.ins.append((t, sec)); self.ins.sort()

    def __call__(self, t):
        return t + sum(s for t0, s in self.ins if t0 <= t)


def agent_silent_point(agent_words, t0, t_limit):
    """First time >= t0 (and < t_limit) at which no agent word is being spoken."""
    t = t0
    for s, e in sorted(agent_words):
        if e <= t:
            continue
        if s > t:
            break
        t = e                                          # inside a word: move to its end
    return t if t < t_limit else None


def splice(channel, ins):
    """Insert silence (zeros) into an original channel at the given original times."""
    out, prev = [], 0
    for t, sec in sorted(ins):
        i = min(len(channel), int(round(t * SR)))
        out += [channel[prev:i], np.zeros(int(round(sec * SR)), np.float32)]
        prev = i
    out.append(channel[prev:])
    return np.concatenate(out)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="segments.csv")
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--takes", default="takes")
    ap.add_argument("--data", required=True, help="dir containing inhouse_v7/ and inhouse_v8/ (test.jsonl, clips/)")
    ap.add_argument("--json-root", default=None, help="where clips/<id>.json live (default: --data)")
    ap.add_argument("--out", default="human_v1")
    a = ap.parse_args()
    jroot = a.json_root or a.data
    os.makedirs(f"{a.out}/clips", exist_ok=True)

    segs = {}
    for r in csv.DictReader(open(a.segments)):
        segs.setdefault(r["clip_id"], []).append(r)
    man = {r["clip_id"]: r for r in csv.DictReader(open(a.manifest))}
    rows = {}
    for sub, fn in (("inhouse_v7", "test.jsonl"), ("inhouse_v8", "test_new.jsonl")):
        p = f"{a.data}/{sub}/{fn}"
        if os.path.exists(p):
            for l in open(p):
                r = json.loads(l); rows[os.path.basename(r["path"])[:-4]] = r

    qc, missing, out_rows = [], [], []
    for cid, m in man.items():
        spk = m["speaker"]
        S = sorted(segs[cid], key=lambda r: int(r["seg"]))
        takes = [f"{a.takes}/{spk}/{r['take_file']}" for r in S]
        miss = [t for t in takes if not os.path.exists(t)]
        if miss:
            missing += miss
            continue
        sub = "inhouse_v7" if cid.startswith("v7__") else "inhouse_v8"
        d = json.load(open(f"{jroot}/{sub}/clips/{cid}.json"))
        orig, sr = read_wav(m["source_wav"] if os.path.exists(m["source_wav"]) else f"{a.data}/{sub}/clips/{cid}.wav")
        if orig.shape[1] < 2:
            raise ValueError(f"{cid}: expected a stereo source clip")
        left = resample(orig[:, 0], sr)                 # reference agent channel
        agent_words = [(s, e) for w, (s, e), spk_ in d["alignments"] if spk_ != "SPEAKER_USER"]

        # process takes
        proc = []
        for r, t in zip(S, takes):
            x, tsr = read_wav(t)
            x = resample(x.mean(1), tsr)
            clip_frac = float(np.mean(np.abs(x) >= 0.999))
            y, info = trim_and_measure(x)
            if y is None:
                proc.append(None)
                qc.append({"clip_id": cid, "take": r["take_file"], "status": "NO_SPEECH"})
                continue
            y, gain = y, 1.0  # takes_clean already loudness-matched
            proc.append((r, y, info, clip_frac))

        # placement, with overflow insertions
        tm = TimeMap()
        placed = []
        for k, p in enumerate(proc):
            if p is None:
                continue
            r, y, info, clip_frac = p
            s0, e0 = float(r["start_s"]), float(r["end_s"])
            dur = len(y) / SR
            nxt = float(S[k + 1]["start_s"]) if k + 1 < len(S) else None
            shift = 0.0
            if nxt is not None:
                overflow = (s0 + dur + MIN_GAP) - nxt
                if overflow > 0:
                    t_ins = agent_silent_point(agent_words, e0, nxt)
                    if t_ins is None:                  # agent talks throughout: cut at a word boundary
                        ends = [e for _, e in agent_words if e0 <= e < nxt]
                        t_ins = min(ends) if ends else nxt
                    tm.add(t_ins, overflow)
                    shift = overflow
            placed.append((r, y, s0))
            ratio = dur / max(1e-3, e0 - s0)
            status = "OK"
            if clip_frac > 1e-4: status = "CLIPPING"
            elif info["snr_db"] < 20: status = "LOW_SNR"
            elif not (0.5 <= ratio <= 2.0): status = "CHECK_LENGTH"
            qc.append({"clip_id": cid, "take": r["take_file"], "speaker": spk, "type": r["type"],
                       "orig_s": round(e0 - s0, 2), "take_s": round(dur, 2), "ratio": round(ratio, 2),
                       "snr_db": info["snr_db"], "clipped_frac": round(clip_frac, 6),
                       "inserted_s": round(shift, 3), "status": status, "must_hear": r["must_hear"]})

        left2 = splice(left, tm.ins)
        n = len(left2)
        right = np.zeros(n, np.float32)
        rt_path = f"{a.takes}/{spk}/roomtone.wav"
        if os.path.exists(rt_path):
            rt, rsr = read_wav(rt_path)
            rt = resample(rt.mean(1), rsr)
            if len(rt):
                right += np.resize(rt, n)              # loop the room tone at its recorded level
        for r, y, s0 in placed:
            i = int(round(tm(s0) * SR))
            j = min(n, i + len(y))
            if i < n:
                right[i:j] += y[: j - i]
        write_wav(f"{a.out}/clips/{cid}.wav", np.stack([left2, right], 1))

        # remap the clip JSON
        new = dict(d)
        al = []
        seg_of_word = {}
        for r in S:
            s0, e0 = float(r["start_s"]), float(r["end_s"])
            for idx, (w, (s, e), spk_) in enumerate(d["alignments"]):
                if spk_ == "SPEAKER_USER" and s0 - 1e-6 <= s and e <= e0 + 1e-6:
                    seg_of_word[idx] = r
        take_len = {r["take_file"]: len(y) / SR for r, y, _ in placed}
        for idx, (w, (s, e), spk_) in enumerate(d["alignments"]):
            if idx in seg_of_word and seg_of_word[idx]["take_file"] in take_len:
                r = seg_of_word[idx]; s0, e0 = float(r["start_s"]), float(r["end_s"])
                L = take_len[r["take_file"]]; f = L / max(1e-3, e0 - s0)
                ns, ne = tm(s0) + (s - s0) * f, tm(s0) + (e - s0) * f
                al.append([w, [round(ns, 3), round(ne, 3)], spk_])
            else:
                al.append([w, [round(tm(s), 3), round(tm(e), 3)], spk_])
        new["alignments"] = al
        for act in new.get("actions") or []:
            if isinstance(act.get("time"), (int, float)):
                act["time"] = round(tm(act["time"]), 3)
        new["human"] = {"speaker": spk, "takes": [r["take_file"] for r in S],
                        "insertions": [[round(t, 3), round(s, 3)] for t, s in tm.ins],
                        "user_word_times": "approx", "source_clip": m["source_wav"]}
        json.dump(new, open(f"{a.out}/clips/{cid}.json", "w"))
        row = dict(rows.get(cid, {"bucket": m["bucket"]}))
        row.update({"path": os.path.abspath(f"{a.out}/clips/{cid}.wav"), "duration": n / SR,
                    "human_read": True, "speaker": spk, "stratum": "unseen"})
        out_rows.append(row)

    with open(f"{a.out}/test_human.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    if qc:
        keys = sorted({k for q in qc for k in q}, key=lambda k: list(qc[-1]).index(k) if k in qc[-1] else 99)
        with open(f"{a.out}/qc.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(qc)
    open(f"{a.out}/missing.txt", "w").write("\n".join(missing))
    bad = sum(1 for q in qc if q.get("status") != "OK")
    print(f"assembled {len(out_rows)} clips; {len(qc)} takes, {bad} flagged in qc.csv; {len(missing)} takes missing")


if __name__ == "__main__":
    main()
