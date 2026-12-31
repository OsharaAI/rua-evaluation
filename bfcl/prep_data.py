"""Spoken BFCL v3 -> 24 kHz WAVs + one manifest for the PersonaPlex runner.

Reads the five spoken BFCL v3 parquet splits (16 kHz audio), resamples every question to 24 kHz
(Mimi's rate) with soxr (VHQ), and renders each record's tools into the system prompt in exactly
the layout the v6 training data used: the glaive intro line followed by each tool's JSON, with
BFCL's schema types normalised by the datagen's own `normalize_schema` (e.g. "dict" -> "object",
"float" -> "number"). Tool and parameter names are kept verbatim (dots included).

Run with an env that has pandas/pyarrow/soundfile/soxr (the `domni` conda env):
  /home/ubuntu/miniconda3/envs/domni/bin/python prep_data.py

Output (under --out, default ./data):
  wav/<id>.wav          24 kHz mono float WAV of the spoken question
  manifest.jsonl        one row per record: id, category, question, reference (BFCL possible
                        answers), tools (BFCL original, for the AST checker), system_prompt, wav,
                        duration
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
SPOKEN_BFCL = PROJECT_ROOT + "/voice-tool-bench/data/spoken_bfcl"
DATAGEN = PROJECT_ROOT + "/duplexomni-personaplex-datagen"
CATEGORIES = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
TARGET_SR = 24000

sys.path.insert(0, DATAGEN)
from personaplex_bridge.source_convert import clean_desc, normalize_schema  # noqa: E402
from personaplex_bridge.tool_pool import GLAIVE_INTRO, render_system  # noqa: E402


def model_tool(t: dict) -> dict | None:
    """BFCL tool -> the schema the model was trained on. Mirrors
    personaplex_bridge/benchmarks_to_glaive.py::verbatim_tool (names never renamed)."""
    name = (t.get("name") or "").strip()
    if not name:
        return None
    params = t.get("parameters") if isinstance(t.get("parameters"), dict) else {}
    props_in = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    props = {pk: normalize_schema(pv) for pk, pv in props_in.items()}
    req = [r for r in (params.get("required") or []) if isinstance(r, str) and r in props]
    tool = {"name": name, "parameters": {"type": "object", "properties": props, "required": req}}
    d = clean_desc(t.get("description", ""))
    if d:
        tool["description"] = d
    return tool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    a = ap.parse_args()
    wav_dir = os.path.join(a.out, "wav")
    os.makedirs(wav_dir, exist_ok=True)

    rows, clipped = [], 0
    for cat in CATEGORIES:
        df = pd.read_parquet(os.path.join(SPOKEN_BFCL, f"BFCL_v3_{cat}", "test-00000-of-00001.parquet"))
        for r in df.itertuples(index=False):
            audio, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != TARGET_SR:
                audio = soxr.resample(audio, sr, TARGET_SR, quality="VHQ")
            peak = float(np.abs(audio).max()) if audio.size else 0.0
            if peak > 0.99:            # resampling can overshoot a source that is already at full scale
                audio = audio * (0.99 / peak)
                clipped += 1
            wav = os.path.join(wav_dir, f"{r.id}.wav")
            sf.write(wav, audio, TARGET_SR, subtype="FLOAT")

            tools = json.loads(r.tools)
            mtools = [t for t in (model_tool(t) for t in tools) if t]
            rows.append({
                "id": r.id,
                "category": cat,
                "question": json.loads(r.question),
                "reference": json.loads(r.reference),
                "tools": tools,
                "system_prompt": render_system(GLAIVE_INTRO, mtools),
                "wav": wav,
                "duration": round(len(audio) / TARGET_SR, 3),
            })
        print(f"{cat}: {len(df)} records", flush=True)

    man = os.path.join(a.out, "manifest.jsonl")
    with open(man, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    durs = np.array([r["duration"] for r in rows])
    print(f"wrote {len(rows)} rows -> {man}; {TARGET_SR} Hz; duration mean {durs.mean():.1f}s "
          f"max {durs.max():.1f}s; {clipped} clips rescaled to peak 0.99")


if __name__ == "__main__":
    main()
