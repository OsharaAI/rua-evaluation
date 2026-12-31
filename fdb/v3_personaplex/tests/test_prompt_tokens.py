"""The prompts test_agent.py dumped (tests/out/prompts.json), seen by the server copy (personaplex
env, CPU): how many frames each costs, that --client-tools finds every offered tool in it, and
that the longest call still fits the model's 3000-frame context.

    cd v3_personaplex/server/personaplex_srv && source env.sh && \
      CUDA_VISIBLE_DEVICES= /home/ubuntu/miniconda3/envs/personaplex/bin/python \
      ../../tests/test_prompt_tokens.py
"""

import glob
import json
import re
import sys
import wave
from pathlib import Path

import sentencepiece

from moshi.utils.tool_exec import declared_tool_names

HERE = Path(__file__).resolve().parent
FDB = HERE.parents[1]
import os
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/path/to/project")  # holds the sibling checkouts
SPM = sorted(glob.glob(PROJECT_ROOT + "/hf_cache/hub/models--nvidia--personaplex-7b-v1/"
                       "snapshots/*/tokenizer_spm_32k_3.model"))[0]
VOICE = PROJECT_ROOT + "/personaplex-finetuning/voices/serena.wav"
DATA = FDB / "data" / "fdb_dataset" / "v3.0" / "fdb_v3_data_released"
FRAME_RATE = 12.5
CONTEXT = 3000                   # README of personaplex-realtime-server: 3000 frames = 240 s
TRAIN_MAX_PROMPT = 428           # longest compacted train prompt (training/system_prefix.py)
SLACK_S = 10.0                   # handshake -> stream start (ready gate) and teardown, generous


def wav_seconds(path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def main() -> int:
    sp = sentencepiece.SentencePieceProcessor(model_file=SPM)
    prompts = json.loads((HERE / "out" / "prompts.json").read_text())
    clip_max = max(wav_seconds(p) for p in DATA.glob("*/input.wav"))
    voice_frames = wav_seconds(VOICE) * FRAME_RATE
    fails = 0
    print(f"voice prompt {voice_frames:.0f} frames, longest clip {clip_max:.1f}s "
          f"({clip_max * FRAME_RATE:.0f} frames), context {CONTEXT}")
    for key, prompt in prompts.items():
        compacted = re.sub(r"\s+", " ", prompt).strip()           # --compact-system-prompt
        # moshi/server.py::wrap_with_system_tags (importing moshi.server initialises CUDA)
        n = len(sp.encode(f"<system> {compacted} <system>"))
        names = declared_tool_names(compacted)
        want = 12 if key == "all12" else 3
        total = voice_frames + 2 * 0.5 * FRAME_RATE + n + (clip_max + 1.5 + SLACK_S) * FRAME_RATE
        ok = len(names) == want and total < CONTEXT
        fails += not ok
        print(f"{'ok ' if ok else 'BAD'} {key:28s} {n:5d} prompt frames ({n / TRAIN_MAX_PROMPT:.1f}x "
              f"train max), {len(names)} tools declared, worst case {total:.0f}/{CONTEXT} frames")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
