"""In-training generation probe — ask the model a fixed question and print its spoken answer.

Loss does NOT reveal the "goes non-verbal / degenerates into a loop" collapse (loss looks healthy
the whole time). The only reliable signal is to actually generate. This runs the EXACT offline.py
inference path (LMGen streaming) at a chosen step interval, in-process, sharing the training model +
Mimi (no second 7B in VRAM). It decodes only the text stream (the inner monologue) — enough to spot
coherence collapse — and skips audio decoding for speed.

Safety for the live training loop:
  * model.eval() + torch.no_grad() during the probe, model.train() restored after.
  * CUDA graphs disabled (NO_CUDA_GRAPH) so graph capture can't conflict with training.
  * LMGen + Mimi streaming scoped to a `with` block and Mimi streaming reset afterward, so the
    data loader's non-streaming mimi.encode is untouched.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import sphn
import torch

from moshi.models import LMGen
from moshi.models.lm import load_audio as lm_load_audio
from moshi.models.lm import _iterate_audio as lm_iterate_audio
from moshi.models.lm import encode_from_sphn as lm_encode_from_sphn


def wrap_with_system_tags(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
        return cleaned
    return f"<system> {cleaned} <system>"


def prepare_user_question(clip_path: str, out_wav: str) -> str:
    """From a stereo dataset clip (LEFT=agent, RIGHT=user), write the mono USER channel to
    ``out_wav`` (the question the model must answer) and return the user's transcript from the
    sibling .json alignment (SPEAKER_USER words) for display, or "" if unavailable."""
    wav, sr = sphn.read(clip_path)                       # [C, T]
    user = wav[1] if wav.shape[0] >= 2 else wav[0]       # right channel = user
    sphn.write_wav(out_wav, np.ascontiguousarray(user), sr)
    text = ""
    jpath = os.path.splitext(clip_path)[0] + ".json"
    if os.path.exists(jpath):
        import json
        try:
            al = json.load(open(jpath)).get("alignments", [])
            text = " ".join(w for w, _ts, spk in al if spk == "SPEAKER_USER")
        except Exception:
            pass
    return text


TEXT_PAD = 3  # text-stream PAD id (0=EPAD, 3=PAD); forced while a tool result is in flight.


@torch.no_grad()
def run_probe(model, mimi, spm, question_wav: str, voice_prompt_path: str,
              text_prompt: str, device, max_text_tokens: int = 400,
              hold_text_until_result: bool = True, details: Optional[dict] = None,
              tool_executor=None):
    """Generate the model's answer to ``question_wav`` and return its decoded inner-monologue text.

    Reproduces offline.py's prompt/stream sequence. For a base (document) model the return value is
    the concatenated spoken text (PAD/EPAD dropped). For a toolcall model (``model.has_action``) the
    action stream is ALSO decoded: recognized tool calls are executed inline (exactly as offline.py
    does — via :class:`ActionToolRunner`) and their results are force-injected back into the action
    stream, so the model can react to them. In that case a ``(answer, action_log)`` tuple is returned
    where ``action_log`` is a list of human-readable action-stream events (plan / tool call / tool
    result). A fourth element ``raw_calls`` is a list of strings, one per tool-call burst, giving the
    EXACT JSON the model generated (verbatim) plus a valid/invalid verdict — printed whether or not
    it parses, so you can watch structured-JSON quality improve across training. A third element
    ``trace`` is a frame-tagged timeline string: each emitted text token
    annotated with the output frame it appeared at, plus the frame span over which each tool result
    was injected. This lets the caller verify DIRECTLY whether answer text precedes the injected
    result (the "speaks before the result" symptom) instead of inferring it. Restores training mode +
    Mimi streaming state before returning.

    ``hold_text_until_result`` (serving-side guard): when True, the text stream is forced to PAD from
    the moment a tool call fires until its ``<|tool_result_end|>`` is consumed, so the model cannot
    speak the answer before it has seen the full result. This masks the "speaks before the result"
    timing symptom; it does NOT fix a hallucinated answer value (that needs the data fix).

    ``details`` (offline eval): if a dict is passed, it is filled with structured data alongside the
    usual return value — ``calls`` (one dict per burst: pretty burst, json body, valid, function,
    arguments, error), ``text_timeline`` ([frame, piece] per text token) and ``result_spans``.
    ``tool_executor`` (offline eval): a callable ``(pending) -> list[int]`` used instead of
    ``ActionToolRunner.execute`` to produce the result tokens to inject (e.g. the dataset's recorded
    result for a tool that can't run live)."""
    from collections import deque

    was_training = model.training
    model.eval()
    prev_ncg = os.environ.get("NO_CUDA_GRAPH")
    os.environ["NO_CUDA_GRAPH"] = "1"

    has_action = bool(getattr(model, "has_action", False))
    action_log: list[str] = []
    action_runner = None
    action_index = None
    # Frame-tagged diagnostics (toolcall only): (frame, piece) per emitted text token, and the
    # [begin, end] frame span of each injected tool result.
    text_timeline: list[tuple[int, str]] = []
    result_spans: list[list[int]] = []
    # Verbatim capture of the raw JSON the model emits per tool-call burst (valid or not).
    raw_calls: list[str] = []
    parsed_calls: list[dict] = []  # structured twin of raw_calls, returned via ``details``
    if has_action:
        import json as _json
        from moshi.utils.tool_exec import ActionToolRunner
        from moshi.models.action_tokens import (
            TOOL_RESULT_BEGIN, TOOL_RESULT_END, PLAN, TOOLCALL_BEGIN, TOOLCALL_END,
            ACTION_END, ACTION_PAD, decode_action,
        )
        action_index = model.action_index
        # Capture the runner's log lines (plan/toolcall detection, execution, results) so the caller
        # can print the tool-call side of the conversation, and echo them live to the terminal.
        def _alog(level: str, msg: str) -> None:
            action_log.append(msg)
        # force_tools=False: the eval must measure the model's OWN JSON. The fuzzy force-fire matches
        # on planning prose ("today's date"), firing mid-plan and injecting a result whose
        # <|tool_result_end|> resets the grammar to IDLE — aborting the burst before the model can
        # emit <|toolcall_begin|> {...}. Disabling it lets the full plan->begin->json->end run, so
        # only genuinely-parseable calls fire and the raw-JSON capture reflects true model quality.
        action_runner = ActionToolRunner(spm, logger=_alog, force_tools=False)

    try:
        lm_gen = LMGen(model, device=device, use_sampling=True, temp=0.8, temp_text=0.7,
                       top_k=250, top_k_text=25, sample_rate=mimi.sample_rate,
                       frame_rate=mimi.frame_rate, text_tokenizer=spm,
                       audio_silence_frame_cnt=int(0.5 * mimi.frame_rate))
        lm_gen.text_prompt_tokens = (
            spm.encode(wrap_with_system_tags(text_prompt)) if text_prompt else None)
        words: list[str] = []
        action_inject: deque = deque()
        with mimi.streaming(1), lm_gen.streaming(1):
            mimi.reset_streaming()
            if voice_prompt_path.endswith(".pt"):
                lm_gen.load_voice_prompt_embeddings(voice_prompt_path)
            else:
                lm_gen.load_voice_prompt(voice_prompt_path)
            lm_gen.reset_streaming()
            lm_gen.step_system_prompts(mimi)
            mimi.reset_streaming()

            user_audio = lm_load_audio(question_wav, mimi.sample_rate)  # (C, T)
            done = False
            frame = -1  # index of each emitted output frame (tokens is not None)
            holding_text = False  # serving-side guard: True while a tool result is in flight
            # Raw tool-call burst capture (model's own SAMPLED action tokens only): accumulate a burst
            # from <|plan|>/<|toolcall_begin|> until <|action_end|> (or a run of idle pads), then
            # decode it verbatim so the exact generated JSON is printed whether or not it parses.
            burst_ids: list[int] = []
            capturing = False
            apad_run = 0

            def _finalize_burst(ids: list[int]) -> None:
                ids = [t for t in ids if t != ACTION_PAD]
                if not ids:
                    return
                pretty = decode_action(ids, spm)  # full burst with delimiter names + content
                # Isolate the JSON body between <|toolcall_begin|> and <|toolcall_end|> (or to end).
                body = ""
                if TOOLCALL_BEGIN in ids:
                    s = ids.index(TOOLCALL_BEGIN) + 1
                    e = ids.index(TOOLCALL_END) if TOOLCALL_END in ids else len(ids)
                    body = spm.decode([t for t in ids[s:e] if t < 32000])
                verdict = "no <|toolcall_begin|>"
                call = {"burst": pretty, "json": body, "has_toolcall_begin": TOOLCALL_BEGIN in ids,
                        "valid": False, "function": None, "arguments": None, "error": None}
                if body:
                    try:
                        obj = _json.loads(body)
                        fn = obj.get("function") if isinstance(obj, dict) else None
                        verdict = f"VALID json, function={fn!r}" if fn else "VALID json, but no 'function' key"
                        call.update(valid=True, function=fn,
                                    arguments=obj.get("arguments") if isinstance(obj, dict) else None)
                    except Exception as ex:
                        verdict = f"INVALID json ({type(ex).__name__})"
                        call["error"] = f"{type(ex).__name__}: {ex}"
                raw_calls.append(f"burst: {pretty}\n  json: {body!r}\n  -> {verdict}")
                parsed_calls.append(call)
            for enc in lm_encode_from_sphn(
                mimi,
                lm_iterate_audio(user_audio, sample_interval_size=lm_gen._frame_size, pad=True),
                max_batch=1,
            ):
                for c in range(enc.shape[-1]):
                    # If a tool result is pending, force one of its action tokens this frame
                    # (mirrors offline.py so the model actually reads the injected result).
                    forced_action = None
                    forced_tok = None
                    if action_inject:
                        forced_tok = action_inject.popleft()
                        forced_action = torch.tensor(
                            [forced_tok], device=device, dtype=torch.long)
                    # Serving-side guard: while a tool result is in flight, force the text stream to
                    # PAD so the model can't answer before it has consumed <|tool_result_end|>.
                    force_text = None
                    if has_action and hold_text_until_result and holding_text:
                        force_text = torch.tensor([TEXT_PAD], device=device, dtype=torch.long)
                    tokens = lm_gen.step(enc[:, :, c:c + 1], text_token=force_text,
                                         action_token=forced_action)
                    if tokens is None:
                        continue
                    frame += 1
                    tt = int(tokens[0, 0, 0].item())
                    if tt not in (0, 3):  # 0=EPAD, 3=PAD
                        piece = spm.id_to_piece(tt).replace("▁", " ")
                        words.append(piece)
                        if has_action:
                            text_timeline.append((frame, piece))
                    # Record the frame span of an injected tool result (begin/end delimiters), and
                    # release the text guard once <|tool_result_end|> has been consumed.
                    if has_action and forced_tok is not None:
                        if forced_tok == TOOL_RESULT_BEGIN:
                            result_spans.append([frame, frame])
                        elif forced_tok == TOOL_RESULT_END:
                            if result_spans:
                                result_spans[-1][1] = frame
                            holding_text = False  # result fully injected -> allow speech again
                    # Decode the action stream: execute recognized tool calls and queue result
                    # tokens for injection (skip frames we forced ourselves, as in offline.py).
                    if has_action and forced_action is None:
                        a_tok = int(tokens[0, action_index, 0].item())
                        # Verbatim burst capture (model output only).
                        if not capturing and a_tok in (PLAN, TOOLCALL_BEGIN):
                            capturing, burst_ids, apad_run = True, [a_tok], 0
                        elif capturing:
                            burst_ids.append(a_tok)
                            if a_tok == ACTION_END:
                                _finalize_burst(burst_ids)
                                capturing, burst_ids = False, []
                            elif a_tok == ACTION_PAD:
                                apad_run += 1
                                if apad_run >= 6:  # burst ended without <|action_end|>
                                    _finalize_burst(burst_ids)
                                    capturing, burst_ids = False, []
                            else:
                                apad_run = 0
                        pending = action_runner.feed(a_tok)
                        if pending is not None:
                            inject = (tool_executor or action_runner.execute)(pending)
                            if inject:
                                action_inject.extend(inject)
                                holding_text = True  # hold text until the result finishes injecting
                    if len(words) >= max_text_tokens and not action_inject:
                        done = True
                        break
                if done:
                    break
            if has_action and capturing and burst_ids:
                _finalize_burst(burst_ids)  # flush a burst still open at end of generation
        answer = "".join(words).strip()
    finally:
        os.environ.pop("NO_CUDA_GRAPH", None) if prev_ncg is None else os.environ.__setitem__("NO_CUDA_GRAPH", prev_ncg)
        try:
            mimi.reset_streaming()
        except Exception:
            pass
        if was_training:
            model.train()
    if details is not None:
        details["calls"] = parsed_calls
        details["text_timeline"] = [list(t) for t in text_timeline]
        details["result_spans"] = result_spans
    if has_action:
        trace = _format_trace(text_timeline, result_spans)
        return answer, action_log, trace, raw_calls
    return answer


def _format_trace(text_timeline: list[tuple[int, str]], result_spans: list[list[int]]) -> str:
    """Render the frame-tagged text + tool-result spans, and flag any answer text that was emitted
    before a result finished injecting (the "speaks before the result" symptom)."""
    lines: list[str] = []
    tagged = " ".join(f"[f{f}]{p!r}" for f, p in text_timeline)
    lines.append(f"frame-tagged text: {tagged if tagged else '<none>'}")
    if result_spans:
        for i, (b, e) in enumerate(result_spans):
            lines.append(f"tool result #{i+1} injected: frames {b}-{e} (<|tool_result_end|> @ f{e})")
        # Diagnostic: text tokens emitted at/before the LAST result's end frame precede the model
        # ever seeing the full result — they cannot be conditioned on it.
        last_end = result_spans[-1][1]
        before = [f"[f{f}]{p!r}" for f, p in text_timeline if f <= last_end]
        if before:
            lines.append(f"WARNING: {len(before)} text token(s) emitted at/before the result "
                         f"finished (f{last_end}) — cannot be conditioned on it: {' '.join(before)}")
        else:
            lines.append(f"OK: all text emitted after the result finished (f{last_end}).")
    else:
        lines.append("tool result: <none injected>")
    return "\n".join(lines)
