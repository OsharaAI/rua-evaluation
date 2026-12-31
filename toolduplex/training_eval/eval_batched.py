"""Batched free-running generation for evaluation — many clips in one LMGen streaming batch.

``eval_probe.run_probe`` generates one clip at a time with CUDA graphs off (~82 s per clip on an
H100, measured). At batch 1 the 7B step is launch/latency bound, so the GPU is mostly idle; a
batch of clips costs barely more per frame than a single one. This module runs a whole batch of
clips in lockstep through ONE ``LMGen`` with CUDA graphs on, while reproducing the exact
per-clip prompt layout of ``LMGen.step_system_prompts`` + ``run_probe``::

    [ voice prompt ][ silence ][ this clip's system prompt ][ silence ][ this clip's user audio ]

The voice prompt and first silence are identical for every clip (one eval voice), so they are
stepped once for the whole batch. From there each clip follows its own schedule: its system prompt
has its own length, so at a given frame one clip may still be reading its prompt while another is
already listening to its user. That needs per-clip forcing, which ``LMGen.step`` does not have
(it forces a token for the whole batch or not at all), so :class:`BatchedLMGen` overrides
``prepare_step_input`` to take per-element values where ``-1`` means "not provided, sample it".
Forcing ``<action_pad>`` as a provided token during a clip's prefix is equivalent to
``force_action_pad`` (both put ACTION_PAD in the cache and advance the grammar on it).

Per clip, everything ``run_probe`` does is mirrored: tool calls are detected with its own
``ActionToolRunner``, results are injected one token per frame into that clip's action stream, the
text stream is held at PAD while a result is in flight, bursts are captured verbatim, and the
returned record has the same fields as ``run_probe``'s ``details`` so the eval_offline scoring
applies unchanged. Sampling RNG is per batch, so a clip's sample differs from a batch-1 run with
the same seed; greedy decoding is identical up to bf16 batch-matmul rounding.
"""
from __future__ import annotations

import gc
import json
import os
from collections import deque
from contextlib import contextmanager
from typing import Callable, Optional

import numpy as np
import torch

from moshi.models import LMGen
from moshi.models.lm import SILENCE_TOKENS, SINE_TOKENS
from moshi.models.lm import load_audio as lm_load_audio
from moshi.models.lm import _iterate_audio as lm_iterate_audio
from moshi.models.lm import encode_from_sphn as lm_encode_from_sphn

from .eval_probe import TEXT_PAD, _format_trace, wrap_with_system_tags

NOT_PROVIDED = -1


# Set by training.eval_inhouse --optimized (the serving setting: 8 of the 16 depformer steps sampled).
DEPFORMER_STEPS = None


class BatchedLMGen(LMGen):
    """LMGen whose forced tokens may differ per batch element (-1 = sample that element)."""

    @torch.no_grad()
    def prepare_step_input(self, input_tokens=None, moshi_tokens=None, text_token=None,
                           action_token=None):
        state = self._streaming_state
        if state is None:
            raise RuntimeError("wrap calls with `with lm_gen.streaming(B): ...`")
        lm = self.lm_model
        CT = state.cache.shape[2]
        from moshi.models.lm import AUDIO_TOKENS_PER_STREAM

        def write(k, delay, values, mask=None):
            pos = (state.offset + delay) % CT
            if mask is None:
                state.cache[:, k, pos] = values
                state.provided[:, k, pos] = True
            else:
                state.cache[:, k, pos] = torch.where(mask, values, state.cache[:, k, pos])
                state.provided[:, k, pos] |= mask

        if input_tokens is not None:                       # user stream: always provided
            for q in range(input_tokens.shape[1]):
                k = AUDIO_TOKENS_PER_STREAM + 1 + q
                write(k, lm.delays[k], input_tokens[:, q, 0])
        if moshi_tokens is not None:                       # agent audio: per-element (-1 = sample)
            for q in range(moshi_tokens.shape[1]):
                k = 1 + q
                v = moshi_tokens[:, q, 0]
                write(k, lm.delays[k], v.clamp(min=0), v >= 0)
        if text_token is not None:
            if isinstance(text_token, int):
                write(0, lm.delays[0], text_token)
            else:
                write(0, lm.delays[0], text_token.clamp(min=0), text_token >= 0)
        if action_token is not None and lm.has_action:
            ai = lm.action_index
            if isinstance(action_token, int):
                write(ai, lm.delays[ai], action_token)
            else:
                write(ai, lm.delays[ai], action_token.clamp(min=0), action_token >= 0)

        for k, delay in enumerate(lm.delays):
            if state.offset <= delay:
                state.cache[:, k, state.offset % CT] = state.initial[:, k, 0]
                state.provided[:, k, state.offset % CT] = True
        if state.offset == 0:
            state.cache[:, :, 0] = state.initial[:, :, 0]
            state.offset += 1
            return None
        mi = (state.offset - 1) % CT
        ti = state.offset % CT
        return (state.cache[:, :, mi:mi + 1], state.provided[:, :, ti:ti + 1],
                state.cache[:, :, ti:ti + 1], mi, ti)


def encode_user_audio(mimi, clip_path: str, frame_size: int) -> torch.Tensor:
    """The clip's USER (right) channel as Mimi codes [8, N], encoded exactly as run_probe feeds it
    (mono, frame by frame, streaming, last frame zero-padded). Independent of the adapter, so the
    evaluator computes it once and reuses it at every eval."""
    import sphn
    wav, sr = sphn.read(clip_path)
    user = wav[1] if wav.shape[0] >= 2 else wav[0]
    user = sphn.resample(user[None], src_sample_rate=sr, dst_sample_rate=mimi.sample_rate)
    codes = []
    with mimi.streaming(1):
        mimi.reset_streaming()
        for enc in lm_encode_from_sphn(mimi, lm_iterate_audio(user, sample_interval_size=frame_size,
                                                              pad=True), max_batch=1):
            codes.append(enc[0])                             # [8, F]
        mimi.reset_streaming()
    return torch.cat(codes, dim=-1).cpu()


@contextmanager
def cuda_graphs(enabled: bool):
    prev = os.environ.get("NO_CUDA_GRAPH")
    if enabled:
        os.environ.pop("NO_CUDA_GRAPH", None)
    else:
        os.environ["NO_CUDA_GRAPH"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("NO_CUDA_GRAPH", None)
        else:
            os.environ["NO_CUDA_GRAPH"] = prev


class _ClipRun:
    """Per-clip decoding state: mirrors run_probe's loop body for one batch element."""

    def __init__(self, clip, spm, max_text_tokens, hold_text_until_result, executor):
        from moshi.utils.tool_exec import ActionToolRunner
        self.clip, self.spm = clip, spm
        self.max_text_tokens, self.hold = max_text_tokens, hold_text_until_result
        self.executor = executor
        self.action_log: list[str] = []
        self.runner = ActionToolRunner(spm, logger=lambda lvl, m: self.action_log.append(m),
                                       force_tools=False)
        self.words: list[str] = []
        self.timeline: list[list] = []
        self.result_spans: list[list[int]] = []
        self.raw_calls: list[str] = []
        self.calls: list[dict] = []
        self.inject: deque = deque()
        self.holding = False
        self.capturing, self.burst, self.apad_run = False, [], 0
        self.frame = -1
        self.done = False
        self.forced_tok = None

    def finalize_burst(self, ids):
        from moshi.models.action_tokens import ACTION_PAD, TOOLCALL_BEGIN, TOOLCALL_END, decode_action
        ids = [t for t in ids if t != ACTION_PAD]
        if not ids:
            return
        pretty = decode_action(ids, self.spm)
        body = ""
        if TOOLCALL_BEGIN in ids:
            s = ids.index(TOOLCALL_BEGIN) + 1
            e = ids.index(TOOLCALL_END) if TOOLCALL_END in ids else len(ids)
            body = self.spm.decode([t for t in ids[s:e] if t < 32000])
        verdict = "no <|toolcall_begin|>"
        call = {"burst": pretty, "json": body, "has_toolcall_begin": TOOLCALL_BEGIN in ids,
                "valid": False, "function": None, "arguments": None, "error": None}
        if body:
            try:
                obj = json.loads(body)
                fn = obj.get("function") if isinstance(obj, dict) else None
                verdict = f"VALID json, function={fn!r}" if fn else "VALID json, but no 'function' key"
                call.update(valid=True, function=fn,
                            arguments=obj.get("arguments") if isinstance(obj, dict) else None)
            except Exception as ex:
                verdict = f"INVALID json ({type(ex).__name__})"
                call["error"] = f"{type(ex).__name__}: {ex}"
        self.raw_calls.append(f"burst: {pretty}\n  json: {body!r}\n  -> {verdict}")
        self.calls.append(call)

    def consume(self, text_tok: int, action_tok: int, forced_action: bool):
        from moshi.models.action_tokens import (ACTION_END, ACTION_PAD, PLAN, TOOLCALL_BEGIN,
                                                TOOL_RESULT_BEGIN, TOOL_RESULT_END)
        self.frame += 1
        if text_tok not in (0, 3):
            piece = self.spm.id_to_piece(text_tok).replace("▁", " ")
            self.words.append(piece)
            self.timeline.append([self.frame, piece])
        if forced_action:
            if self.forced_tok == TOOL_RESULT_BEGIN:
                self.result_spans.append([self.frame, self.frame])
            elif self.forced_tok == TOOL_RESULT_END:
                if self.result_spans:
                    self.result_spans[-1][1] = self.frame
                self.holding = False
        else:
            a = action_tok
            if not self.capturing and a in (PLAN, TOOLCALL_BEGIN):
                self.capturing, self.burst, self.apad_run = True, [a], 0
            elif self.capturing:
                self.burst.append(a)
                if a == ACTION_END:
                    self.finalize_burst(self.burst)
                    self.capturing, self.burst = False, []
                elif a == ACTION_PAD:
                    self.apad_run += 1
                    if self.apad_run >= 6:
                        self.finalize_burst(self.burst)
                        self.capturing, self.burst = False, []
                else:
                    self.apad_run = 0
            pending = self.runner.feed(a)
            if pending is not None:
                inj = self.executor(pending)
                if inj:
                    self.inject.extend(inj)
                    self.holding = True
        if len(self.words) >= self.max_text_tokens and not self.inject:
            self.done = True

    def result(self) -> dict:
        if self.capturing and self.burst:
            self.finalize_burst(self.burst)
            self.capturing, self.burst = False, []
        answer = "".join(self.words).strip()
        return {"answer": answer, "raw_calls": self.raw_calls, "calls": self.calls,
                "action_log": self.action_log,
                "trace": _format_trace([tuple(t) for t in self.timeline], self.result_spans),
                "text_timeline": self.timeline, "result_spans": self.result_spans}


@torch.no_grad()
def generate_batch(model, mimi, spm, clips: list[dict], voice_prompt_path: str, device, *,
                   executors: list[Callable], max_text_tokens: int = 400,
                   hold_text_until_result: bool = True, seed: int = 0,
                   use_cuda_graphs: bool = True) -> list[dict]:
    """Generate every clip of ``clips`` in one streaming batch.

    Each clip dict needs ``prompt_tokens`` (SPM ids of the wrapped system prompt, or []) and
    ``user_codes`` ([8, N] Mimi codes from :func:`encode_user_audio`). ``executors[i]`` is clip
    i's tool executor (``pending -> result action tokens``). Returns one record per clip in the
    ``run_probe`` details format. The model must be in eval mode.
    """
    from moshi.models.action_tokens import ACTION_PAD
    B = len(clips)
    torch.manual_seed(seed)
    lm_gen = BatchedLMGen(model, device=device, use_sampling=True, temp=0.8, temp_text=0.7,
                          top_k=250, top_k_text=25, sample_rate=mimi.sample_rate,
                          frame_rate=mimi.frame_rate, text_tokenizer=spm,
                          audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
                          depformer_steps=DEPFORMER_STEPS)
    S = lm_gen.audio_silence_frame_cnt
    zero_text = lm_gen.zero_text_code
    # Optional end-of-turn gate for new tool calls (MOSHI_EOT_GATE_MS > 0; moshi.utils.eot_gate).
    from moshi.utils.eot_gate import EotGate, speech_flags
    gate = EotGate.from_env(B, temp=lm_gen.temp_action) if model.has_action else None
    vad = None
    if gate is not None:
        import sphn
        assert lm_gen._action_grammar is not None, "EOT gate needs the action grammar"
        lm_gen._action_grammar.gate = gate
        vad = []
        for c in clips:
            wav, sr = sphn.read(c["row"]["path"])
            u = wav[1] if wav.shape[0] >= 2 else wav[0]
            u = sphn.resample(u[None], src_sample_rate=sr, dst_sample_rate=mimi.sample_rate)[0]
            vad.append(speech_flags(u, lm_gen._frame_size))
    sine = torch.as_tensor(SINE_TOKENS, dtype=torch.long, device=device).view(1, 8, 1)
    silence = torch.as_tensor(SILENCE_TOKENS, dtype=torch.long, device=device).view(1, 8, 1)

    # Per-clip schedule after the shared prefix: prompt (L_i) -> silence (S) -> user audio (N_i).
    L = [len(c["prompt_tokens"]) for c in clips]
    N = [int(c["user_codes"].shape[-1]) for c in clips]
    G = max(l + S + n for l, n in zip(L, N))
    user_in = sine.expand(B, 8, G).clone()                   # user stream input per frame
    agent_forced = torch.full((B, 8, G), NOT_PROVIDED, dtype=torch.long, device=device)
    text_forced = torch.full((B, G), NOT_PROVIDED, dtype=torch.long)
    action_forced = torch.full((B, G), NOT_PROVIDED, dtype=torch.long)
    conv_start = []
    for i, c in enumerate(clips):
        cs = L[i] + S
        conv_start.append(cs)
        agent_forced[i, :, :cs] = silence[0]
        if L[i]:
            text_forced[i, :L[i]] = torch.tensor(c["prompt_tokens"], dtype=torch.long)
        text_forced[i, L[i]:cs] = zero_text
        action_forced[i, :cs] = ACTION_PAD
        user_in[i, :, cs:cs + N[i]] = c["user_codes"].to(device)

    runs = [_ClipRun(c, spm, max_text_tokens, hold_text_until_result, executors[i])
            for i, c in enumerate(clips)]
    ai = model.action_index if model.has_action else None
    with cuda_graphs(use_cuda_graphs), lm_gen.streaming(B):
        lm_gen.load_voice_prompt_embeddings(voice_prompt_path)
        lm_gen.force_action_pad = True
        # Shared prefix: voice prompt (replayed embeddings) + 0.5 s silence, whole batch at once.
        for e in lm_gen.voice_prompt_embeddings:
            lm_gen.step_embeddings(e.expand(B, *e.shape[1:]).contiguous())
        st, vpc = lm_gen._streaming_state, lm_gen.voice_prompt_cache
        if vpc.shape[1] == st.cache.shape[1]:
            st.cache.copy_(vpc.expand_as(st.cache))
        else:  # base-model voice prompt without the action row (see LMGen._step_voice_prompt_core)
            st.cache[:, : vpc.shape[1]].copy_(vpc.expand(B, *vpc.shape[1:]))
        for _ in range(S):
            lm_gen.step(sine.expand(B, 8, 1), silence.expand(B, 8, 1), zero_text, None)
        lm_gen.force_action_pad = False  # from here the action pad is forced per clip (prefix only)

        for g in range(G):
            text = text_forced[:, g].clone()
            action = action_forced[:, g].clone()
            forced_now = [False] * B
            for i, r in enumerate(runs):
                if g < conv_start[i] or r.done:
                    continue
                if r.inject:
                    r.forced_tok = r.inject.popleft()
                    action[i] = r.forced_tok
                    forced_now[i] = True
                if hold_text_until_result and r.holding:
                    text[i] = TEXT_PAD
                if gate is not None:
                    c = g - conv_start[i]
                    gate.observe(i, bool(vad[i][c]) if c < len(vad[i]) else False)
            out = lm_gen.step(user_in[:, :, g:g + 1], agent_forced[:, :, g:g + 1],
                              text.to(device, non_blocking=True),
                              action.to(device, non_blocking=True) if ai is not None else None)
            if out is None:
                continue
            tt = out[:, 0, 0].tolist()
            at = out[:, ai, 0].tolist() if ai is not None else [None] * B
            active = False
            for i, r in enumerate(runs):
                c = g - conv_start[i]
                if c < 0 or r.done:
                    active = active or c < 0
                    continue
                r.consume(int(tt[i]), int(at[i]) if ai is not None else -1, forced_now[i])
                if c >= N[i] - 1:
                    r.done = True
                active = active or not r.done
            if not active:
                break
    results = [r.result() for r in runs]
    if gate is not None:
        for i, res in enumerate(results):
            res["eot_gate"] = {"hold_frames": gate.hold_frames, "mode": gate.mode,
                               "n_blocked": gate.n_blocked[i], "n_forced": gate.n_forced[i],
                               "pending_at_end": gate.pending[i]}
        lm_gen._action_grammar.gate = None
    del lm_gen, st, vpc
    gc.collect()
    torch.cuda.empty_cache()
    return results


def prompt_tokens(spm, system: str) -> list[int]:
    return spm.encode(wrap_with_system_tags(system)) if system else []
