"""PersonaPlex (NVIDIA personaplex-7b, Moshi-based full duplex) as a LiveKit realtime model.

Forked from livekit-plugins-nvidia 1.8.7 (livekit/plugins/nvidia/experimental/realtime/
realtime_model.py, Apache-2.0). That plugin needs livekit-agents >= 1.8.7 and serves the base
model only; this one runs on 1.8.3 and adds what the production realtime path needs from a duplex
model, as Nemotron VoiceChat provides it through its proxy:

  tools        the agent's tools go into the system prompt in the format the tool-call
               fine-tune was trained on (persona, a short tools intro, plain schemas). With
               client_tools (server run with --client-tools) a tool call from the server
               (0x04 toolcall_event) becomes a FunctionCall that LiveKit runs through
               ToolRouter, and its result goes back as a 0x05 message. Without it the server
               runs the tools itself and injects their results; only AGENT_TOOLS (end_call),
               which act on the call, are still handed to LiveKit
  utterances   the server streams audio continuously, silence included, so "500 ms without an
               audio message" never ends a reply. A reply starts and ends on the server's
               speech_event messages (from the model's own text stream), falling back to
               audio energy for a server without them
  transcripts  the model emits none, so the agent's own STT runs on the caller's audio here:
               user turns reach the chat history (goodbye detection, transcript, summary)
  prompt       built once from LiveKit's first instructions + tools, then one connection: the
               server reads the prompt at connect time, and a reconnect re-processes it

Wire protocol (moshi server, /api/chat?voice_prompt=<voice>&text_prompt=<prompt>):
  0x00 handshake (prompt processed)   0x01 Ogg-Opus 24 kHz audio, both ways
  0x02 text piece of the model's speech   0x04 JSON metadata   0x05 tool result (client -> server)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import time
import unicodedata
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote, urlencode

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import APIConnectionError, llm, stt, utils
from livekit.agents.metrics.base import Metadata, RealtimeModelMetrics
from livekit.agents.types import NOT_GIVEN, NotGivenOr

import logging

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
FRAME_SAMPLES = 1920                         # 80 ms, one model step

MSG_HANDSHAKE = 0x00
MSG_AUDIO = 0x01
MSG_TEXT = 0x02
MSG_META = 0x04
MSG_TOOL_RESULT = 0x05

# Text pieces that carry nothing (padding / EOS markers as raw bytes).
_SPECIAL_TOKENS = {0, 3}

# Peak below which an output frame is silence (int16). VoiceChat's proxy uses the same floor.
SILENT_PEAK = 200

# The headers the tool-call fine-tune saw in front of its tool schemas
# (duplexomni-personaplex-datagen personaplex_bridge/tool_pool.py): with no persona, the glaive
# intro (one of ~40 variants of it in the v4 data); after a persona, a short line joining it to
# the tools (PERSONA_TOOLS_INTRO there).
DEFAULT_TOOLS_HEADER = (
    "You are a helpful assistant with access to the following functions. Use them if required -"
)
PERSONA_TOOLS_HEADER = "You can call these functions when they are actually needed -"

# Tools moshi.server runs itself when it is not started with --client-tools
# (moshi/utils/tool_exec.py execute_tool). Its knowledge-base search reads the server's own index,
# not the tenant's, so it is not among them.
SERVER_TOOLS = frozenset({
    "web_search", "get_current_date", "get_wikipedia_summary", "get_definition",
    "get_air_quality", "get_weather_now", "get_sun_times", "get_fx_rate", "get_crypto_price",
    "get_next_public_holiday", "get_recent_earthquakes", "get_country_headlines",
    "get_on_this_day", "get_iss_location", "get_dish_recipe", "get_tv_show_info",
    "get_dad_joke", "get_book_info",
})
# Tools that act on the call itself, run by the agent even when the server runs the rest: the
# server finds no result for them and releases the model at once.
AGENT_TOOLS = frozenset({"end_call"})

MAX_CONNECT_ATTEMPTS = 3

# Voice prompts the PersonaPlex server offers, resolved inside its --voice-prompt-dir. These are
# the *agent* reference clips from the duplex-omni datagen pipeline (--agent-ref-audios), i.e. the
# voices the tool-call adapter was trained against, so the served voice matches the fine-tune. The
# server loads any non-.pt voice prompt as raw audio, so the .wav references need no conversion.
#
# They exist only when the server was started with `--voice-prompt-dir voices` over a staged dir
# (personaplex-finetuning/stage_voices.sh). A server left on the stock HF voices still answers to
# the old bare names ("NATF2"), which voice_filename() turns back into "NATF2.pt".
AVAILABLE_VOICES = (
    "serena.wav",      # clear and even, standard English
    "leda.wav",        # calm, bilingual English / Mandarin reference
    "ryan.wav",        # steady and deliberate, standard English
    "agent_000.wav",   # female, General American, warm and professional
    "agent_005.wav",   # male, standard British, warm and professional
    "agent_009.wav",   # male, Canadian, friendly and upbeat
)
DEFAULT_VOICE = AVAILABLE_VOICES[0]



# -- prompt -----------------------------------------------------------------------------------


def _ascii(text: str) -> str:
    text = (text.replace("‘", "'").replace("’", "'").replace("“", '"')
                .replace("”", '"').replace("–", "-").replace("—", " - ")
                .replace("…", "..."))
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _compact(text: str) -> str:
    """Whitespace collapsed, as training/system_prefix.py::compact (and the server's
    --compact-system-prompt) does."""
    return re.sub(r"\s+", " ", text or "").strip()


def tool_schema(tool: Any) -> dict | None:
    """{name, description, parameters} of a LiveKit tool (raw or decorated)."""
    if llm.tool_context.is_raw_function_tool(tool):
        raw = dict(llm.tool_context.get_raw_function_info(tool).raw_schema)
        return {"name": raw.get("name"), "description": raw.get("description") or "",
                "parameters": raw.get("parameters") or {"type": "object", "properties": {}}}
    if llm.tool_context.is_function_tool(tool):
        schema = llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
        return {"name": schema["name"], "description": schema.get("description") or "",
                "parameters": schema.get("parameters") or {"type": "object", "properties": {}}}
    return None


# Example values in a description ("e.g. 'current price of gold per ounce'") are said to the caller
# or sent as the arguments of calls nobody asked for, so they are cut: quoted text, and an
# "e.g." / "for example" clause up to the end of its sentence or parenthesis.
_QUOTED = re.compile(r"""(?<![A-Za-z0-9])(['"])[^'"]*?\1(?![A-Za-z0-9])""")
_EXAMPLE = re.compile(
    r"\s*[,;:(]?\s*\b(?:e\.g\.|eg\.|i\.e\.|for example|for instance|such as|examples?:)[^.()]*\)?",
    re.IGNORECASE)


def plain_description(text: str) -> str:
    """A description as the fine-tune saw them: one plain sentence, with no examples. The
    platform's descriptions are written for a text LLM (when to call, what to ask first, sample
    phrasings); only what the tool does is kept, its first sentence."""
    text = _QUOTED.sub("", _compact(_ascii(text or "")))
    text = _EXAMPLE.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    first = re.split(r"(?<=[.!?])\s+", _compact(text), maxsplit=1)[0]
    return first.rstrip(",;:- ")


def plain_schema(schema: dict) -> dict:
    """``schema`` with every description made plain and ``example(s)`` keys dropped: name,
    arguments (types, required, enums) and what each one is, nothing else."""
    def clean(node: Any) -> Any:
        if isinstance(node, list):
            return [clean(v) for v in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if key in ("example", "examples"):
                continue
            if key == "description" and isinstance(value, str):
                value = plain_description(value)
                if not value:
                    continue
            else:
                value = clean(value)
            out[key] = value
        return out
    return clean(schema)


def build_text_prompt(instructions: str, tools: list[dict], header: str = PERSONA_TOOLS_HEADER) -> str:
    """The system prompt in the shapes the fine-tune was trained on: the persona, then ``header``
    and the tools, or with no persona the glaive intro and the tools. Each schema is
    pretty-printed with indent=4 and all whitespace collapsed (the server collapses it again with
    --compact-system-prompt; doing it here keeps the URL short)."""
    persona = _compact(instructions)
    if not tools:
        return _ascii(persona)
    schemas = " ".join(_compact(json.dumps(t, indent=4)) for t in tools)
    intro = f"{persona} {_compact(header)}" if persona else DEFAULT_TOOLS_HEADER
    return _ascii(f"{intro} {schemas}")


def voice_filename(voice: str) -> str:
    """The ``voice_prompt`` filename to send, resolved inside the server's --voice-prompt-dir.

    A name with no extension is a stock PersonaPlex embedding, so ".pt" is appended ("NATF2" ->
    "NATF2.pt"). A name that already carries one is passed through, which is how the datagen agent
    voices are selected ("serena.wav"): moshi loads any non-.pt voice prompt as raw audio."""
    v = (voice or "").strip()
    return v if "." in v else f"{v}.pt"


def ws_url(base_url: str) -> tuple[str, bool]:
    """'http://1.2.3.4:9100/v1' -> ('ws://1.2.3.4:9100/v1/api/chat', False)."""
    url = (base_url or "").strip().rstrip("/") or "http://localhost:8998"
    secure = url.startswith(("https://", "wss://"))
    url = re.sub(r"^(https?|wss?)://", "", url)
    return f"{'wss' if secure else 'ws'}://{url}/api/chat", secure


def _peak(pcm_int16: np.ndarray) -> int:
    return int(np.abs(pcm_int16).max()) if pcm_int16.size else 0


# -- model ------------------------------------------------------------------------------------


@dataclass
class _Options:
    base_url: str
    api_key: str
    voice: str
    tools_header: str
    client_tools: bool
    speech_tail_s: float
    silence_end_s: float
    config_wait_s: float
    result_max_chars: int
    reply_timeout_s: float


@dataclass
class _Generation:
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]
    response_id: str
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    created: float = field(default_factory=time.time)
    first_token: float | None = None
    completed: float | None = None
    done: bool = False
    output_text: str = ""


class RealtimeModel(llm.RealtimeModel):
    """PersonaPlex served by moshi.server (directly or behind the router).

    ``client_tools`` must match the server: True when it runs with --client-tools (the agent
    runs every tool), False when it runs the tools itself."""

    # The model hears the caller itself and is prompted in its trained format: the agent hands
    # it unprocessed room audio (realtime/session.py) and a persona-only prompt
    # (realtime/prompts.py), where other realtime models get the usual input chain and rules.
    wants_raw_audio = True
    wants_plain_prompt = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str = "",
        voice: str = DEFAULT_VOICE,
        tools_header: str = PERSONA_TOOLS_HEADER,
        client_tools: bool = False,
        speech_tail_ms: int = 300,
        silence_end_ms: int = 700,
        config_wait_s: float = 1.5,
        result_max_chars: int = 400,
        reply_timeout_s: float = 10.0,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(capabilities=self._caps(user_transcription=False))
        self._opts = _Options(
            base_url=base_url or os.environ.get("PERSONAPLEX_URL") or "http://localhost:8998",
            api_key=api_key,
            voice=voice,
            tools_header=tools_header,
            client_tools=client_tools,
            speech_tail_s=speech_tail_ms / 1000.0,
            silence_end_s=silence_end_ms / 1000.0,
            config_wait_s=config_wait_s,
            result_max_chars=result_max_chars,
            reply_timeout_s=reply_timeout_s,
        )
        self._stt: stt.STT | None = None
        self._http_session = http_session
        self._http_session_owned = False
        self._label = f"personaplex-{voice}"
        self._sessions = weakref.WeakSet[RealtimeSession]()

    @staticmethod
    def _caps(*, user_transcription: bool) -> llm.RealtimeCapabilities:
        return llm.RealtimeCapabilities(
            message_truncation=False,
            # The model takes turns itself (full duplex): LiveKit leaves turn-taking to it, never
            # asks it for a reply at the end of the caller's turn, and does not cut it off when
            # the caller talks over it (supports_overlapping_speech).
            turn_detection=True,
            user_transcription=user_transcription,
            # After a tool result the model goes on by itself; LiveKit must not ask for a reply.
            auto_tool_reply_generation=True,
            audio_output=True,
            manual_function_calls=False,
            supports_overlapping_speech=True,
        )

    def attach_stt(self, stt_engine: stt.STT | None) -> None:
        """Transcribe the caller with ``stt_engine`` (the agent's own STT): the model emits no
        transcript of the caller, and the chat history, goodbye detection and call summary need
        one. Call before the session starts."""
        self._stt = stt_engine
        self._capabilities = self._caps(user_transcription=stt_engine is not None)

    @property
    def wants_stt(self) -> bool:
        return True

    @property
    def model(self) -> str:
        return "personaplex-7b"

    @property
    def provider(self) -> str:
        return "personaplex"

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            try:
                self._http_session = utils.http_context.http_session()
            except RuntimeError:           # outside a job (tests, scripts)
                self._http_session = aiohttp.ClientSession()
                self._http_session_owned = True
        return self._http_session

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        sess = RealtimeSession(self)
        self._sessions.add(sess)
        return sess

    async def aclose(self) -> None:
        if self._http_session_owned and self._http_session:
            await self._http_session.close()


class RealtimeSession(llm.RealtimeSession[Literal["personaplex_server_event"]]):
    def __init__(self, realtime_model: RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._model = realtime_model
        self._opts = realtime_model._opts

        self._tools = llm.ToolContext.empty()
        self._chat_ctx = llm.ChatContext.empty()
        self._instructions: str | None = None
        self._tool_schemas: list[dict] | None = None
        self._config_ready = asyncio.Event()
        self._config_timer: asyncio.TimerHandle | None = None

        self._msg_ch = utils.aio.Chan[bytes]()
        self._input_resampler: rtc.AudioResampler | None = None
        self._bstream = utils.audio.AudioByteStream(SAMPLE_RATE, NUM_CHANNELS,
                                                    samples_per_channel=FRAME_SAMPLES)
        self._opus_writer: Any = None
        self._opus_reader: Any = None

        self._gen: _Generation | None = None
        self._draining = False                    # an interrupted utterance is still streaming
        self._speech_events = False               # the server sends speech_event messages
        self._server_speaking = False             # between agent_speech_start and _end
        self._end_timer: asyncio.TimerHandle | None = None
        self._silent_s = 0.0                      # trailing silence of the model's audio
        self._reply_fut: asyncio.Future[llm.GenerationCreatedEvent] | None = None

        self._issued_calls: set[str] = set()      # call_ids handed to LiveKit
        self._answered_calls: set[str] = set()    # call_ids whose result went to the server

        self._handshake = asyncio.Event()
        self._closed = False
        self._closing = False

        self._stt_stream: stt.RecognizeStream | None = None
        self._stt_task: asyncio.Task | None = None
        self._user_item_id: str | None = None
        self._user_turn_started: float | None = None
        if realtime_model._stt is not None:
            self._stt_stream = realtime_model._stt.stream()
            self._stt_task = asyncio.create_task(self._stt_loop(), name="personaplex.stt")

        self._main_atask = asyncio.create_task(self._main_task(), name="personaplex.main")

    # -- properties -------------------------------------------------------------------------

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    # -- configuration (once, before connecting) --------------------------------------------

    async def update_instructions(self, instructions: str) -> None:
        if self._config_ready.is_set():
            logger.debug("personaplex: instructions are fixed for the call; update ignored")
            return
        self._instructions = instructions
        # LiveKit sends tools right after the instructions; an agent without tools never does
        if self._config_timer is None:
            self._config_timer = asyncio.get_running_loop().call_later(
                self._opts.config_wait_s, self._config_ready.set)

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        if self._config_ready.is_set():
            logger.debug("personaplex: tools are fixed for the call; update ignored")
            return
        self._tools = llm.ToolContext(tools)
        schemas = [plain_schema(s) for s in (tool_schema(t) for t in tools) if s and s.get("name")]
        if not self._opts.client_tools:
            # The server runs the tools: one it has no implementation of would be called and
            # never answered, so only what it (or the agent, AGENT_TOOLS) can run is offered.
            runnable = SERVER_TOOLS | AGENT_TOOLS
            dropped = [s["name"] for s in schemas if s["name"] not in runnable]
            if dropped:
                logger.info("personaplex: not offered to the model, the server cannot run them: %s",
                            dropped)
            schemas = [s for s in schemas if s["name"] in runnable]
        self._tool_schemas = schemas
        if self._instructions is not None:
            self._config_ready.set()

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        """LiveKit hands tool results back here (the chat context plus function_call_outputs).
        Each new result for a call this session issued goes to the server as a 0x05 message."""
        self._chat_ctx = chat_ctx.copy()
        if not self._opts.client_tools:
            return          # the server runs the tools; it takes no results (end_call needs none)
        for item in chat_ctx.items:
            if getattr(item, "type", "") != "function_call_output":
                continue
            cid = getattr(item, "call_id", "")
            if cid not in self._issued_calls or cid in self._answered_calls:
                continue
            self._answered_calls.add(cid)
            output = str(getattr(item, "output", "") or "")[: self._opts.result_max_chars]
            payload = json.dumps({"call_id": cid, "output": output,
                                  "is_error": bool(getattr(item, "is_error", False))})
            logger.info("personaplex: tool result %s -> model: %s", cid, output[:160])
            with contextlib.suppress(utils.aio.channel.ChanClosed):
                self._msg_ch.send_nowait(bytes([MSG_TOOL_RESULT]) + payload.encode("utf-8"))

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    def _text_prompt(self) -> str:
        return build_text_prompt(self._instructions or "", self._tool_schemas or [],
                                 self._opts.tools_header)

    # -- audio in ---------------------------------------------------------------------------

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            return
        if self._stt_stream is not None:
            with contextlib.suppress(Exception):
                self._stt_stream.push_frame(frame)
        if not self._handshake.is_set():
            return          # the model is still reading its prompt; no backlog to catch up on
        for resampled in self._resample(frame):
            for f in self._bstream.push(resampled.data):
                self._encode_and_send(f)

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def _encode_and_send(self, frame: rtc.AudioFrame) -> None:
        if self._opus_writer is None or not frame.data:
            return
        pcm = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        opus = self._opus_writer.append_pcm(pcm)
        if opus:
            with contextlib.suppress(utils.aio.channel.ChanClosed):
                self._msg_ch.send_nowait(bytes([MSG_AUDIO]) + opus)

    def _resample(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if self._input_resampler and frame.sample_rate != self._input_resampler._input_rate:
            self._input_resampler = None
        if self._input_resampler is None and (
                frame.sample_rate != SAMPLE_RATE or frame.num_channels != NUM_CHANNELS):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate, output_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS)
        if self._input_resampler:
            yield from self._input_resampler.push(frame)
        else:
            yield frame

    # -- generation control -----------------------------------------------------------------

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        """A duplex model cannot be told to speak now; the next thing it says answers the
        request (as with VoiceChat behind its proxy). Instructions are ignored."""
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.get_running_loop().create_future()
        if self._reply_fut and not self._reply_fut.done():
            self._reply_fut.cancel()
        self._reply_fut = fut

        def _timeout() -> None:
            if not fut.done():
                fut.set_exception(llm.RealtimeError("generate_reply timed out: the model did not speak"))
        asyncio.get_running_loop().call_later(self._opts.reply_timeout_s, _timeout)
        return fut

    def interrupt(self) -> None:
        if self._gen and not self._gen.done:
            # The rest of that utterance is not played. One the server has already ended (only
            # its tail was open) has no rest: draining it would swallow the next one whole.
            rest = self._server_speaking or not self._speech_events
            self._finalize(interrupted=True)
            self._draining = rest

    def commit_audio(self) -> None:
        pass

    def clear_audio(self) -> None:
        pass

    def truncate(self, *, message_id: str, modalities: list[Literal["text", "audio"]],
                 audio_end_ms: int, audio_transcript: NotGivenOr[str] = NOT_GIVEN) -> None:
        pass

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._closing = True
        self._msg_ch.close()
        self._handshake.set()
        self._config_ready.set()
        await utils.aio.cancel_and_wait(self._main_atask)
        if self._stt_stream is not None:
            with contextlib.suppress(Exception):
                await self._stt_stream.aclose()
        if self._stt_task is not None:
            await utils.aio.cancel_and_wait(self._stt_task)
        if self._reply_fut and not self._reply_fut.done():
            self._reply_fut.cancel()
        if self._gen and not self._gen.done:
            self._finalize(interrupted=True)

    # -- connection -------------------------------------------------------------------------

    async def _main_task(self) -> None:
        try:
            await asyncio.wait_for(self._config_ready.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning("personaplex: no instructions/tools from the agent; connecting without")
        if self._closed:
            return
        prompt = self._text_prompt()
        url, _ = ws_url(self._opts.base_url)
        url = f"{url}?{urlencode({'voice_prompt': voice_filename(self._opts.voice), 'text_prompt': prompt}, quote_via=quote)}"
        headers = {"Authorization": f"Bearer {self._opts.api_key}"} if self._opts.api_key else {}
        logger.info("personaplex: connecting (voice=%s, prompt=%d chars, tools=%s)", self._opts.voice,
                    len(prompt), [t["name"] for t in self._tool_schemas or []])

        attempt = 0
        while not self._closed:
            attempt += 1
            try:
                await self._run_connection(url, headers)
                if self._closed:
                    return
                raise APIConnectionError("PersonaPlex closed the connection")
            except Exception as e:
                if self._closed:
                    return
                busy = isinstance(e, aiohttp.WSServerHandshakeError) and e.status == 503
                recoverable = not busy and attempt < MAX_CONNECT_ATTEMPTS
                logger.error("personaplex: connection failed (attempt %d): %r", attempt, e)
                if self._gen and not self._gen.done:
                    self._finalize(interrupted=True)
                self.emit("error", llm.RealtimeModelError(
                    timestamp=time.time(), label=self._model._label,
                    error=e if isinstance(e, APIConnectionError) else APIConnectionError(
                        "all PersonaPlex processes are busy" if busy else f"connection failed: {e}"),
                    recoverable=recoverable))
                if not recoverable:
                    return
                # A new connection is a new conversation: the model re-reads its prompt.
                self._handshake.clear()
                await asyncio.sleep(min(2 ** attempt, 8))

    async def _run_connection(self, url: str, headers: dict) -> None:
        import sphn  # sphn >= 0.2: append_pcm / append_bytes return bytes / pcm directly

        self._opus_writer = sphn.OpusStreamWriter(SAMPLE_RATE)
        self._opus_reader = sphn.OpusStreamReader(SAMPLE_RATE)
        self._bstream = utils.audio.AudioByteStream(SAMPLE_RATE, NUM_CHANNELS,
                                                    samples_per_channel=FRAME_SAMPLES)
        old = self._msg_ch
        self._msg_ch = utils.aio.Chan[bytes]()
        old.close()
        # a new connection is a new conversation: nothing of the old one is still streaming
        self._draining = False
        self._server_speaking = False

        http = self._model._ensure_http_session()
        t0 = time.perf_counter()
        ws = await http.ws_connect(url, headers=headers, max_msg_size=0)
        self._report_connection_acquired(time.perf_counter() - t0)
        try:
            send = asyncio.create_task(self._send_loop(ws))
            recv = asyncio.create_task(self._recv_loop(ws))
            done, _ = await asyncio.wait([send, recv], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                t.result()
        finally:
            self._closing = True
            await utils.aio.cancel_and_wait(send, recv)
            with contextlib.suppress(Exception):
                await ws.close()
            self._closing = False

    async def _send_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        # The server reads (and drops) messages while it processes the prompt, before its
        # handshake; audio is not queued before then (push_audio), tool results cannot exist yet.
        await self._handshake.wait()
        async for msg in self._msg_ch:
            await ws.send_bytes(msg)

    async def _recv_loop(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.BINARY:
                if msg.type in (aiohttp.WSMsgType.ERROR,):
                    raise APIConnectionError(f"PersonaPlex websocket error: {ws.exception()}")
                continue
            data = msg.data
            if not data:
                continue
            kind, payload = data[0], data[1:]
            try:
                if kind == MSG_HANDSHAKE:
                    logger.info("personaplex: handshake, the model is live")
                    self._handshake.set()
                elif kind == MSG_AUDIO:
                    self._on_audio(payload)
                elif kind == MSG_TEXT:
                    self._on_text(payload)
                elif kind == MSG_META:
                    self._on_meta(payload)
            except Exception:
                logger.exception("personaplex: error handling a server message")
        if self._gen and not self._gen.done:
            self._finalize(interrupted=False)

    # -- server output ----------------------------------------------------------------------

    def _on_audio(self, opus: bytes) -> None:
        pcm = self._opus_reader.append_bytes(opus) if self._opus_reader is not None else None
        if pcm is None or len(pcm) == 0:
            return
        pcm16 = np.clip(pcm * 32768.0, -32768, 32767).astype(np.int16)
        voiced = _peak(pcm16) >= SILENT_PEAK
        # silence measured in audio time, not wall time: frames can arrive in bursts
        self._silent_s = 0.0 if voiced else self._silent_s + len(pcm16) / SAMPLE_RATE
        if self._draining:
            if not self._speech_events and not voiced:
                self._draining = False            # (no speech events) its audio has ended
            return
        if self._gen is None:
            # idle silence never opens a reply; without speech events, voice does
            if not voiced or self._speech_events:
                return
            self._start_generation()
        gen = self._gen
        if gen.first_token is None:
            gen.first_token = time.time()
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            gen.audio_ch.send_nowait(rtc.AudioFrame(
                data=pcm16.tobytes(), sample_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS,
                samples_per_channel=len(pcm16)))
        if not self._speech_events and self._silent_s >= self._opts.silence_end_s:
            self._finalize(interrupted=False)

    def _on_text(self, payload: bytes) -> None:
        if len(payload) == 1 and payload[0] in _SPECIAL_TOKENS:
            return
        text = payload.decode("utf-8", errors="ignore")
        if not text or self._draining:
            return
        if self._gen is None or self._end_timer is not None:
            # after the server ended an utterance only its trailing audio belongs to it
            self._start_generation()
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._gen.text_ch.send_nowait(text)
        self._gen.output_text += text

    def _on_meta(self, payload: bytes) -> None:
        try:
            meta = json.loads(payload.decode("utf-8"))
        except Exception:
            return
        if "speech_event" in meta:
            self._speech_events = True
            kind = (meta["speech_event"] or {}).get("type")
            if kind == "agent_speech_start":
                self._server_speaking = True
                if not self._draining and (self._gen is None or self._end_timer is not None):
                    self._start_generation()
            elif kind == "agent_speech_end":
                self._server_speaking = False
                if self._draining:
                    self._draining = False
                elif self._gen is not None:
                    self._end_timer = asyncio.get_running_loop().call_later(
                        self._opts.speech_tail_s, self._end_of_speech)
        elif "toolcall_event" in meta:
            self._on_tool_event(meta["toolcall_event"] or {})

    def _on_tool_event(self, ev: dict) -> None:
        kind = ev.get("type")
        fn = str(ev.get("function") or "")
        if kind == "result" and not self._opts.client_tools:
            logger.info("personaplex: server tool result %s -> model: %s", fn,
                        str(ev.get("result"))[:160])
            return
        if kind != "call":
            if kind in ("bad_json", "no_result", "error", "duplicate"):
                logger.info("personaplex: tool event %s: %s", kind,
                            fn or ev.get("body") or ev.get("error"))
            return
        if not self._opts.client_tools and fn not in AGENT_TOOLS:
            # Run by the server, its result injected there. The call carries a call_id either
            # way, so handing it on would have LiveKit run the tool a second time.
            logger.info("personaplex: tool call %s %s, run by the server", fn,
                        json.dumps(ev.get("arguments")))
            return
        cid = ev.get("call_id")
        if not cid:
            logger.warning("personaplex: tool call without call_id - is the server running "
                           "with --client-tools? (%s)", ev.get("function"))
            return
        if cid in self._issued_calls:
            return
        self._issued_calls.add(cid)
        args = ev.get("arguments") if isinstance(ev.get("arguments"), dict) else {}
        call = llm.FunctionCall(call_id=cid, name=str(ev.get("function") or ""),
                                arguments=json.dumps(args))
        logger.info("personaplex: tool call %s %s (%s)", call.name, call.arguments, cid)
        if self._gen is not None and not self._gen.done:
            # said while speaking ("let me check"): the call rides on that reply, which ends
            # when the model falls silent to wait for the result
            with contextlib.suppress(utils.aio.channel.ChanClosed):
                self._gen.function_ch.send_nowait(call)
            return
        # silent call: a response that carries only the call, closed at once so LiveKit runs it
        self._start_generation(with_message=False)
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._gen.function_ch.send_nowait(call)
        self._finalize(interrupted=False)

    def _end_of_speech(self) -> None:
        self._end_timer = None
        if self._gen is not None and not self._gen.done:
            self._finalize(interrupted=False)

    def _cancel_end_timer(self) -> None:
        if self._end_timer is not None:
            self._end_timer.cancel()
            self._end_timer = None

    # -- generations ------------------------------------------------------------------------

    def _start_generation(self, *, with_message: bool = True) -> None:
        if self._gen and not self._gen.done:
            self._finalize(interrupted=True)
        rid = utils.shortuuid("personaplex-turn-")
        gen = _Generation(
            message_ch=utils.aio.Chan[llm.MessageGeneration](),
            function_ch=utils.aio.Chan[llm.FunctionCall](),
            response_id=rid,
            text_ch=utils.aio.Chan[str](),
            audio_ch=utils.aio.Chan[rtc.AudioFrame](),
        )
        self._gen = gen
        if with_message:
            modalities: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
            modalities.set_result(["audio", "text"])
            gen.message_ch.send_nowait(llm.MessageGeneration(
                message_id=rid, text_stream=gen.text_ch, audio_stream=gen.audio_ch,
                modalities=modalities))
        reply_fut, self._reply_fut = self._reply_fut, None
        user_initiated = reply_fut is not None and not reply_fut.done()
        event = llm.GenerationCreatedEvent(
            message_stream=gen.message_ch, function_stream=gen.function_ch,
            user_initiated=user_initiated, response_id=rid)
        if user_initiated:
            reply_fut.set_result(event)
        else:
            self.emit("generation_created", event)

    def _finalize(self, *, interrupted: bool) -> None:
        gen = self._gen
        if gen is None or gen.done:
            return
        self._cancel_end_timer()
        gen.done = True
        gen.completed = time.time()
        for ch in (gen.text_ch, gen.audio_ch, gen.function_ch, gen.message_ch):
            if not ch.closed:
                ch.close()
        if gen.output_text:
            self._chat_ctx.add_message(role="assistant", content=gen.output_text, id=gen.response_id)
        self._gen = None
        self._emit_metrics(gen, interrupted)

    def _emit_metrics(self, gen: _Generation, interrupted: bool) -> None:
        if gen.first_token is None and not gen.output_text:
            return
        self.emit("metrics_collected", RealtimeModelMetrics(
            timestamp=gen.created, request_id=gen.response_id,
            ttft=(gen.first_token - gen.created) if gen.first_token else -1,
            duration=(gen.completed or time.time()) - gen.created, cancelled=interrupted,
            label=self._model.label, input_tokens=0, output_tokens=0, total_tokens=0,
            tokens_per_second=0,
            input_token_details=RealtimeModelMetrics.InputTokenDetails(
                audio_tokens=0, cached_tokens=0, text_tokens=0, cached_tokens_details=None,
                image_tokens=0),
            output_token_details=RealtimeModelMetrics.OutputTokenDetails(
                text_tokens=0, audio_tokens=0, image_tokens=0),
            metadata=Metadata(model_name=self._model.model, model_provider=self._model.provider)))

    # -- caller transcripts (the agent's STT) -----------------------------------------------

    async def _stt_loop(self) -> None:
        assert self._stt_stream is not None
        try:
            async for ev in self._stt_stream:
                self._on_stt_event(ev)
        except Exception:
            logger.exception("personaplex: caller transcription stopped")

    def _on_stt_event(self, ev: stt.SpeechEvent) -> None:
        kind = ev.type
        if kind == stt.SpeechEventType.START_OF_SPEECH:
            self._user_turn_started = time.time()
            self._user_item_id = utils.shortuuid("personaplex-user-")
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
            return
        if kind == stt.SpeechEventType.END_OF_SPEECH:
            self.emit("input_speech_stopped",
                      llm.InputSpeechStoppedEvent(user_transcription_enabled=True))
            return
        if kind not in (stt.SpeechEventType.INTERIM_TRANSCRIPT, stt.SpeechEventType.FINAL_TRANSCRIPT):
            return
        text = (ev.alternatives[0].text if ev.alternatives else "").strip()
        if not text:
            return
        final = kind == stt.SpeechEventType.FINAL_TRANSCRIPT
        item_id = self._user_item_id or utils.shortuuid("personaplex-user-")
        self.emit("input_audio_transcription_completed", llm.InputTranscriptionCompleted(
            item_id=item_id, transcript=text, is_final=final,
            turn_started_at=self._user_turn_started))
        if final:
            self._user_item_id = None
            self._user_turn_started = None
