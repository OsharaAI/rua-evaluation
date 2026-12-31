#!/usr/bin/env python3
"""FDB-v3 LiveKit agent for PersonaPlex: v3's tool agent (v3/lk_agent_tool.py) with the
production PersonaPlex realtime model (personaplex_rt.py, a verbatim copy of
personaplex-integration/voice-agent-livekit/realtime/personaplex.py) in place of a cloud API.

What differs from lk_agent_tool.py, and why:

  model      personaplex_rt.RealtimeModel(client_tools=True) against our own moshi.server
             --client-tools (PERSONAPLEX_URL): the model's tool calls come to this agent, which
             runs v3's mock APIs (the same AssistantFnc tools, same latency profile) and sends
             the result back for injection. Session wiring as prod's realtime/session.py: no
             STT/TTS/VAD, raw room audio (no noise cancellation, no AGC), no AEC warmup.
  prompt     no persona: v3's VoiceAgent instructions are a text-LLM prompt the fine-tune never
             saw, so the plugin's no-persona glaive intro + the tool schemas is used (the trained
             format). Descriptions are made plain by the plugin, as in prod.
  toolset    per room, from its name ``fdbv3-<toolset>-<domain>-<hex>`` (run_v3.py names them):
             all12 = the 12 v3 tools (as every other provider gets), domain = only the 3 tools
             of the clip's domain.
  call log   every call the MODEL made is logged to /tmp/agent_tool_calls.log (the file and
             format run_tool_benchmark.py reads), including calls whose arguments LiveKit then
             rejects: timestamp_start when the server announced the call, timestamp_end when its
             result went back to the server. AssistantFnc's own logging is turned off, it only
             sees calls that validated.
  ready      after the server's handshake (the voice + text prompt are processed; the 12-tool
             prompt takes a while) the agent sets the participant attribute fdb_ready=1;
             lk_client.py streams the clip only then, so no user audio is dropped before the
             model is live (the plugin drops audio until the handshake).
  rooms log  logs/agent_rooms.jsonl: toolset, tools, the exact text prompt and handshake time per
             room, and a "closed" record once its calls are flushed (run_v3.py waits for it).

    PERSONAPLEX_URL=http://127.0.0.1:8998 LIVEKIT_URL=... python pp_agent.py start

FDB_V3_AGENT_PORT sets the worker's health-check HTTP port (LiveKit's default 8081), so several
agents (one per bench_v3_multi.sh lane) can run on one box.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent.parent / "v3"
sys.path[:0] = [str(HERE), str(V3)]

# lk_agent_tool reads --latency from argv at import and loads v3/.env.local (absent here: the
# bench passes LIVEKIT_* in the environment, which load_dotenv never overrides).
import lk_agent_tool as upstream  # noqa: E402
import latency_injector  # noqa: E402  (v3's; lk_agent_tool's mock-API registry uses it)
import personaplex_rt as pp  # noqa: E402
from livekit import agents  # noqa: E402
from livekit.agents import Agent, AgentServer, AgentSession, llm  # noqa: E402
from livekit.agents.voice import room_io  # noqa: E402

logger = logging.getLogger("fdbv3.personaplex")

TOOL_LOG = Path("/tmp/agent_tool_calls.log")          # read by v3/run_tool_benchmark.py
ROOMS_LOG = Path(os.environ.get("FDB_V3_ROOMS_LOG", HERE.parent / "logs" / "agent_rooms.jsonl"))
READY_ATTR = "fdb_ready"
HANDSHAKE_TIMEOUT_S = float(os.environ.get("PP_HANDSHAKE_TIMEOUT_S", "180"))

# v3 README "Available Tools": 4 domains x 3 tools (domain ids as in benchmark_data_v2.json).
DOMAIN_TOOLS = {
    "travel_identity": ("search_flights", "book_flight", "update_identity_doc"),
    "finance_billing": ("get_card_benefits", "get_exchange_rate", "modify_autopay"),
    "housing_location": ("search_apartments", "calculate_commute", "update_search_filter"),
    "ecommerce_support": ("track_order", "search_products", "add_to_cart"),
}
ALL_TOOLS = tuple(t for tools in DOMAIN_TOOLS.values() for t in tools)
TOOLSETS = ("all12", "domain")
ROOM_RE = re.compile(r"^fdbv3-(all12|domain)-([a-z_]+)-[0-9a-f]+$")


def room_name(toolset: str, domain: str, suffix: str) -> str:
    if toolset not in TOOLSETS or domain not in DOMAIN_TOOLS:
        raise ValueError(f"bad toolset/domain {toolset!r}/{domain!r}")
    return f"fdbv3-{toolset}-{domain}-{suffix}"


def tools_for_room(name: str) -> tuple[str, str, tuple[str, ...]]:
    """(toolset, domain, tool names offered) for a room named by room_name(). A room not named
    that way (a manual test) gets all 12."""
    m = ROOM_RE.match(name)
    if not m:
        return "all12", "", ALL_TOOLS
    toolset, domain = m.groups()
    if domain not in DOMAIN_TOOLS:
        raise ValueError(f"room {name!r}: unknown domain {domain!r}")
    return toolset, domain, ALL_TOOLS if toolset == "all12" else DOMAIN_TOOLS[domain]


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# v3's mock APIs simulate API latency with time.sleep() inside the tool call. On the agent's event
# loop that freezes audio in and out for 0.1-1 s per call (457 "event loop blocked" warnings in the
# 2026-11-02 run). Same profile, same draws: the sleep is recorded here and awaited before the result
# goes back to the model (BenchSession.update_chat_ctx), so the result is exactly as late as before
# and the call's timestamp_end still includes it.
_DEFERRED_DELAYS: list[float] = []


class _DeferredSleepTime:
    def __getattr__(self, name):
        return getattr(time, name)

    @staticmethod
    def sleep(seconds: float) -> None:
        _DEFERRED_DELAYS.append(float(seconds))


latency_injector.time = _DeferredSleepTime()


class QuietFnc(upstream.AssistantFnc):
    """v3's tools and mock APIs; calls are logged by BenchSession instead (see module doc)."""

    def log_tool_call(self, func_name, args, t_start, t_end):
        pass


def drop_titles(node):
    """A schema without pydantic's "title" strings ("Product Id", "AddToCartArgs"): LiveKit derives
    the decorated v3 tools' schemas through pydantic, and the fine-tune's glaive schemas carry no
    titles. A property that is itself named "title" is a dict, so it stays."""
    if isinstance(node, list):
        return [drop_titles(v) for v in node]
    if not isinstance(node, dict):
        return node
    return {k: drop_titles(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}


class BenchSession(pp.RealtimeSession):
    """The prod session plus the v3 call log, and tool schemas without pydantic titles."""

    def __init__(self, realtime_model: "BenchModel") -> None:
        super().__init__(realtime_model)
        self.room = realtime_model.room
        self._pending: dict[str, dict] = {}            # call_id -> call record, not yet answered
        realtime_model.last_session = self

    def _text_prompt(self) -> str:
        return pp.build_text_prompt(self._instructions or "",
                                    [drop_titles(s) for s in self._tool_schemas or []],
                                    self._opts.tools_header)

    def _on_tool_event(self, ev: dict) -> None:
        cid = ev.get("call_id")
        if ev.get("type") == "call" and cid and cid not in self._pending \
                and cid not in self._issued_calls:
            args = ev.get("arguments")
            self._pending[cid] = {"function": str(ev.get("function") or ""),
                                  "args": args if isinstance(args, dict) else {},
                                  "timestamp_start": time.time()}
        super()._on_tool_event(ev)

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        answered = set(self._answered_calls)
        if _DEFERRED_DELAYS:                       # the mock API's latency, without blocking
            delay = sum(_DEFERRED_DELAYS)
            _DEFERRED_DELAYS.clear()
            await asyncio.sleep(delay)
        await super().update_chat_ctx(chat_ctx)
        now = time.time()
        for item in chat_ctx.items:
            cid = getattr(item, "call_id", "")
            if getattr(item, "type", "") != "function_call_output" or cid in answered \
                    or cid not in self._answered_calls or cid not in self._pending:
                continue
            call = self._pending.pop(cid)
            call.update(timestamp_end=now, is_error=bool(getattr(item, "is_error", False)),
                        output=str(getattr(item, "output", "") or "")[:400])
            self._log_call(call)

    def flush(self) -> int:
        """Log the calls that never got a result (room closed first)."""
        n = len(self._pending)
        for call in self._pending.values():
            call["unanswered"] = True
            self._log_call(call)
        self._pending.clear()
        return n

    def _log_call(self, call: dict) -> None:
        _append_jsonl(TOOL_LOG, {"room": self.room, "call": call})
        logger.info("fdbv3: call %s %s", call["function"], json.dumps(call["args"]))


class BenchModel(pp.RealtimeModel):
    def __init__(self, *, room: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.room = room
        self.last_session: BenchSession | None = None

    def session(self, *, turn_detection_disabled: bool = False) -> BenchSession:
        sess = BenchSession(self)
        self._sessions.add(sess)
        return sess


class BenchAgent(Agent):
    def __init__(self) -> None:
        # Empty persona: the plugin falls back to the glaive tools intro (see module doc).
        super().__init__(instructions="")


server = (AgentServer(port=int(os.environ["FDB_V3_AGENT_PORT"]))
          if os.environ.get("FDB_V3_AGENT_PORT") else AgentServer())


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext) -> None:
    room = ctx.room.name
    toolset, domain, offered = tools_for_room(room)
    model = BenchModel(
        room=room,
        base_url=os.environ.get("PERSONAPLEX_URL", "http://127.0.0.1:8998"),
        api_key=os.environ.get("PERSONAPLEX_API_KEY", ""),
        voice=os.environ.get("PP_VOICE", pp.DEFAULT_VOICE),
        client_tools=True,
    )
    tools = [t for t in llm.find_function_tools(QuietFnc(upstream.LatencyTracker(), room))
             if t.info.name in offered]
    assert len(tools) == len(offered), (room, [t.info.name for t in tools])
    session = AgentSession(llm=model, tools=tools, aec_warmup_duration=0.0, user_away_timeout=None)
    t0 = time.time()
    closed = asyncio.Event()

    def _close(*_args) -> None:
        if closed.is_set():
            return
        closed.set()
        sess = model.last_session
        unanswered = sess.flush() if sess else 0
        _append_jsonl(ROOMS_LOG, {"room": room, "event": "closed", "t": time.time(),
                                  "unanswered_calls": unanswered})

    @ctx.room.on("participant_disconnected")
    def _on_left(p) -> None:
        if not p.identity.startswith("agent-"):
            _close()

    async def _on_shutdown() -> None:              # LiveKit awaits shutdown callbacks
        _close()

    ctx.add_shutdown_callback(_on_shutdown)

    await session.start(
        room=ctx.room, agent=BenchAgent(),
        room_options=room_io.RoomOptions(audio_input=room_io.AudioInputOptions(
            noise_cancellation=None, auto_gain_control=False)),
    )
    sess = model.last_session
    rec = {"room": room, "event": "started", "toolset": toolset, "domain": domain,
           "tools": list(offered), "url": model._opts.base_url, "voice": model._opts.voice}
    try:
        await asyncio.wait_for(sess._handshake.wait(), timeout=HANDSHAKE_TIMEOUT_S)
        rec["handshake_s"] = round(time.time() - t0, 3)
        rec["prompt"] = sess._text_prompt()
        _append_jsonl(ROOMS_LOG, rec)
        await ctx.room.local_participant.set_attributes({READY_ATTR: "1"})
        logger.info("fdbv3: %s live after %.1fs (%s, %d tools)", room, rec["handshake_s"],
                    toolset, len(offered))
    except asyncio.TimeoutError:
        rec["error"] = f"no handshake from {model._opts.base_url} in {HANDSHAKE_TIMEOUT_S:.0f}s"
        _append_jsonl(ROOMS_LOG, rec)
        logger.error("fdbv3: %s", rec["error"])
        await ctx.room.local_participant.set_attributes({READY_ATTR: "error"})


if __name__ == "__main__":
    agents.cli.run_app(server)
