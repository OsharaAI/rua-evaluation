#!/usr/bin/env python3
"""FDB-v3 LiveKit agent for NVIDIA Nemotron VoiceChat.

Same role as pp_agent.py (and the same run_v3.py contract: room-named toolset, the
``fdb_ready`` participant attribute, a rooms "closed" record, and per-call logging to
/tmp/agent_tool_calls.log) but the realtime model is LiveKit's OpenAI-realtime plugin
pointed at the VoiceChat proxy (:9000, OpenAI-Realtime-compatible) instead of moshi.server.

It reuses v3/lk_agent_tool.py's AssistantFnc (the 12 mock tools, which already log every
call to /tmp/agent_tool_calls.log in run_v3.py's format) and its VoiceAgent instructions
(the same system prompt the other cloud realtime providers get — the fair per-model prompt).

Run with the vcbridge conda env (livekit-agents 1.8.3 + livekit-plugins-openai 1.8.3):

    LIVEKIT_URL=ws://127.0.0.1:7890 LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=... \
    VOICECHAT_BASE_URL=http://127.0.0.1:9000/v1 VOICECHAT_API_KEY=... \
    VOICECHAT_MODEL_NAME=nemotron-voicechat FDB_V3_AGENT_PORT=8081 \
    ~/miniconda3/envs/vcbridge/bin/python vc_agent.py start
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

import lk_agent_tool as upstream  # noqa: E402  AssistantFnc, LatencyTracker, VoiceAgent, registry
from livekit import agents  # noqa: E402
from livekit.agents import AgentServer, AgentSession, llm  # noqa: E402
from livekit.agents.voice import room_io  # noqa: E402
from livekit.plugins import openai  # noqa: E402

logger = logging.getLogger("fdbv3.voicechat")

ROOMS_LOG = Path(os.environ.get("FDB_V3_ROOMS_LOG", HERE.parent / "logs" / "agent_rooms.jsonl"))
READY_ATTR = "fdb_ready"
WARMUP_S = float(os.environ.get("VC_WARMUP_S", "3.0"))

# Same 4 domains x 3 tools as pp_agent.py / benchmark_data_v2.json.
DOMAIN_TOOLS = {
    "travel_identity": ("search_flights", "book_flight", "update_identity_doc"),
    "finance_billing": ("get_card_benefits", "get_exchange_rate", "modify_autopay"),
    "housing_location": ("search_apartments", "calculate_commute", "update_search_filter"),
    "ecommerce_support": ("track_order", "search_products", "add_to_cart"),
}
ALL_TOOLS = tuple(t for tools in DOMAIN_TOOLS.values() for t in tools)
TOOLSETS = ("all12", "domain")
ROOM_RE = re.compile(r"^fdbv3-(all12|domain)-([a-z_]+)-[0-9a-f]+$")

PROXY_BASE = os.environ.get("VOICECHAT_BASE_URL", "http://127.0.0.1:9000/v1")
PROXY_KEY = os.environ.get("VOICECHAT_API_KEY", "")
VC_MODEL = os.environ.get("VOICECHAT_MODEL_NAME", "nemotron-voicechat")


def tools_for_room(name: str) -> tuple[str, str, tuple[str, ...]]:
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


server = (AgentServer(port=int(os.environ["FDB_V3_AGENT_PORT"]))
          if os.environ.get("FDB_V3_AGENT_PORT") else AgentServer())


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext) -> None:
    room = ctx.room.name
    toolset, domain, offered = tools_for_room(room)

    model = openai.realtime.RealtimeModel(
        model=VC_MODEL,
        base_url=PROXY_BASE,
        api_key=PROXY_KEY,
    )
    tracker = upstream.LatencyTracker()
    fnc = upstream.AssistantFnc(tracker, room)
    tools = [t for t in llm.find_function_tools(fnc) if t.info.name in offered]
    assert len(tools) == len(offered), (room, [t.info.name for t in tools])

    session = AgentSession(llm=model, tools=tools)

    closed = asyncio.Event()

    def _close(*_args) -> None:
        if closed.is_set():
            return
        closed.set()
        _append_jsonl(ROOMS_LOG, {"room": room, "event": "closed", "t": time.time(),
                                  "unanswered_calls": 0})

    @ctx.room.on("participant_disconnected")
    def _on_left(p) -> None:
        if not p.identity.startswith("agent-"):
            _close()

    async def _on_shutdown() -> None:
        _close()

    ctx.add_shutdown_callback(_on_shutdown)

    t0 = time.time()
    await session.start(
        room=ctx.room, agent=upstream.VoiceAgent(),
        room_options=room_io.RoomOptions(audio_input=room_io.AudioInputOptions(
            noise_cancellation=None, auto_gain_control=False)),
    )
    # Let the realtime session ingest the system prompt + tool schemas before the client
    # streams the clip (no exposed handshake event in the openai plugin; a short warmup).
    await asyncio.sleep(WARMUP_S)
    _append_jsonl(ROOMS_LOG, {"room": room, "event": "started", "toolset": toolset,
                              "domain": domain, "tools": list(offered), "url": PROXY_BASE,
                              "model": VC_MODEL, "handshake_s": round(time.time() - t0, 3)})
    await ctx.room.local_participant.set_attributes({READY_ATTR: "1"})
    logger.info("fdbv3-vc: %s live after %.1fs (%s, %d tools)",
                room, time.time() - t0, toolset, len(offered))


if __name__ == "__main__":
    agents.cli.run_app(server)
