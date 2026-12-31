"""pp_agent.py and lk_client.py without a GPU or a LiveKit server (LiveKit env):

  * room name <-> toolset/domain, and the tools offered per toolset;
  * the text prompt the agent builds (dumped to tests/out/prompts.json for test_prompt_tokens.py);
  * BenchSession against a fake PersonaPlex server speaking the --client-tools protocol: a call
    reaches LiveKit as a FunctionCall, its result goes back as 0x05, and the v3 call log gets the
    model's call with timestamps -- also a call LiveKit would reject, and one never answered;
  * lk_client.wait_ready on a fake room.

    cd v3_personaplex && ../.venv-v3lk/bin/python -m unittest tests.test_agent -v
"""

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent"))

import pp_agent  # noqa: E402
import lk_client  # noqa: E402
import personaplex_rt as pp  # noqa: E402
from aiohttp import web  # noqa: E402
from livekit.agents import llm  # noqa: E402

OUT = HERE / "out"


def offered_tools(room: str):
    _, _, names = pp_agent.tools_for_room(room)
    fnc = pp_agent.QuietFnc(pp_agent.upstream.LatencyTracker(), room)
    return [t for t in llm.find_function_tools(fnc) if t.info.name in names]


class RoomTest(unittest.TestCase):
    def test_round_trip(self):
        for ts in pp_agent.TOOLSETS:
            for dom, tools in pp_agent.DOMAIN_TOOLS.items():
                room = pp_agent.room_name(ts, dom, "ab12cd34")
                got = pp_agent.tools_for_room(room)
                self.assertEqual(got[:2], (ts, dom))
                self.assertEqual(got[2], pp_agent.ALL_TOOLS if ts == "all12" else tools)

    def test_twelve_distinct_tools(self):
        self.assertEqual(len(set(pp_agent.ALL_TOOLS)), 12)

    def test_unnamed_room_gets_all(self):
        self.assertEqual(pp_agent.tools_for_room("test-room")[2], pp_agent.ALL_TOOLS)

    def test_bad_names(self):
        with self.assertRaises(ValueError):
            pp_agent.room_name("all13", "travel_identity", "x")
        with self.assertRaises(ValueError):
            pp_agent.room_name("domain", "space", "x")

    def test_function_tools_match_names(self):
        for room in ("fdbv3-all12-travel_identity-0", "fdbv3-domain-housing_location-0"):
            names = pp_agent.tools_for_room(room)[2]
            self.assertEqual(sorted(t.info.name for t in offered_tools(room)), sorted(names))


class PromptTest(unittest.TestCase):
    """The prompt as the plugin builds it from v3's tools, no persona (glaive intro)."""

    def prompt(self, room):
        # what BenchSession._text_prompt sends: the plugin's plain schemas, minus pydantic titles
        schemas = [pp.plain_schema(s) for s in map(pp.tool_schema, offered_tools(room))]
        return pp.build_text_prompt("", [pp_agent.drop_titles(s) for s in schemas])

    def test_drop_titles_keeps_a_title_property(self):
        s = {"title": "X", "properties": {"title": {"type": "string", "title": "Title"}}}
        self.assertEqual(pp_agent.drop_titles(s), {"properties": {"title": {"type": "string"}}})

    def test_prompts(self):
        prompts = {"all12": self.prompt("fdbv3-all12-travel_identity-0")}
        for dom in pp_agent.DOMAIN_TOOLS:
            prompts[f"domain:{dom}"] = self.prompt(f"fdbv3-domain-{dom}-0")
        for key, p in prompts.items():
            self.assertTrue(p.startswith(pp.DEFAULT_TOOLS_HEADER + ' { "name": '), key)
            self.assertNotIn("e.g.", p)
            want = pp_agent.ALL_TOOLS if key == "all12" else pp_agent.DOMAIN_TOOLS[key[7:]]
            for name in pp_agent.ALL_TOOLS:
                self.assertEqual(f'"name": "{name}"' in p, name in want, (key, name))
        OUT.mkdir(exist_ok=True)
        (OUT / "prompts.json").write_text(json.dumps(prompts, indent=1))
        print(f"\n  all12 prompt: {len(prompts['all12'])} chars; written to {OUT / 'prompts.json'}")


class FakePersonaplex:
    """moshi.server --client-tools, scripted: handshake, then three tool calls -- a valid one
    (waits for its result), one with an argument add_to_cart does not take (LiveKit rejects it,
    still answered), and one left unanswered (room closes first)."""

    def __init__(self):
        self.prompts, self.results = [], []

    async def chat(self, request):
        ws = web.WebSocketResponse(max_msg_size=0)
        await ws.prepare(request)
        self.prompts.append(request.query.get("text_prompt", ""))
        results: asyncio.Queue = asyncio.Queue()

        async def recv():
            async for msg in ws:
                if msg.type == web.WSMsgType.BINARY and msg.data[:1] == b"\x05":
                    res = json.loads(msg.data[1:].decode())
                    self.results.append(res)
                    await results.put(res)

        async def call(cid, fn, args):
            await ws.send_bytes(b"\x04" + json.dumps({"toolcall_event": {
                "type": "call", "call_id": cid, "function": fn, "arguments": args}}).encode())

        async def script():
            await asyncio.sleep(0.05)
            await ws.send_bytes(b"\x00")
            await call("call_1", "search_flights", {"destination": "Tokyo", "date": "July 15"})
            await asyncio.wait_for(results.get(), 10)
            await call("call_2", "add_to_cart", {"item": "cat food"})
            await asyncio.wait_for(results.get(), 10)
            await call("call_3", "track_order", {"order_id": "CAT"})
            await asyncio.sleep(30)

        tasks = [asyncio.create_task(recv()), asyncio.create_task(script())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in tasks:
            t.cancel()
        return ws


class SessionTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake = FakePersonaplex()
        app = web.Application(handler_args={"max_line_size": 131072, "max_field_size": 131072})
        app.router.add_get("/api/chat", self.fake.chat)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        self.tmp = tempfile.TemporaryDirectory()
        pp_agent.TOOL_LOG = Path(self.tmp.name) / "agent_tool_calls.log"

    async def asyncTearDown(self):
        await self.runner.cleanup()
        self.tmp.cleanup()

    async def test_calls_results_and_log(self):
        room = "fdbv3-all12-travel_identity-feedf00d"
        tools = offered_tools(room)
        model = pp_agent.BenchModel(room=room, base_url=f"http://127.0.0.1:{self.port}",
                                    client_tools=True)
        sess = model.session()
        self.assertIs(model.last_session, sess)
        calls: list[llm.FunctionCall] = []

        def on_gen(ev):
            async def drain():
                async for fc in ev.function_stream:
                    calls.append(fc)
            asyncio.ensure_future(drain())
        sess.on("generation_created", on_gen)

        t0 = time.time()
        await sess.update_instructions("")
        await sess.update_tools(tools)
        await asyncio.wait_for(sess._handshake.wait(), 10)

        async def answer(n):
            for _ in range(200):
                if len(calls) >= n:
                    break
                await asyncio.sleep(0.02)
            fc = calls[n - 1]
            ctx = llm.ChatContext.empty()
            ctx.items.append(fc)
            ctx.items.append(llm.FunctionCallOutput(
                call_id=fc.call_id, name=fc.name, output='{"status": "success"}',
                is_error=fc.name == "add_to_cart"))
            await sess.update_chat_ctx(ctx)
            return fc

        fc1 = await answer(1)
        self.assertEqual((fc1.name, json.loads(fc1.arguments)),
                         ("search_flights", {"destination": "Tokyo", "date": "July 15"}))
        await answer(2)
        for _ in range(200):
            if len(calls) >= 3:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(sess.flush(), 1)
        await sess.aclose()
        await model.aclose()

        self.assertEqual([r["call_id"] for r in self.fake.results], ["call_1", "call_2"])
        self.assertTrue(self.fake.prompts[0].startswith(pp.DEFAULT_TOOLS_HEADER))
        self.assertNotIn('"title"', self.fake.prompts[0])
        self.assertEqual(self.fake.prompts[0], sess._text_prompt())
        lines = [json.loads(x) for x in pp_agent.TOOL_LOG.read_text().splitlines()]
        self.assertEqual([x["room"] for x in lines], [room] * 3)
        got = [x["call"] for x in lines]
        self.assertEqual([c["function"] for c in got], ["search_flights", "add_to_cart", "track_order"])
        self.assertEqual(got[1]["args"], {"item": "cat food"})   # as the model said it
        self.assertTrue(got[1]["is_error"])
        self.assertTrue(got[2]["unanswered"])
        self.assertNotIn("timestamp_end", got[2])
        for c in got:
            self.assertGreaterEqual(c["timestamp_start"], t0)
            if "timestamp_end" in c:
                self.assertGreaterEqual(c["timestamp_end"], c["timestamp_start"])


class FakeRoom:
    def __init__(self, participants=()):
        self.remote_participants = {p.identity: p for p in participants}
        self.handlers = {}

    def on(self, event, fn):
        self.handlers[event] = fn


def participant(identity, **attrs):
    return SimpleNamespace(identity=identity, attributes=dict(attrs))


class ReadyGateTest(unittest.IsolatedAsyncioTestCase):
    async def test_already_ready(self):
        room = FakeRoom([participant("agent-1", fdb_ready="1")])
        self.assertLess(await lk_client.wait_ready(room, 1), 0.5)

    async def test_becomes_ready(self):
        room = FakeRoom()
        task = asyncio.create_task(lk_client.wait_ready(room, 2))
        await asyncio.sleep(0.2)
        agent = participant("agent-1")
        room.handlers["participant_connected"](agent)
        self.assertFalse(task.done())
        agent.attributes["fdb_ready"] = "1"
        room.handlers["participant_attributes_changed"]({"fdb_ready": "1"}, agent)
        self.assertGreaterEqual(await task, 0.2)

    async def test_agent_error(self):
        room = FakeRoom([participant("agent-1", fdb_ready="error")])
        with self.assertRaises(RuntimeError):
            await lk_client.wait_ready(room, 1)

    async def test_timeout(self):
        with self.assertRaises(asyncio.TimeoutError):
            await lk_client.wait_ready(FakeRoom([participant("agent-1")]), 0.3)


if __name__ == "__main__":
    unittest.main()
