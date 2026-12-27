"""Requests and CLI failures that used to lose something on the way."""

import asyncio
import json
import sys

import pytest

from tests.test_serving_limits import answer, ask, claim

HALF = "cut \ud83d here"  # the first half of an emoji
PATHS = ["/v1/chat/completions", "/v1/messages", "/v1/responses"]


@pytest.mark.parametrize("path", PATHS)
async def test_half_an_emoji_is_replaced(gw, path):
    messages = [{"role": "user", "content": HALF + " \U0001f600 \u00e9"}]
    body = {"model": "claude-session", "max_tokens": 50, "input" if path == PATHS[2] else "messages": messages}
    # Escaped by hand, as JavaScript does it: httpx refuses to send this text.
    call = asyncio.create_task(gw.post(path, content=json.dumps(body), headers={"Content-Type": "application/json"}))
    while not call.done() and not (await gw.get("/api/bridge/pending")).json()["requests"]:
        await asyncio.sleep(0.02)
    req = await claim(gw)
    assert req["messages"][0]["content"] == "cut \ufffd here \U0001f600 \u00e9"
    await answer(gw, req, content="ok")
    assert (await call).status_code == 200


async def test_half_an_emoji_inside_tool_arguments(gw):
    """The arguments are JSON inside JSON, so the half only appears once they are parsed."""
    called = {"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"\\ud83d": ["\\ud83d"]}'}}
    call = await ask(gw, messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [called]}])
    req = await claim(gw)
    assert req["messages"][1]["tool_calls"][0]["arguments"] == {"\ufffd": ["\ufffd"]}
    await answer(gw, req, content="ok")
    assert (await call).status_code == 200


async def test_system_messages_in_input_stay_with_the_conversation(gw):
    async def step(**body):
        call = await ask(gw, PATHS[2], **body)
        req = await claim(gw)
        await answer(gw, req, content="ok")
        return req, (await call).json()["id"]

    one, first = await step(instructions="only now", input=[{"role": "developer", "content": "RULE"}, {"role": "user", "content": "a"}])
    two, second = await step(previous_response_id=first, input=[{"role": "system", "content": "MORE"}, {"role": "user", "content": "b"}])
    three, _ = await step(previous_response_id=second, instructions="new", input="c")
    assert [r["system"] for r in (one, two, three)] == ["only now\n\nRULE", "RULE\n\nMORE", "new\n\nRULE\n\nMORE"]
    assert [m["content"] for m in three["messages"]] == ["a", "ok", "b", "ok", "c"]


async def test_stream_reports_why_the_cli_stopped_early(gw, tmp_path):
    cli = tmp_path / "stops.py"
    cli.write_text("import sys\nsys.stderr.write('unknown option')\nsys.exit(2)\n")
    gw.app.state.headless.command_prefix = [sys.executable, str(cli)]
    body = {"model": "claude-headless", "stream": True, "messages": [{"role": "user", "content": "x" * 190_000}]}
    r = await asyncio.wait_for(gw.post(PATHS[0], json=body), 30)
    assert "exited 2" in r.text and "unknown option" in r.text
    assert [e["status"] for e in (await gw.get("/api/executions")).json()] == ["failed"]
