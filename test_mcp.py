import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import llm
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


class FakeChatLLM:
    async def stream_chat(self, messages, tools):
        del tools
        if any(message.get("role") == "tool" for message in messages):
            yield llm.ProviderDelta(text="real MCP worked")
        else:
            yield llm.ProviderDelta(
                tool_call=llm.ToolCall(
                    id="call-search",
                    name="search_restaurants",
                    arguments={},
                )
            )


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(tmp_path, command=None):
    port = free_port()
    env = os.environ.copy()
    env["DB_PATH"] = str(tmp_path / "mcp.db")
    env["PORT"] = str(port)
    process = subprocess.Popen(
        command or [sys.executable, "server.py"],
        cwd=Path(__file__).parent,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"MCP server exited with status {process.returncode}")
        try:
            response = httpx.post(
                url + "/api/eval/token",
                json={
                    "diet": "veg",
                    "allergens": ["peanuts"],
                    "city": "chennai",
                    "budget": 500,
                },
                timeout=0.5,
            )
            if response.status_code == 200:
                return process, url, response.json()["token"]
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    process.terminate()
    process.wait(timeout=5)
    raise RuntimeError("MCP server did not become ready")


def tool_text(result):
    return "\n".join(content.text for content in result.content)


def status_codes(error):
    codes = []

    def walk(item):
        if isinstance(item, httpx.HTTPStatusError):
            codes.append(item.response.status_code)
        if isinstance(item, BaseExceptionGroup):
            for child in item.exceptions:
                walk(child)

    walk(error)
    return codes


async def exercise_mcp(url, token):
    async with httpx.AsyncClient(headers={"Authorization": "Bearer " + token}) as client:
        async with streamable_http_client(url + "/mcp", http_client=client) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                assert [tool.name for tool in tools] == [
                    "search_restaurants",
                    "get_menu",
                    "add_to_cart",
                    "view_cart",
                    "preview_order",
                    "place_order",
                    "track_order",
                    "cancel_order",
                ]
                assert all(tool.outputSchema and tool.outputSchema["type"] == "object"
                           for tool in tools)
                for tool in tools:
                    converted = llm.gemini_schema(tool.inputSchema)
                    assert "anyOf" not in json.dumps(converted)
                    assert '"type": "null"' not in json.dumps(converted)

                search = await session.call_tool("search_restaurants", {})
                assert not search.isError
                restaurant = search.structuredContent["result"][0]

                menu = await session.call_tool(
                    "get_menu", {"restaurant_id": restaurant["id"]}
                )
                assert not menu.isError
                dish = menu.structuredContent["result"][0]

                added = await session.call_tool(
                    "add_to_cart", {"dish_id": dish["id"], "quantity": 1}
                )
                assert not added.isError
                assert added.structuredContent["items"][0]["dish_id"] == dish["id"]

                cart = await session.call_tool("view_cart", {})
                assert not cart.isError
                assert cart.structuredContent["items"]

                preview = await session.call_tool("preview_order", {})
                assert not preview.isError
                confirmation_id = preview.structuredContent["confirmation_id"]

                catalogue = json.loads(
                    (Path(__file__).parent / "data" / "dishes.json").read_text(
                        encoding="utf-8"
                    )
                )
                blocked_dish = next(
                    dish
                    for dish in catalogue
                    if dish["restaurant_id"] == restaurant["id"]
                    and (
                        dish["veg_type"] != "veg"
                        or "peanut" in dish["allergens"]
                    )
                )
                blocked = await session.call_tool(
                    "add_to_cart",
                    {"dish_id": blocked_dish["id"], "quantity": 1},
                )
                assert blocked.isError
                assert "BLOCKED_" in tool_text(blocked)

                rejected = await session.call_tool(
                    "place_order", {"confirmation_id": "invalid"}
                )
                assert rejected.isError
                assert "INVALID_CONFIRMATION" in tool_text(rejected)

                placed = await session.call_tool(
                    "place_order", {"confirmation_id": confirmation_id}
                )
                assert not placed.isError
                order_id = placed.structuredContent["order_id"]

                tracked = await session.call_tool(
                    "track_order", {"order_id": order_id}
                )
                assert not tracked.isError
                assert tracked.structuredContent["status"] == "PLACED"

                cancelled = await session.call_tool(
                    "cancel_order", {"order_id": order_id}
                )
                assert not cancelled.isError
                assert cancelled.structuredContent["status"] == "CANCELLED"


async def assert_unauthorized(url):
    caught = None
    try:
        async with httpx.AsyncClient() as client:
            async with streamable_http_client(url + "/mcp", http_client=client) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
    except BaseException as error:
        caught = error
    assert caught is not None
    assert 401 in status_codes(caught)


def test_mcp_http_integration(tmp_path):
    process, url, token = start_server(tmp_path)
    try:
        asyncio.run(assert_unauthorized(url))
        asyncio.run(exercise_mcp(url, token))
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_chat_http_integration_with_real_mcp(tmp_path):
    command = [
        sys.executable,
        "-c",
        (
            "import os, test_mcp, server, uvicorn; "
            "server.chat_backend.adapter_factory = "
            "lambda _: test_mcp.FakeChatLLM(); "
            "uvicorn.run(server.app, host='127.0.0.1', "
            "port=int(os.environ['PORT']))"
        ),
    ]
    process, url, token = start_server(tmp_path, command)
    try:
        response = httpx.post(
            url + "/api/chat",
            headers={"Authorization": "Bearer " + token},
            json={"message": "find a restaurant", "session_id": "chat-http"},
            timeout=10,
        )
        assert response.status_code == 200
        assert "event: tool_call" in response.text
        assert "event: tool_result" in response.text
        assert "event: text_delta" in response.text
        assert "real MCP worked" in response.text
    finally:
        process.terminate()
        process.wait(timeout=5)
