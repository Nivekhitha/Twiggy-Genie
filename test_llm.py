import asyncio
import json

import httpx
import pytest

import llm


TOOLS = [
    {
        "name": "search_restaurants",
        "description": "Search restaurants",
        "inputSchema": {
            "type": "object",
            "properties": {"cuisine": {"type": "string"}},
        },
    }
]


def test_groq_adapter_records_usage_cost_and_tool_calls(tmp_path):
    async def handler(request):
        assert request.headers["Authorization"] == "Bearer groq-key"
        assert request.url.host == "api.groq.com"
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "search_restaurants"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_restaurants",
                                        "arguments": '{"cuisine":"chinese"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            },
        )

    async def run():
        telemetry = tmp_path / "telemetry.jsonl"
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="groq",
                model="test-model",
                api_key="groq-key",
                client=client,
                telemetry_path=str(telemetry),
                input_cost_per_million=1.0,
                output_cost_per_million=2.0,
            )
            response = await adapter.complete(
                [{"role": "user", "content": "Find Chinese food"}],
                TOOLS,
            )
            assert response.tool_calls[0].arguments == {"cuisine": "chinese"}
            assert response.input_tokens == 100
            assert response.output_tokens == 20
        record = json.loads(telemetry.read_text(encoding="utf-8"))
        assert record["provider"] == "groq"
        assert record["input_tokens"] == 100
        assert record["output_tokens"] == 20
        assert record["tool_count"] == 1
        assert record["cost"] == pytest.approx(0.00014)

    asyncio.run(run())


def test_gemini_adapter_maps_tools_and_usage(tmp_path):
    async def handler(request):
        assert request.url.params["key"] == "gemini-key"
        body = json.loads(request.content)
        assert body["tools"][0]["functionDeclarations"][0]["name"] == (
            "search_restaurants"
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search_restaurants",
                                        "args": {"cuisine": "south indian"},
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 80,
                    "candidatesTokenCount": 10,
                    "totalTokenCount": 90,
                },
            },
        )

    async def run():
        telemetry = tmp_path / "telemetry.jsonl"
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(telemetry),
            )
            response = await adapter.complete(
                [{"role": "user", "content": "Find South Indian food"}],
                TOOLS,
            )
            assert response.tool_calls[0].arguments == {"cuisine": "south indian"}
            assert response.total_tokens == 90
        record = json.loads(telemetry.read_text(encoding="utf-8"))
        assert record["cost"] is None
        assert record["tool_count"] == 1

    asyncio.run(run())


def test_create_adapter_requires_provider_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY is required"):
        llm.create_llm_adapter(httpx.AsyncClient())
