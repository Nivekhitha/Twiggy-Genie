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
        assert request.extensions["timeout"]["connect"] == 10.0
        assert request.extensions["timeout"]["read"] == 60.0
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "search_restaurants"
        assert body["stream"] is True
        chunks = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call-1",
                                    "function": {
                                        "name": "search_restaurants",
                                        "arguments": '{"cuisine":',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": '"chinese"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            },
        ]
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            + "data: [DONE]\n\n",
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
        assert request.headers["x-goog-api-key"] == "gemini-key"
        assert "key" not in request.url.params
        body = json.loads(request.content)
        assert body["tools"][0]["functionDeclarations"][0]["name"] == (
            "search_restaurants"
        )
        return httpx.Response(
            200,
            text=(
                'data: {"candidates":[{"content":{"parts":[{"functionCall":'
                '{"name":"search_restaurants","args":{"cuisine":"south indian"}}}]}}],'
                '"usageMetadata":{"promptTokenCount":80,"candidatesTokenCount":10,'
                '"totalTokenCount":90}}\n\n'
            ),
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


def test_gemini_thought_signature_is_replayed_before_function_response(tmp_path):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        assert request.headers["x-goog-api-key"] == "gemini-key"
        assert "key" not in request.url.params
        if calls == 1:
            return httpx.Response(
                200,
                text=(
                    'data: {"candidates":[{"content":{"parts":[{"functionCall":'
                    '{"name":"search_restaurants","args":{"cuisine":"chinese"}},'
                    '"thoughtSignature":"sig-123"}]}}]}\n\n'
                ),
            )
        body = json.loads(request.content)
        model_turn, response_turn = body["contents"][-2:]
        assert model_turn["parts"][0]["functionCall"]["name"] == (
            "search_restaurants"
        )
        assert model_turn["parts"][0]["thoughtSignature"] == "sig-123"
        assert "functionResponse" in response_turn["parts"][0]
        return httpx.Response(
            200,
            text='data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}\n\n',
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            response = await adapter.complete(
                [{"role": "user", "content": "Find Chinese food"}],
                TOOLS,
            )
            call = response.tool_calls[0]
            assert call.thought_signature == "sig-123"
            messages = [
                {"role": "user", "content": "Find Chinese food"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                            "thought_signature": call.thought_signature,
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": call.name,
                    "content": '{"result": []}',
                },
            ]
            async for _ in adapter.stream_chat(messages, TOOLS):
                pass

    asyncio.run(run())
    assert calls == 2


def test_gemini_empty_candidates_is_not_a_stream_error(tmp_path):
    async def handler(_request):
        return httpx.Response(
            200,
            text='data: {"candidates":[]}\n\n',
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            deltas = [
                delta
                async for delta in adapter.stream_chat(
                    [{"role": "user", "content": "Hello"}],
                    TOOLS,
                )
            ]
            assert deltas == []

    asyncio.run(run())


def test_gemini_empty_candidates_retries_and_logs_exact_error(
    tmp_path,
    monkeypatch,
    caplog,
):
    attempts = 0

    async def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(200, text='data: {"candidates":[]}\n\n')
        return httpx.Response(
            200,
            text='data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}\n\n',
        )

    async def no_sleep(_seconds):
        pass

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            deltas = [
                delta
                async for delta in adapter.stream_chat(
                    [{"role": "user", "content": "Hello"}],
                    TOOLS,
                )
            ]
            assert "".join(delta.text for delta in deltas) == "ok"

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    caplog.set_level("ERROR", logger=llm.__name__)
    asyncio.run(run())
    assert attempts == 3
    assert "Gemini stream failed" not in caplog.text


def test_gemini_stream_logs_exact_redacted_exception(tmp_path, monkeypatch, caplog):
    async def handler(_request):
        raise httpx.ReadTimeout("api_key=gemini-key")

    async def no_sleep(_seconds):
        pass

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            with pytest.raises(RuntimeError):
                async for _ in adapter.stream_chat([], TOOLS):
                    pass

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    caplog.set_level("ERROR", logger=llm.__name__)
    asyncio.run(run())
    assert "Gemini stream failed: ReadTimeout: api_key=[REDACTED]" in caplog.text
    assert "gemini-key" not in caplog.text


def test_create_adapter_requires_provider_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY is required"):
        llm.create_llm_adapter(httpx.AsyncClient())


def test_create_adapter_uses_configured_telemetry_path(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_TELEMETRY_PATH", "custom/telemetry.jsonl")
    adapter = llm.create_llm_adapter(httpx.AsyncClient())
    assert adapter.telemetry_path.as_posix() == "custom/telemetry.jsonl"


def test_create_groq_fallback_adapter_uses_expected_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    adapter = llm.create_groq_fallback_adapter(httpx.AsyncClient())
    assert adapter.provider == "groq"
    assert adapter.model == "openai/gpt-oss-120b"
    assert adapter.api_key == "test-key"


def test_stream_chat_yields_text_deltas_and_retries(tmp_path):
    attempts = 0

    async def handler(_request):
        del _request
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="slow down")
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
                "data: [DONE]\n\n"
            ),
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
            )
            deltas = [
                delta
                async for delta in adapter.stream_chat(
                    [{"role": "user", "content": "Say hello"}],
                    TOOLS,
                )
            ]
            assert "".join(delta.text for delta in deltas) == "Hello world"
        assert attempts == 2
        record = json.loads(telemetry.read_text(encoding="utf-8"))
        assert record["error"] is None

    asyncio.run(run())


def test_429_honors_retry_after_and_retries_once(tmp_path, monkeypatch):
    attempts = 0
    sleeps = []

    async def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "5"},
                text="slow down",
            )
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            + "data: [DONE]\n\n",
        )

    async def no_sleep(seconds):
        sleeps.append(seconds)

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="groq",
                model="test-model",
                api_key="groq-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            deltas = [
                delta
                async for delta in adapter.stream_chat(
                    [{"role": "user", "content": "Hello"}],
                    TOOLS,
                )
            ]
            assert "".join(delta.text for delta in deltas) == "ok"

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    asyncio.run(run())
    assert attempts == 2
    assert sleeps == [5.0]


def test_429_retries_once_then_raises(tmp_path, monkeypatch):
    attempts = 0

    async def handler(_request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, text="slow down")

    async def no_sleep(_seconds):
        pass

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="groq",
                model="test-model",
                api_key="groq-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            with pytest.raises(httpx.HTTPStatusError):
                async for _ in adapter.stream_chat(
                    [{"role": "user", "content": "Hello"}],
                    TOOLS,
                ):
                    pass

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    asyncio.run(run())
    assert attempts == 2


def test_gemini_stream_retries_read_timeout(tmp_path, monkeypatch):
    attempts = 0

    async def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("slow Gemini response")
        return httpx.Response(
            200,
            text='data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}\n\n',
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            deltas = [
                delta
                async for delta in adapter.stream_chat(
                    [{"role": "user", "content": "Hello"}],
                    TOOLS,
                )
            ]
            assert "".join(delta.text for delta in deltas) == "ok"

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    asyncio.run(run())
    assert attempts == 2


def test_gemini_stream_timeout_has_clear_error(tmp_path, monkeypatch):
    async def handler(_request):
        raise httpx.ReadTimeout("slow Gemini response")

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="gemini-key",
                client=client,
                telemetry_path=str(tmp_path / "telemetry.jsonl"),
            )
            with pytest.raises(
                RuntimeError,
                match="Gemini streaming request timed out after 3 attempts",
            ):
                async for _ in adapter.stream_chat([], TOOLS):
                    pass

    async def no_sleep(_seconds):
        pass

    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    asyncio.run(run())


def test_api_key_is_redacted_from_telemetry(tmp_path):
    attempts = 0

    async def handler(_request):
        nonlocal attempts
        attempts += 1
        del _request
        return httpx.Response(500, text="provider failed")

    async def run():
        telemetry = tmp_path / "telemetry.jsonl"
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = llm.LLMAdapter(
                provider="gemini",
                model="test-model",
                api_key="secret-key",
                client=client,
                telemetry_path=str(telemetry),
            )
            with pytest.raises(httpx.HTTPStatusError):
                async for _ in adapter.stream_chat([], TOOLS):
                    pass
        record = json.loads(telemetry.read_text(encoding="utf-8"))
        assert attempts == 5
        assert "secret-key" not in record["error"]
        assert "[REDACTED]" not in record["error"]

    asyncio.run(run())
