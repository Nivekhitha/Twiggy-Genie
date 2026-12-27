import json
import logging
import os
import time
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator, AsyncIterator

import httpx

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None


@dataclass
class ProviderResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None


@dataclass
class ProviderDelta:
    text: str = ""
    tool_call: ToolCall | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class LLMAdapter:
    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        client: httpx.AsyncClient,
        telemetry_path: str,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
    ):
        self.provider = provider.lower()
        self.model = model
        self.api_key = api_key
        self.client = client
        self.telemetry_path = Path(telemetry_path)
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        text = []
        calls = []
        input_tokens = output_tokens = total_tokens = None
        async for delta in self.stream_chat(messages, tools):
            text.append(delta.text)
            if delta.tool_call:
                calls.append(delta.tool_call)
            if delta.input_tokens is not None:
                input_tokens = delta.input_tokens
            if delta.output_tokens is not None:
                output_tokens = delta.output_tokens
            if delta.total_tokens is not None:
                total_tokens = delta.total_tokens
        return ProviderResponse(
            text="".join(text),
            tool_calls=calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[ProviderDelta]:
        started = time.perf_counter()
        error = None
        input_tokens = output_tokens = total_tokens = None
        tool_count = 0
        self._tool_fragments = {}
        self._gemini_call_count = 0
        try:
            if self.provider == "groq":
                stream = self._groq_stream(messages, tools)
            elif self.provider == "gemini":
                stream = self._gemini_stream(messages, tools)
            else:
                raise ValueError(f"unsupported LLM provider: {self.provider}")
            async for delta in stream:
                if delta.tool_call:
                    tool_count += 1
                if delta.input_tokens is not None:
                    input_tokens = delta.input_tokens
                if delta.output_tokens is not None:
                    output_tokens = delta.output_tokens
                if delta.total_tokens is not None:
                    total_tokens = delta.total_tokens
                yield delta
        except Exception as exc:
            error = self._safe_error(exc)
            if self.provider == "gemini":
                logger.error("Gemini stream failed: %s", error)
            raise
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            cost = self._cost_tokens(input_tokens, output_tokens)
            record = {
                "provider": self.provider,
                "model": self.model,
                "latency_ms": round(latency_ms, 3),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cost": cost,
                "tool_count": tool_count,
                "error": error,
            }
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with self.telemetry_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, sort_keys=True) + "\n")

    def _safe_error(self, exc: Exception) -> str:
        message = f"{type(exc).__name__}: {exc}"
        return message.replace(self.api_key, "[REDACTED]")

    def _cost(self, response: ProviderResponse | None) -> float | None:
        if (
            response is None
            or response.input_tokens is None
            or response.output_tokens is None
            or self.input_cost_per_million is None
            or self.output_cost_per_million is None
        ):
            return None
        return (
            response.input_tokens * self.input_cost_per_million / 1_000_000
            + response.output_tokens * self.output_cost_per_million / 1_000_000
        )

    def _cost_tokens(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> float | None:
        if (
            input_tokens is None
            or output_tokens is None
            or self.input_cost_per_million is None
            or self.output_cost_per_million is None
        ):
            return None
        return (
            input_tokens * self.input_cost_per_million / 1_000_000
            + output_tokens * self.output_cost_per_million / 1_000_000
        )

    @asynccontextmanager
    async def _stream_request(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> AsyncGenerator[httpx.Response, None]:
        attempts = min(5, max(1, int(os.getenv("LLM_MAX_RETRIES", "5"))))
        timeout = httpx.Timeout(60.0, connect=10.0, read=60.0)
        retried_429 = False
        for attempt in range(attempts):
            try:
                async with self.client.stream(
                    method,
                    url,
                    timeout=timeout,
                    **kwargs,
                ) as response:
                    if response.status_code in {429, *range(500, 600)}:
                        await response.aread()
                        if response.status_code == 429:
                            if retried_429:
                                response.raise_for_status()
                            retried_429 = True
                            retry_after = self._retry_after_seconds(
                                response.headers.get("retry-after")
                            )
                            if retry_after is not None and retry_after < 20:
                                await asyncio.sleep(retry_after)
                            continue
                        if attempt + 1 < attempts:
                            await asyncio.sleep(0.25 * (2**attempt))
                            continue
                    response.raise_for_status()
                    yield response
                    return
            except httpx.TransportError as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                if self.provider == "gemini":
                    logger.error(
                        "Gemini stream failed: %s",
                        self._safe_error(exc),
                    )
                provider = "Gemini" if self.provider == "gemini" else "LLM"
                raise RuntimeError(
                    f"{provider} streaming request timed out after {attempts} attempts"
                ) from exc
        raise RuntimeError("LLM request retry loop exhausted")

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            return None

    async def _groq_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[ProviderDelta]:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool["inputSchema"],
                    },
                }
                for tool in tools
            ],
            "tool_choice": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with self._stream_request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        ) as response:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage") or {}
                if usage:
                    yield ProviderDelta(
                        input_tokens=usage.get("prompt_tokens"),
                        output_tokens=usage.get("completion_tokens"),
                        total_tokens=usage.get("total_tokens"),
                    )
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        yield ProviderDelta(text=delta["content"])
                    for call in delta.get("tool_calls") or []:
                        index = call["index"]
                        aggregate = self._tool_fragments.setdefault(index, {})
                        aggregate["id"] = call.get("id") or aggregate.get("id", "")
                        function = call.get("function") or {}
                        aggregate["name"] = function.get("name") or aggregate.get("name", "")
                        aggregate["arguments"] = (
                            aggregate.get("arguments", "") + function.get("arguments", "")
                        )
            for index in sorted(self._tool_fragments):
                fragment = self._tool_fragments[index]
                yield ProviderDelta(
                    tool_call=ToolCall(
                        id=fragment["id"],
                        name=fragment["name"],
                        arguments=json.loads(fragment.get("arguments") or "{}"),
                    )
                )

    async def _gemini_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[ProviderDelta]:
        for attempt in range(3):
            deltas = []
            try:
                async for delta in self._gemini_stream_once(messages, tools):
                    deltas.append(delta)
            except (httpx.TransportError, json.JSONDecodeError) as exc:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.25 * (2**attempt))
                continue
            if deltas or attempt == 2:
                for delta in deltas:
                    yield delta
                return
            await asyncio.sleep(0.25 * (2**attempt))

    async def _gemini_stream_once(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> AsyncIterator[ProviderDelta]:
        system = "\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        contents = []
        for message in messages:
            if message["role"] == "system":
                continue
            if message["role"] == "tool":
                parts = [
                    {
                        "functionResponse": {
                            "name": message["name"],
                            "response": json.loads(message["content"]),
                        }
                    }
                ]
                role = "user"
            elif message.get("tool_calls"):
                parts = [
                    {
                        "functionCall": {
                            "name": call["function"]["name"],
                            "args": json.loads(call["function"]["arguments"]),
                        },
                        **(
                            {"thoughtSignature": call["thought_signature"]}
                            if call.get("thought_signature")
                            else {}
                        ),
                    }
                    for call in message["tool_calls"]
                ]
                role = "model"
            else:
                parts = [{"text": message["content"]}]
                role = "user" if message["role"] == "user" else "model"
            contents.append({"role": role, "parts": parts})
        payload = {
            "contents": contents,
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["name"],
                            "description": tool.get("description", ""),
                            "parameters": gemini_schema(tool["inputSchema"]),
                        }
                        for tool in tools
                    ]
                }
            ],
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        async with self._stream_request(
            "POST",
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:streamGenerateContent",
            params={"alt": "sse"},
            headers={"x-goog-api-key": self.api_key},
            json=payload,
        ) as response:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = json.loads(line[5:].strip())
                candidate = (chunk.get("candidates") or [{}])[0]
                parts = candidate.get("content", {}).get("parts", [])
                for part in parts:
                    if part.get("text"):
                        yield ProviderDelta(text=part["text"])
                    if part.get("functionCall"):
                        call = part["functionCall"]
                        yield ProviderDelta(
                            tool_call=ToolCall(
                                id=f"gemini-{self._gemini_call_count}",
                                name=call["name"],
                                arguments=call.get("args") or {},
                                thought_signature=part.get("thoughtSignature"),
                            )
                        )
                        self._gemini_call_count += 1
                usage = chunk.get("usageMetadata") or {}
                if usage:
                    yield ProviderDelta(
                        input_tokens=usage.get("promptTokenCount"),
                        output_tokens=usage.get("candidatesTokenCount"),
                        total_tokens=usage.get("totalTokenCount"),
                    )

    async def _groq(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool["inputSchema"],
                    },
                }
                for tool in tools
            ],
            "tool_choice": "auto",
        }
        response = await self.client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        )
        response.raise_for_status()
        body = response.json()
        message = body["choices"][0]["message"]
        usage = body.get("usage") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            calls.append(
                ToolCall(
                    id=call["id"],
                    name=function["name"],
                    arguments=json.loads(function["arguments"]),
                )
            )
        return ProviderResponse(
            text=message.get("content") or "",
            tool_calls=calls,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        )

    async def _gemini(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        contents = [
            {
                "role": "user" if message["role"] == "user" else "model",
                "parts": [{"text": message["content"]}],
            }
            for message in messages
        ]
        payload = {
            "contents": contents,
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["name"],
                            "description": tool.get("description", ""),
                            "parameters": tool["inputSchema"],
                        }
                        for tool in tools
                    ]
                }
            ],
        }
        response = await self.client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            json=payload,
        )
        response.raise_for_status()
        body = response.json()
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts)
        calls = [
            ToolCall(
                id=f"gemini-{index}",
                name=part["functionCall"]["name"],
                arguments=part["functionCall"].get("args") or {},
            )
            for index, part in enumerate(parts)
            if "functionCall" in part
        ]
        usage = body.get("usageMetadata") or {}
        return ProviderResponse(
            text=text,
            tool_calls=calls,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
            total_tokens=usage.get("totalTokenCount"),
        )


def create_llm_adapter(
    client: httpx.AsyncClient,
    telemetry_path: str | None = None,
) -> LLMAdapter:
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()
    if provider not in {"groq", "gemini"}:
        raise ValueError("LLM_PROVIDER must be groq or gemini")
    if not model:
        raise ValueError("LLM_MODEL is required")
    key_name = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
    api_key = os.getenv(key_name, "").strip()
    if not api_key:
        raise ValueError(f"{key_name} is required")
    input_cost = _optional_float("LLM_INPUT_COST_PER_MILLION")
    output_cost = _optional_float("LLM_OUTPUT_COST_PER_MILLION")
    return LLMAdapter(
        provider=provider,
        model=model,
        api_key=api_key,
        client=client,
        telemetry_path=telemetry_path or os.getenv("LLM_TELEMETRY_PATH", "telemetry.jsonl"),
        input_cost_per_million=input_cost,
        output_cost_per_million=output_cost,
    )


def create_groq_fallback_adapter(
    client: httpx.AsyncClient,
    telemetry_path: str | None = None,
) -> LLMAdapter:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is required")
    input_cost = _optional_float("LLM_INPUT_COST_PER_MILLION")
    output_cost = _optional_float("LLM_OUTPUT_COST_PER_MILLION")
    return LLMAdapter(
        provider="groq",
        model="openai/gpt-oss-120b",
        api_key=api_key,
        client=client,
        telemetry_path=telemetry_path or os.getenv(
            "LLM_TELEMETRY_PATH",
            "telemetry.jsonl",
        ),
        input_cost_per_million=input_cost,
        output_cost_per_million=output_cost,
    )


def _optional_float(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return float(value)


def gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if "anyOf" in schema:
        alternatives = schema["anyOf"]
        non_null = [item for item in alternatives if item.get("type") != "null"]
        if len(non_null) == 1:
            converted = gemini_schema(non_null[0])
            converted["nullable"] = True
            return converted
    converted = {
        key: gemini_schema(value) if isinstance(value, dict) else value
        for key, value in schema.items()
        if key not in {"anyOf", "title", "default"} or key == "default" and value is not None
    }
    if converted.get("type") == "null":
        converted.pop("type")
        converted["nullable"] = True
    if isinstance(converted.get("properties"), dict):
        converted["properties"] = {
            key: gemini_schema(value)
            for key, value in converted["properties"].items()
        }
    if isinstance(converted.get("items"), dict):
        converted["items"] = gemini_schema(converted["items"])
    return converted
