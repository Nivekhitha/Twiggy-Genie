import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ProviderResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None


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
        started = time.perf_counter()
        error = None
        response = None
        try:
            if self.provider == "groq":
                response = await self._groq(messages, tools)
            elif self.provider == "gemini":
                response = await self._gemini(messages, tools)
            else:
                raise ValueError(f"unsupported LLM provider: {self.provider}")
            return response
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            cost = self._cost(response)
            record = {
                "provider": self.provider,
                "model": self.model,
                "latency_ms": round(latency_ms, 3),
                "input_tokens": response.input_tokens if response else None,
                "output_tokens": response.output_tokens if response else None,
                "total_tokens": response.total_tokens if response else None,
                "cost": cost,
                "tool_count": len(response.tool_calls) if response else 0,
                "error": error,
            }
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with self.telemetry_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, sort_keys=True) + "\n")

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
            params={"key": self.api_key},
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


def _optional_float(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return float(value)
