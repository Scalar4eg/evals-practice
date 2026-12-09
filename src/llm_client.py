"""Model-agnostic OpenAI-compatible LLM client with retry, cost tracking, and replay cassettes."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from src.config import CASSETTES_PATH, Settings, estimate_cost_usd, get_settings
from src.models import UsageMetrics

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class FatalLLMError(RuntimeError):
    """Non-recoverable LLM error (missing API key, HTTP 402 quota exhausted, replay cassette miss)."""


def _strip_json_fences(raw_text: str) -> str:
    match = _JSON_FENCE_RE.match(raw_text)
    return match.group(1) if match else raw_text


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    usage: UsageMetrics = field(default_factory=UsageMetrics)
    from_replay: bool = False


class CassetteStore:
    """Thread-safe record/replay store for offline workshop resilience (--replay)."""

    def __init__(self, path: Path = CASSETTES_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        self._loaded = True

    @staticmethod
    def _normalize_messages_for_key(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace volatile provider tool_call IDs with stable positional IDs for reliable replay."""
        id_map: dict[str, str] = {}
        normalized: list[dict[str, Any]] = []
        for msg in messages:
            m = dict(msg)
            if m.get("tool_calls"):
                new_tcs = []
                for tc in m["tool_calls"]:
                    tc_copy = dict(tc)
                    raw_id = str(tc_copy.get("id", ""))
                    if raw_id not in id_map:
                        id_map[raw_id] = f"tc_{len(id_map)}"
                    tc_copy["id"] = id_map[raw_id]
                    new_tcs.append(tc_copy)
                m["tool_calls"] = new_tcs
            if "tool_call_id" in m:
                raw_id = str(m["tool_call_id"])
                m["tool_call_id"] = id_map.get(raw_id, raw_id)
            normalized.append(m)
        return normalized

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        clean = dict(payload)
        if "messages" in clean:
            clean["messages"] = CassetteStore._normalize_messages_for_key(clean["messages"])
        serialized = json.dumps(clean, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            self._ensure_loaded()
            return self._data.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._ensure_loaded()
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(self._data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self.path)


class LLMClient:
    """Unified OpenAI SDK wrapper with OpenRouter cost extraction, retries, and replay."""

    def __init__(
        self,
        settings: Settings | None = None,
        replay: bool = False,
        record_cassettes: bool = False,
        cassettes_path: Path = CASSETTES_PATH,
    ) -> None:
        self.settings = settings or get_settings()
        self.replay = replay
        self.record_cassettes = record_cassettes
        self.cassettes = CassetteStore(cassettes_path)
        self._client: OpenAI | None = None
        self._client_lock = threading.Lock()

    def _get_openai_client(self) -> OpenAI:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    if not self.settings.api_key:
                        raise FatalLLMError(
                            "API_KEY is not set. Create .env from .env.example or pass --replay."
                        )
                    self._client = OpenAI(
                        base_url=self.settings.api_base_url,
                        api_key=self.settings.api_key,
                        timeout=self.settings.request_timeout_s,
                        max_retries=0,
                    )
        return self._client

    def _extract_usage(self, raw_usage: Any, model: str, latency_ms: float) -> UsageMetrics:
        if raw_usage is None:
            return UsageMetrics(latency_ms=round(latency_ms, 1))
        usage_dict = raw_usage.model_dump() if hasattr(raw_usage, "model_dump") else dict(raw_usage)
        prompt_tokens = int(usage_dict.get("prompt_tokens") or 0)
        completion_tokens = int(usage_dict.get("completion_tokens") or 0)
        total_tokens = int(usage_dict.get("total_tokens") or (prompt_tokens + completion_tokens))
        # OpenRouter returns exact USD cost directly inside usage.cost
        raw_cost = usage_dict.get("cost")
        if raw_cost is not None:
            cost_usd = float(raw_cost)
        else:
            cost_usd = estimate_cost_usd(model, prompt_tokens, completion_tokens)
        return UsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 1),
            cost_usd=cost_usd,
        )

    @staticmethod
    def _retry_after_from_exc(exc: RateLimitError, attempt: int) -> float:
        """Honor Retry-After / X-RateLimit-Reset per OpenRouter docs; fallback to exp backoff + jitter."""
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None) or {}
        ra = headers.get("Retry-After") or headers.get("retry-after")
        if ra:
            try:
                return min(25.0, max(0.5, float(ra))) + random.uniform(0.1, 0.4)
            except ValueError:
                pass
        reset_ts = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
        if reset_ts:
            try:
                val = float(reset_ts)
                if val > 1e12:
                    val /= 1000.0
                delta = val - time.time()
                if 0 < delta <= 25.0:
                    return delta + random.uniform(0.1, 0.4)
            except ValueError:
                pass
        return min(20.0, 2.0 * (2**attempt)) + random.uniform(0.2, 1.0)

    def _call_with_retry(self, fn: Any) -> Any:
        last_exc: Exception | None = None
        max_attempts = max(self.settings.max_retries, 5)
        for attempt in range(max_attempts + 1):
            try:
                return fn()
            except RateLimitError as exc:
                last_exc = exc
                if attempt == max_attempts:
                    break
                time.sleep(self._retry_after_from_exc(exc, attempt))
            except (APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc
                if attempt == max_attempts:
                    break
                delay = (0.75 * (2**attempt)) + random.uniform(0.05, 0.35)
                time.sleep(delay)
            except APIStatusError as exc:
                if exc.status_code == 402:
                    raise FatalLLMError(
                        "HTTP 402 Payment Required: лимит кредитов вашего API-ключа исчерпан "
                        "(проверьте баланс через /v1/auth/key или переключитесь на --replay)."
                    ) from exc
                if exc.status_code in (500, 502, 503, 504) and attempt < max_attempts:
                    last_exc = exc
                    time.sleep((0.75 * (2**attempt)) + random.uniform(0.1, 0.4))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> LLMResponse:
        cache_key = CassetteStore.make_key(
            {
                "kind": "chat",
                "model": model,
                "messages": messages,
                "tools": tools or [],
                "temperature": temperature,
            }
        )
        if self.replay or self.record_cassettes:
            hit = self.cassettes.get(cache_key)
            if hit is not None:
                return LLMResponse(
                    content=hit["content"],
                    tool_calls=[LLMToolCall(**tc) for tc in hit["tool_calls"]],
                    usage=UsageMetrics(**hit["usage"]),
                    from_replay=True,
                )
            if self.replay:
                raise FatalLLMError(
                    f"Replay cassette miss (key={cache_key}, model={model}). "
                    "Re-run without --replay or re-record cassettes."
                )

        client = self._get_openai_client()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        t0 = time.perf_counter()
        raw = self._call_with_retry(lambda: client.chat.completions.create(**kwargs))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not raw.choices:
            raise RuntimeError(f"LLM provider returned empty choices for model={model}.")
        msg = raw.choices[0].message
        content = msg.content or ""
        parsed_calls: list[LLMToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    args = {"_raw_arguments": tc.function.arguments}
            except json.JSONDecodeError:
                args = {"_raw_arguments": tc.function.arguments}
            parsed_calls.append(LLMToolCall(id=tc.id, name=tc.function.name, arguments=args))

        usage = self._extract_usage(raw.usage, model=model, latency_ms=latency_ms)
        result = LLMResponse(content=content, tool_calls=parsed_calls, usage=usage)

        if self.record_cassettes:
            self.cassettes.put(
                cache_key,
                {
                    "content": result.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in result.tool_calls
                    ],
                    "usage": result.usage.model_dump(),
                },
            )
        return result

    def chat_completion_structured(
        self,
        model: str,
        messages: list[dict[str, Any]],
        response_model: type[T],
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> tuple[T, UsageMetrics]:
        cache_key = CassetteStore.make_key(
            {
                "kind": "structured",
                "model": model,
                "schema": response_model.__name__,
                "messages": messages,
                "temperature": temperature,
            }
        )
        if self.replay or self.record_cassettes:
            hit = self.cassettes.get(cache_key)
            if hit is not None:
                return (
                    response_model.model_validate(hit["parsed"]),
                    UsageMetrics(**hit["usage"]),
                )
            if self.replay:
                raise FatalLLMError(
                    f"Replay cassette miss for structured call (key={cache_key}, schema={response_model.__name__})."
                )

        client = self._get_openai_client()
        t0 = time.perf_counter()

        def _invoke() -> Any:
            return client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=response_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        def _should_fallback(exc: Exception) -> bool:
            if isinstance(exc, (ValueError, ValidationError, BadRequestError)):
                return True
            if isinstance(exc, APIStatusError) and exc.status_code in (400, 422):
                return True
            return False

        try:
            raw = self._call_with_retry(_invoke)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if not raw.choices:
                raise RuntimeError(f"LLM provider returned empty choices for model={model}.")
            parsed_obj = raw.choices[0].message.parsed
            if parsed_obj is None:
                raw_text = _strip_json_fences(raw.choices[0].message.content or "{}")
                parsed_obj = response_model.model_validate_json(raw_text)
            usage = self._extract_usage(raw.usage, model=model, latency_ms=latency_ms)
        except Exception as exc:
            if not _should_fallback(exc):
                raise
            # Graceful fallback for models/endpoints that prefer json_object mode over json_schema
            schema_hint = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
            schema_instruction = (
                f"Respond ONLY with valid JSON matching this JSON Schema:\n{schema_hint}"
            )
            fallback_messages = list(messages)
            if fallback_messages and fallback_messages[0].get("role") == "system":
                fallback_messages[0] = {
                    "role": "system",
                    "content": f"{fallback_messages[0]['content']}\n\n{schema_instruction}",
                }
            else:
                fallback_messages.insert(0, {"role": "system", "content": schema_instruction})
            t0 = time.perf_counter()
            raw = self._call_with_retry(
                lambda: client.chat.completions.create(
                    model=model,
                    messages=fallback_messages,
                    response_format={"type": "json_object"},
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if not raw.choices:
                raise RuntimeError(f"LLM provider returned empty choices for model={model}.")
            raw_text = _strip_json_fences(raw.choices[0].message.content or "{}")
            parsed_obj = response_model.model_validate_json(raw_text)
            usage = self._extract_usage(raw.usage, model=model, latency_ms=latency_ms)

        if self.record_cassettes:
            self.cassettes.put(
                cache_key,
                {
                    "parsed": parsed_obj.model_dump(),
                    "usage": usage.model_dump(),
                },
            )
        return parsed_obj, usage
