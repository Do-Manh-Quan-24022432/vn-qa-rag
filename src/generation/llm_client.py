"""Async OpenAI-compatible LLM client hỗ trợ Groq/Gemini/OpenAI/Ollama với retry & pooling."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import AppConfig, GeneratorConfig, LLMProvider, load_config
from src.ingestion.text_norm import normalize_nfc

ChatRole = Literal["system", "user", "assistant"]
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ChatMessage(BaseModel):
    """Một tin nhắn chat chuẩn OpenAI đã chuẩn hóa Unicode NFC."""

    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    content: str = Field(min_length=1)

    @field_validator("content", mode="before")
    @classmethod
    def ensure_nfc(cls, value: str) -> str:
        return normalize_nfc(value) if isinstance(value, str) else value


@runtime_checkable
class AsyncLLMClientProtocol(Protocol):
    """Giao diện chuẩn cho Async LLM client hỗ trợ cả completion và SSE token streaming."""

    async def acomplete(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> str: ...

    def astream(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]: ...


def resolve_provider_base_url(
    provider: LLMProvider,
    env_base_url: str | None = None,
    provider_base_urls: Mapping[str, str] | None = None,
) -> str:
    """Ưu tiên `LLM_BASE_URL` trong `.env`, fallback sang `provider_base_urls` từ YAML."""
    if env_base_url and env_base_url.strip():
        return env_base_url.strip().rstrip("/")
    mapping = (
        provider_base_urls
        if provider_base_urls is not None
        else load_config(use_env_overrides=False).generation.generator.provider_base_urls
    )
    if provider in mapping and mapping[provider].strip():
        return mapping[provider].strip().rstrip("/")
    raise ValueError(
        f"Provider '{provider}' chưa có endpoint trong configs/generation.yaml hoặc `LLM_BASE_URL`."
    )


class OpenAICompatibleAsyncLLMClient:
    """Client bất đồng bộ gọi `/chat/completions` kèm connection pooling & exponential retry."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        provider: LLMProvider = "openai_compatible",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> OpenAICompatibleAsyncLLMClient:
        """Khởi tạo client trực tiếp từ `configs/generation.yaml` và `.env`."""
        provider = cfg.env.llm_provider or cfg.generation.generator.provider
        base_url = resolve_provider_base_url(
            provider,
            cfg.env.llm_base_url,
            provider_base_urls=cfg.generation.generator.provider_base_urls,
        )
        api_key = cfg.env.llm_api_key.get_secret_value() if cfg.env.llm_api_key else None
        return cls(
            base_url=base_url,
            api_key=api_key,
            provider=provider,
            http_client=http_client,
        )

    def _get_client(self, timeout_seconds: float) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=min(10.0, float(timeout_seconds)),
                    read=float(timeout_seconds),
                    write=float(timeout_seconds),
                    pool=10.0,
                )
            )
        return self._owned_client

    async def aclose(self) -> None:
        """Đóng connection pool nội bộ khi shutdown máy chủ."""
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _build_payload(
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": generator_cfg.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": generator_cfg.temperature,
            "top_p": generator_cfg.top_p,
            "max_tokens": generator_cfg.max_new_tokens,
            "stream": stream,
        }

    @staticmethod
    def _is_retryable_exc(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in _RETRYABLE_STATUS_CODES
        return isinstance(exc, httpx.TransportError)

    async def acomplete(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> str:
        """Gọi bất đồng bộ `/chat/completions` có retry/backoff cho `429`/`5xx`/lỗi mạng."""
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, generator_cfg, stream=False)
        client = self._get_client(generator_cfg.timeout_seconds)
        attempts = generator_cfg.max_retries + 1

        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = await client.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=generator_cfg.timeout_seconds,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 >= attempts or not self._is_retryable_exc(exc):
                    raise
                await asyncio.sleep(generator_cfg.retry_backoff_seconds * (2**attempt))
        else:
            assert last_exc is not None
            raise last_exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Phản hồi OpenAI-compatible LLM không chứa trường 'choices'.")
        first_choice = choices[0] if isinstance(choices[0], Mapping) else {}
        msg = first_choice.get("message")
        content = msg.get("content") if isinstance(msg, Mapping) else ""
        return normalize_nfc(str(content or "").strip())

    async def astream(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]:
        """Stream bất đồng bộ từng token SSE có retry trước token đầu & bỏ qua khung JSON hỏng."""
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, generator_cfg, stream=True)
        client = self._get_client(generator_cfg.timeout_seconds)
        attempts = generator_cfg.max_retries + 1

        for attempt in range(attempts):
            yielded_any = False
            try:
                async with client.stream(
                    "POST",
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=generator_cfg.timeout_seconds,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        stripped = line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        raw_data = stripped[5:].strip()
                        if not raw_data or raw_data == "[DONE]":
                            if raw_data == "[DONE]":
                                break
                            continue
                        try:
                            chunk = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, Mapping):
                            continue
                        choices = chunk.get("choices") or []
                        if not choices or not isinstance(choices[0], Mapping):
                            continue
                        delta = choices[0].get("delta")
                        piece = delta.get("content") if isinstance(delta, Mapping) else None
                        if piece:
                            yielded_any = True
                            yield normalize_nfc(str(piece))
                return
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if yielded_any or attempt + 1 >= attempts or not self._is_retryable_exc(exc):
                    raise
                await asyncio.sleep(generator_cfg.retry_backoff_seconds * (2**attempt))


class MockAsyncLLMClient:
    """Mock Async LLM client xác định cho Unit Test và Smoke Test offline không gọi mạng."""

    def __init__(
        self,
        responder: str | Callable[[Sequence[ChatMessage]], str],
        *,
        chunk_words: int = 2,
    ) -> None:
        self._responder = responder
        self._chunk_words = max(1, chunk_words)
        self.call_count = 0
        self.last_messages: list[ChatMessage] = []

    def _resolve(self, messages: Sequence[ChatMessage]) -> str:
        self.call_count += 1
        self.last_messages = list(messages)
        if callable(self._responder):
            return normalize_nfc(self._responder(messages))
        return normalize_nfc(self._responder)

    async def acomplete(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> str:
        return self._resolve(messages)

    async def astream(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]:
        full = self._resolve(messages)
        words = full.split(" ")
        for idx in range(0, len(words), self._chunk_words):
            piece = " ".join(words[idx : idx + self._chunk_words])
            if idx + self._chunk_words < len(words):
                piece += " "
            yield piece
