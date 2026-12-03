"""OpenAI-compatible HTTP client for llama-server with sync and streaming chat."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator

import httpx

from onpz_rag.config import LLMConfig
from onpz_rag.domain.models import LLMStatus

logger = logging.getLogger(__name__)


def _prepend_no_think(messages: list[dict]) -> list[dict]:
    prepared = [dict(message) for message in messages]
    for message in prepared:
        if message.get("role") == "system":
            message["content"] = f"/no_think\n{message.get('content', '')}"
            return prepared
    return [{"role": "system", "content": "/no_think"}, *prepared]


class LLMClient:
    """Stateless client configured via LLMConfig rather than module globals."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()

    @property
    def _base(self) -> str:
        return self.config.base_url.rstrip("/")

    @property
    def chat_url(self) -> str:
        return f"{self._base}/chat/completions"

    @property
    def models_url(self) -> str:
        return f"{self._base}/models"

    def _probe_error(self, exc: Exception) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            return f"HTTP {exc.response.status_code}"
        if isinstance(exc, httpx.TimeoutException):
            return "таймаут соединения"
        if isinstance(exc, httpx.ConnectError):
            return f"нет соединения с {self.config.base_url}"
        return str(exc)[:200]

    def probe(self, timeout_s: float = 2.0) -> LLMStatus:
        """Non-throwing health probe returning an LLMStatus."""
        try:
            with httpx.Client(timeout=timeout_s) as client:
                response = client.get(self.models_url)
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            return LLMStatus(ok=False, model=None, error=self._probe_error(exc))

        if not isinstance(data, dict):
            return LLMStatus(ok=False, model=None, error="неожиданный формат ответа")
        models = data.get("data") or []
        model = models[0].get("id", self.config.model) if models else self.config.model
        return LLMStatus(ok=True, model=model, error=None)

    def healthcheck(self) -> str:
        """Verify server availability or raise RuntimeError."""
        status = self.probe(timeout_s=min(self.config.timeout_s, 10.0))
        if not status.ok or not status.model:
            raise RuntimeError(
                f"LLM недоступна ({status.error}). Проверьте сервер по адресу {self.config.base_url}."
            )
        return status.model

    def _build_payload(
        self,
        messages: list[dict],
        *,
        temperature: float | None,
        max_tokens: int | None,
        think: bool,
        stream: bool,
    ) -> dict:
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "repeat_penalty": self.config.repeat_penalty,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
            "seed": self.config.seed,
            "stream": stream,
        }
        if not think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def _post_with_retries(self, payload: dict) -> httpx.Response:
        last_error: Exception | None = None
        attempts = self.config.retry_count + 1
        with httpx.Client(timeout=self.config.timeout_s) as client:
            for attempt in range(attempts):
                try:
                    response = client.post(self.chat_url, json=payload)
                except httpx.ConnectError as exc:
                    last_error = exc
                    if attempt < self.config.retry_count:
                        time.sleep(self.config.retry_delay_s)
                        continue
                    raise RuntimeError(f"Не удалось подключиться к LLM: {exc}") from exc
                except httpx.TimeoutException as exc:
                    raise RuntimeError(
                        f"LLM не ответила за {self.config.timeout_s:.0f} с"
                    ) from exc

                if response.status_code >= 500:
                    last_error = RuntimeError(
                        f"LLM вернула HTTP {response.status_code}: {response.text[:300]}"
                    )
                    if attempt < self.config.retry_count:
                        time.sleep(self.config.retry_delay_s)
                        continue
                    raise last_error
                return response

        raise RuntimeError(f"LLM недоступна: {last_error}")

    def _send_chat_request(self, payload: dict) -> httpx.Response:
        response = self._post_with_retries(payload)
        if response.status_code == 400 and "chat_template_kwargs" in payload:
            logger.warning(
                "Server rejected chat_template_kwargs; retrying without it and with /no_think"
            )
            fallback = {k: v for k, v in payload.items() if k != "chat_template_kwargs"}
            fallback["messages"] = _prepend_no_think(payload["messages"])
            response = self._post_with_retries(fallback)
        return response

    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        think: bool = False,
    ) -> dict:
        """Execute a synchronous chat completion call."""
        payload = self._build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            stream=False,
        )
        started_at = time.perf_counter()
        response = self._send_chat_request(payload)
        latency_s = time.perf_counter() - started_at

        if response.is_error:
            raise RuntimeError(
                f"LLM вернула HTTP {response.status_code}: {response.text[:500]}"
            )

        try:
            data = response.json()
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError) as exc:
            raise RuntimeError("LLM вернула ответ в неожиданном формате") from exc

        return {
            "text": message.get("content") or "",
            "usage": data.get("usage") or {},
            "latency_s": latency_s,
        }

    def stream_chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        think: bool = False,
    ) -> Iterator[str]:
        """Stream assistant text deltas over OpenAI-compatible SSE."""
        payload = self._build_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            stream=True,
        )

        with (
            httpx.Client(timeout=self.config.timeout_s) as client,
            client.stream("POST", self.chat_url, json=payload) as response,
        ):
            if response.status_code == 400 and "chat_template_kwargs" in payload:
                fallback = {k: v for k, v in payload.items() if k != "chat_template_kwargs"}
                fallback["messages"] = _prepend_no_think(payload["messages"])
                with client.stream("POST", self.chat_url, json=fallback) as retry_resp:
                    yield from _iter_sse_deltas(retry_resp)
                return
            yield from _iter_sse_deltas(response)


def _iter_sse_deltas(response: httpx.Response) -> Iterator[str]:
    if response.is_error:
        body = response.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"LLM вернула HTTP {response.status_code}: {body}")

    for raw_line in response.iter_lines():
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
            delta = chunk["choices"][0].get("delta") or {}
            content = delta.get("content")
        except (ValueError, KeyError, IndexError):
            continue
        if content:
            yield content
