"""adapter.openai_compatible · OpenAI /chat/completions 兼容协议客户端。

行为契约（与 task.json 第 5 步严格对齐）：
- 异步 HTTP 客户端（httpx.AsyncClient）；单次超时 30 秒；
- 指数退避重试：2s / 4s / 8s（最多 3 次额外尝试，即总尝试 ≤ 4）；
- 错误归一化：所有底层异常被映射为 :class:`AdapterError` 枚举；
- 响应 schema 校验（pydantic），校验失败映射 ``PARSE_ERROR``；
- 返回 :class:`AdapterResult`（含 latency / attempts），调用方 ``match .ok`` 即可。
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any, Optional

import httpx
from pydantic import ValidationError

from .schemas import (
    AdapterError,
    AdapterResult,
    ChatRequest,
    ChatResponse,
    map_http_status_to_error,
    parse_error_payload,
)

logger = logging.getLogger(__name__)

# 默认单次超时（秒）
DEFAULT_TIMEOUT_SECONDS: float = 30.0

# 退避序列（秒）：第 1 / 2 / 3 次重试前的等待时长
RETRY_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 4.0, 8.0)

# 默认总尝试次数 = 1（首试）+ len(RETRY_BACKOFF_SECONDS)（最多 3 次重试）= 4
DEFAULT_MAX_ATTEMPTS: int = len(RETRY_BACKOFF_SECONDS) + 1


class OpenAIClient:
    """OpenAI 兼容协议的异步客户端。

    Example:
        >>> import asyncio
        >>> from .schemas import ChatRequest, ChatMessage
        >>> async def main():
        ...     async with OpenAIClient(
        ...         endpoint="http://localhost:9000/v1/chat/completions",
        ...         api_key="sk-mock",
        ...     ) as cli:
        ...         req = ChatRequest(model="mock-gpt", messages=[ChatMessage(role="user", content="hi")])
        ...         res = await cli.chat(req)
        ...         return res.ok
        >>> asyncio.run(main())
        True

    Notes:
        - 构造时可显式指定 timeout / max_attempts，便于测试缩短时长；
        - 关闭上下文（``await client.close()`` 或 ``async with``）可释放连接池。
    """

    def __init__(
        self,
        endpoint: str,
        api_key: Optional[str] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_seconds: tuple[float, ...] = RETRY_BACKOFF_SECONDS,
        jitter: bool = True,
        extra_headers: Optional[dict[str, str]] = None,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        if not endpoint:
            raise ValueError("endpoint must be a non-empty URL")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if len(backoff_seconds) < max_attempts - 1:
            raise ValueError(
                "backoff_seconds must provide at least max_attempts - 1 entries"
            )

        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.jitter = jitter
        self.extra_headers = extra_headers or {}

        # 若调用方已注入 client（用于测试），直接复用
        self._client: httpx.AsyncClient = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client: bool = client is None

    # ------------------------------------------------------------------ #
    # context manager
    # ------------------------------------------------------------------ #

    async def __aenter__(self) -> "OpenAIClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #

    async def chat(self, request: ChatRequest) -> AdapterResult:
        """发送一次 chat/completions 请求（带重试 + 错误归一化）。

        始终返回 :class:`AdapterResult`，**不会** 抛出网络/HTTP 异常。
        业务判别一律读 ``result.ok`` 与 ``result.error``。
        """
        start = time.perf_counter()
        attempts_total = 0
        last_error: AdapterError = AdapterError.UNKNOWN
        last_raw_error: str = ""

        headers = self._build_headers()
        payload = request.model_dump(exclude_none=True)

        for attempt in range(1, self.max_attempts + 1):
            attempts_total = attempt
            try:
                response = await self._client.post(
                    self.endpoint,
                    json=payload,
                    headers=headers,
                )
            except httpx.TimeoutException as exc:
                last_error = AdapterError.TIMEOUT
                last_raw_error = f"timeout: {exc!r}"
                logger.warning(
                    "openai_compatible attempt=%d timeout: %s", attempt, exc
                )
            except httpx.HTTPError as exc:
                last_error = AdapterError.NETWORK
                last_raw_error = f"http_error: {exc!r}"
                logger.warning(
                    "openai_compatible attempt=%d network: %s", attempt, exc
                )
            else:
                if response.status_code < 400:
                    return self._build_success_result(
                        response=response,
                        attempts=attempt,
                        start=start,
                    )
                last_error = map_http_status_to_error(response.status_code)
                body_text = response.text
                try:
                    body_json: Any = response.json()
                except Exception:  # noqa: BLE001 - 非 JSON 错误体照旧
                    body_json = None
                last_raw_error = (
                    parse_error_payload(body_json) or body_text or f"HTTP {response.status_code}"
                )
                logger.warning(
                    "openai_compatible attempt=%d status=%d mapped=%s raw=%r",
                    attempt,
                    response.status_code,
                    last_error,
                    last_raw_error[:200],
                )

            if attempt < self.max_attempts:
                await self._sleep_before_retry(attempt)

        latency_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            ok=False,
            error=last_error,
            response=None,
            latency_ms=latency_ms,
            attempts=attempts_total,
            raw_error=last_raw_error,
        )

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #

    def _build_headers(self) -> dict[str, str]:
        """构造请求头：Authorization Bearer + JSON + 自定义扩展。"""
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for key, value in self.extra_headers.items():
            headers[key] = value
        return headers

    async def _sleep_before_retry(self, attempt: int) -> None:
        """按 backoff_seconds[attempt-1] 等待；可选抖动。"""
        idx = min(attempt - 1, len(self.backoff_seconds) - 1)
        base = self.backoff_seconds[idx]
        wait = base
        if self.jitter:
            # ±20% 抖动，避免雪崩；random 在事件循环外层使用是 OK 的（非阻塞调用）
            wait = base * (0.8 + 0.4 * random.random())
        await asyncio.sleep(wait)

    def _build_success_result(
        self,
        *,
        response: httpx.Response,
        attempts: int,
        start: float,
    ) -> AdapterResult:
        """解析成功响应；schema 校验失败映射 PARSE_ERROR。"""
        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            return AdapterResult(
                ok=False,
                error=AdapterError.PARSE_ERROR,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                attempts=attempts,
                raw_error=f"json decode failed: {exc!r}",
            )

        try:
            chat_response = ChatResponse.model_validate(data)
        except ValidationError as exc:
            return AdapterResult(
                ok=False,
                error=AdapterError.PARSE_ERROR,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                attempts=attempts,
                raw_error=f"schema validation failed: {exc!s}",
            )

        return AdapterResult(
            ok=True,
            error=None,
            response=chat_response,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            attempts=attempts,
            raw_error=None,
        )


__all__ = [
    "OpenAIClient",
    "AdapterError",
    "AdapterResult",
    "ChatRequest",
    "ChatResponse",
    "ChatMessage",
    "ChatChoice",
    "Usage",
    "DEFAULT_TIMEOUT_SECONDS",
    "RETRY_BACKOFF_SECONDS",
    "DEFAULT_MAX_ATTEMPTS",
]
