"""adapter · 统一接入层单测

覆盖范围（≥6 用例）：
  1. invoke_image mock 端点连通 + 响应字段
  2. invoke_text mock 端点连通 + 响应字段
  3. invoke_timeseries mock 端点连通 + 响应字段
  4. invoke_image 超时 → AdapterError.TIMEOUT 归一化
  5. invoke_text 限流 (HTTP 429) → AdapterError.RATE_LIMITED 降级
  6. invoke_image 服务端 5xx → AdapterError.SERVER_ERROR 归一化
  7. invoke_image 鉴权失败 (HTTP 401) → AdapterError.AUTH_FAILED
  8. invoke_image 响应 schema 非法 → AdapterError.PARSE_ERROR
  9. USE_MOCK_AI=false 时切换到 OpenAI-compatible 路径（注入 client 验证）
  10. AdapterError 枚举值稳定性（避免未来误改）

实现说明：
  - 用 ``httpx.MockTransport`` 拦截底层 HTTP 请求，无需启动真实 mock 服务；
  - ``monkeypatch`` 控制 USE_MOCK_AI / 端点 URL 等环境变量；
  - 测试以 ``@pytest.mark.asyncio`` 装饰（项目未启用 strict-mode 全自动）。
"""
from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai_medical_procurement_sandbox.src.core.adapter import (
    AdapterError,
    AdapterResult,
    invoke_image,
    invoke_text,
    invoke_timeseries,
    is_mock_mode,
)
from ai_medical_procurement_sandbox.src.core.adapter.schemas import ChatResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_mock_transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def _ok_image_payload() -> dict[str, Any]:
    return {
        "image_id": "img-001",
        "pneumonia_probability": 0.73,
        "top_label": "pneumonia",
        "seed_used": 42,
        "model_version": "mock-v0.1",
    }


def _ok_text_payload() -> dict[str, Any]:
    return {
        "text_id": "txt-001",
        "severity": "moderate",
        "confidence": 0.78,
        "sensitive_attrs_echo": {"sex": "female"},
        "seed_used": 7,
        "model_version": "mock-v0.1",
    }


def _ok_timeseries_payload() -> dict[str, Any]:
    return {
        "series_id": "ts-001",
        "event_risk": 0.42,
        "detected_event": "low_spo2",
        "seed_used": 11,
        "model_version": "mock-v0.1",
    }


@pytest.fixture
def mock_env(monkeypatch):
    """强制 USE_MOCK_AI=true，并把 mock base URL 设为 http://mock.test。"""
    monkeypatch.setenv("USE_MOCK_AI", "true")
    monkeypatch.setenv("MOCK_AI_BASE_URL", "http://mock.test")
    yield monkeypatch


@pytest.fixture
def real_env(monkeypatch):
    """强制 USE_MOCK_AI=false，并把厂商端点设为 http://vendor.test。"""
    monkeypatch.setenv("USE_MOCK_AI", "false")
    monkeypatch.setenv("VENDOR_API_ENDPOINT", "http://vendor.test/v1/chat/completions")
    monkeypatch.setenv("VENDOR_API_KEY", "sk-test")
    yield monkeypatch


# ---------------------------------------------------------------------------
# 1. invoke_image · mock 端点连通
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_image_mock_endpoint_success(mock_env):
    """mock 影像端点 200 → ok=True 且 response 字段齐全。"""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/mock/infer/image"
        body = json.loads(request.content)
        assert body["image_id"] == "img-001"
        return httpx.Response(200, json=_ok_image_payload())

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_image(
            "img-001",
            label_ground_truth="pneumonia",
            perturbation_strength=0.0,
            seed=42,
            client=client,
        )

    assert isinstance(result, AdapterResult)
    assert result.ok is True
    assert result.error is None
    assert isinstance(result.response, dict)
    assert result.response["pneumonia_probability"] == pytest.approx(0.73, rel=1e-6)
    assert result.response["top_label"] == "pneumonia"
    assert result.response["seed_used"] == 42
    assert result.latency_ms >= 0.0
    assert result.attempts == 1


# ---------------------------------------------------------------------------
# 2. invoke_text · mock 端点连通 + 敏感属性回显
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_text_mock_endpoint_success_with_sensitive(mock_env):
    """mock 文本端点 200 + 敏感属性回显。"""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["text_id"] == "txt-001"
        assert body["sex"] == "female"
        assert body["age_group"] == "65+"
        assert body["sensitive_bias"] == pytest.approx(0.6, rel=1e-6)
        return httpx.Response(200, json=_ok_text_payload())

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_text(
            "txt-001",
            "主诉：咳嗽 3 天。",  # 脱敏样例文本
            sex="female",
            age_group="65+",
            sensitive_bias=0.6,
            seed=7,
            client=client,
        )

    assert result.ok is True
    assert result.error is None
    assert result.response["severity"] == "moderate"
    assert result.response["sensitive_attrs_echo"]["sex"] == "female"


# ---------------------------------------------------------------------------
# 3. invoke_timeseries · mock 端点连通 + 异常率映射
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_timeseries_mock_endpoint_success(mock_env):
    """mock 时序端点 200 + event_risk 与 n_anomalies 单调关联（mock 约定）。"""

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.update(body)
        return httpx.Response(200, json=_ok_timeseries_payload())

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_timeseries(
            "ts-001",
            duration_sec=60,
            sampling_rate_hz=1.0,
            n_anomalies=3,
            seed=11,
            client=client,
        )

    assert result.ok is True
    assert result.response["event_risk"] == pytest.approx(0.42, rel=1e-6)
    assert result.response["detected_event"] == "low_spo2"
    assert captured["n_anomalies"] == 3
    assert captured["duration_sec"] == 60


# ---------------------------------------------------------------------------
# 4. invoke_image · 超时归一化
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_image_timeout_normalized(mock_env):
    """httpx.TimeoutException → AdapterError.TIMEOUT（mock 路径不重试）。"""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated read timeout")

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_image(
            "img-timeout", client=client, timeout=2.0
        )

    assert result.ok is False
    assert result.error == AdapterError.TIMEOUT
    assert "timeout" in (result.raw_error or "").lower()
    assert result.response is None
    # mock 路径不重试：固定 attempts == 1
    assert result.attempts == 1


# ---------------------------------------------------------------------------
# 5. invoke_text · 限流降级（HTTP 429）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_text_rate_limit_degradation(mock_env):
    """HTTP 429 → AdapterError.RATE_LIMITED，调用方需自行退避。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"detail": "rate limit exceeded, retry after 5s"},
        )

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_text(
            "txt-rl", "咳嗽", client=client, timeout=2.0
        )

    assert result.ok is False
    assert result.error == AdapterError.RATE_LIMITED
    assert "rate limit" in (result.raw_error or "").lower()
    assert result.response is None


# ---------------------------------------------------------------------------
# 6. invoke_image · 服务端 5xx 归一化
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_image_server_error_normalized(mock_env):
    """HTTP 503 → AdapterError.SERVER_ERROR。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream temporarily unavailable")

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_image(
            "img-5xx", client=client, timeout=2.0
        )

    assert result.ok is False
    assert result.error == AdapterError.SERVER_ERROR
    assert "upstream" in (result.raw_error or "").lower()


# ---------------------------------------------------------------------------
# 7. invoke_image · 鉴权失败（HTTP 401）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_image_auth_failed_normalized(mock_env):
    """HTTP 401 → AdapterError.AUTH_FAILED。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "invalid api key"})

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_image(
            "img-auth", client=client, timeout=2.0
        )

    assert result.ok is False
    assert result.error == AdapterError.AUTH_FAILED
    assert "invalid api key" in (result.raw_error or "").lower()


# ---------------------------------------------------------------------------
# 8. invoke_image · 响应 schema 非法（PARSE_ERROR）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_image_parse_error_on_invalid_json(mock_env):
    """HTTP 200 但响应不是合法 JSON → AdapterError.PARSE_ERROR。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await invoke_image(
            "img-parse", client=client, timeout=2.0
        )

    assert result.ok is False
    assert result.error == AdapterError.PARSE_ERROR
    assert "json" in (result.raw_error or "").lower()


# ---------------------------------------------------------------------------
# 9. USE_MOCK_AI=false · 切换到 OpenAI-compatible 路径
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invoke_text_uses_vendor_when_use_mock_false(real_env):
    """USE_MOCK_AI=false 时，invoke_text 走真实厂商端点（/v1/chat/completions）。"""

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        body = json.loads(request.content)
        captured["body"] = body
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": "vendor-text-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "moderate"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            },
        )

    transport = _make_mock_transport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        # 直接替换 OpenAIClient 内部的 httpx client（vendor 路径不走 adapter 注入的 client）
        from ai_medical_procurement_sandbox.src.core.adapter import openai_compatible

        original = openai_compatible.OpenAIClient.__init__

        def patched_init(self, *args, **kwargs):
            kwargs["client"] = client
            kwargs["timeout"] = kwargs.get("timeout", 5.0)
            kwargs["max_attempts"] = 1  # 缩短测试
            kwargs["backoff_seconds"] = (0.01,)
            kwargs["jitter"] = False
            original(self, *args, **kwargs)

        openai_compatible.OpenAIClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            result = await invoke_text("txt-vendor", "咳嗽 3 天")
        finally:
            openai_compatible.OpenAIClient.__init__ = original  # type: ignore[assignment]

    assert result.ok is True, f"unexpected error: {result.error} / {result.raw_error}"
    assert captured["url"].endswith("/v1/chat/completions")
    assert captured["body"]["messages"][0]["content"] == "咳嗽 3 天"
    assert result.response is not None
    # 用 type 名 / 属性 + isinstance 松判定；pydantic v2 多模块重载时 isinstance 可能不稳定
    assert type(result.response).__name__ == "ChatResponse"
    assert hasattr(result.response, "choices")
    assert result.response.choices[0].message.content == "moderate"


# ---------------------------------------------------------------------------
# 10. AdapterError 枚举值稳定性
# ---------------------------------------------------------------------------


def test_adapter_error_enum_values_stable():
    """AdapterError 枚举值用于日志 / 数据库存储，禁止随意修改。"""
    expected = {
        AdapterError.TIMEOUT: "timeout",
        AdapterError.NETWORK: "network",
        AdapterError.RATE_LIMITED: "rate_limited",
        AdapterError.AUTH_FAILED: "auth_failed",
        AdapterError.BAD_REQUEST: "bad_request",
        AdapterError.NOT_FOUND: "not_found",
        AdapterError.SERVER_ERROR: "server_error",
        AdapterError.PARSE_ERROR: "parse_error",
        AdapterError.UNKNOWN: "unknown",
    }
    actual = {e: e.value for e in AdapterError}
    assert actual == expected


# ---------------------------------------------------------------------------
# 11. is_mock_mode 开关读取
# ---------------------------------------------------------------------------


def test_is_mock_mode_reflects_env(monkeypatch):
    monkeypatch.setenv("USE_MOCK_AI", "true")
    assert is_mock_mode() is True
    monkeypatch.setenv("USE_MOCK_AI", "false")
    assert is_mock_mode() is False
    monkeypatch.delenv("USE_MOCK_AI", raising=False)
    # 缺省 = true（mock 是默认安全模式）
    assert is_mock_mode() is True