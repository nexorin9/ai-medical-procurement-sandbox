"""adapter · 与候选 AI 模型 API 通信的统一接入层

本子包对外暴露三个 async 入口函数：

- :func:`invoke_image`     · 影像推理（默认走 ``/mock/infer/image``，或 OpenAI 兼容协议）
- :func:`invoke_text`      · 文本推理（默认走 ``/mock/infer/text``，或 OpenAI 兼容协议）
- :func:`invoke_timeseries`· 时序推理（默认走 ``/mock/infer/timeseries``，或 OpenAI 兼容协议）

**开关**：由环境变量 ``USE_MOCK_AI`` 控制：

- ``true``（默认）→ 调本地 mock_ai_server（FastAPI，端口 9000）
- ``false``        → 调真实厂商 OpenAI 兼容端点（``VENDOR_API_ENDPOINT`` / ``VENDOR_API_KEY``）

**错误归一化**：所有底层异常（HTTP 4xx/5xx / 网络中断 / 超时 / 限流 / 解析失败）都会被
规约到 :class:`schemas.AdapterError` 枚举之一；调用方一律通过 ``result.ok`` 与
``result.error`` 判定，不应再 try/except 底层 httpx 异常。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import httpx

from .openai_compatible import (
    OpenAIClient,
    DEFAULT_TIMEOUT_SECONDS,
)
from .schemas import (
    AdapterError,
    AdapterResult,
    ChatMessage,
    ChatRequest,
    map_http_status_to_error,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认端点 / 解析
# ---------------------------------------------------------------------------

# 默认 mock AI base URL（mock_ai_server 默认端口 9000）
DEFAULT_MOCK_BASE_URL = "http://localhost:9000"

# 默认真实厂商端点（占位；以 .env / Settings 覆盖）
DEFAULT_VENDOR_ENDPOINT = "https://api.example-vendor.com/v1/chat/completions"

# USE_MOCK_AI 接受的真值集合（兼容大小写、``1`` / ``true`` / ``yes`` / ``on``）
_TRUTHY = {"1", "true", "yes", "y", "on", "enabled"}


def _resolve_use_mock() -> bool:
    """读取 USE_MOCK_AI；缺省为 True（默认走 mock）。"""
    raw = os.getenv("USE_MOCK_AI", "true").strip().lower()
    return raw in _TRUTHY


def _resolve_mock_base_url() -> str:
    return os.getenv("MOCK_AI_BASE_URL", DEFAULT_MOCK_BASE_URL).rstrip("/")


def _resolve_vendor_endpoint() -> str:
    return os.getenv("VENDOR_API_ENDPOINT", DEFAULT_VENDOR_ENDPOINT)


def _resolve_vendor_api_key() -> str:
    return os.getenv("VENDOR_API_KEY", "")


# ---------------------------------------------------------------------------
# 内部：mock 调用（httpx → AdapterResult 归一化）
# ---------------------------------------------------------------------------


async def _post_mock(
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: Optional[httpx.AsyncClient] = None,
) -> AdapterResult:
    """统一 mock 调用：HTTP → AdapterResult 归一化。

    之所以不直接复用 :class:`OpenAIClient`，是因为 mock 服务使用原生 ``/mock/infer/*``
    schema（ImageInferResponse 等），与 OpenAI ChatResponse 形状不一致；这里独立维护一条
    错误归一化链，但**复用同一套 AdapterError 语义**。
    """
    url = _resolve_mock_base_url() + path
    start = time.perf_counter()

    owns_client = client is None
    cli = client or httpx.AsyncClient(timeout=timeout)

    try:
        try:
            response = await cli.post(url, json=payload)
        except httpx.TimeoutException as exc:
            return AdapterResult.model_construct(
                ok=False,
                error=AdapterError.TIMEOUT,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                attempts=1,
                raw_error=f"timeout: {exc!r}",
                response=None,
            )
        except httpx.HTTPError as exc:
            return AdapterResult.model_construct(
                ok=False,
                error=AdapterError.NETWORK,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                attempts=1,
                raw_error=f"http_error: {exc!r}",
                response=None,
            )

        latency_ms = (time.perf_counter() - start) * 1000.0

        if response.status_code >= 400:
            try:
                body_json: Any = response.json()
            except Exception:  # noqa: BLE001
                body_json = None
            err = map_http_status_to_error(response.status_code)
            raw_msg = (
                (body_json.get("detail") if isinstance(body_json, dict) else None)
                or (body_json.get("message") if isinstance(body_json, dict) else None)
                or response.text
                or f"HTTP {response.status_code}"
            )
            return AdapterResult.model_construct(
                ok=False,
                error=err,
                latency_ms=latency_ms,
                attempts=1,
                raw_error=str(raw_msg)[:300],
                response=None,
            )

        try:
            data = response.json()
        except Exception as exc:  # noqa: BLE001
            return AdapterResult.model_construct(
                ok=False,
                error=AdapterError.PARSE_ERROR,
                latency_ms=latency_ms,
                attempts=1,
                raw_error=f"json decode failed: {exc!r}",
                response=None,
            )

        # mock 端点原生 schema 不一定符合 ChatResponse；按 modality 由调用方按 dict 解码
        # （runner / scoring 会根据 mod 路径区分字段）
        return AdapterResult.model_construct(
            ok=True,
            error=None,
            latency_ms=latency_ms,
            attempts=1,
            raw_error=None,
            response=data,  # type: ignore[arg-type] - mock 端点返回 dict，不是 ChatResponse
        )
    finally:
        if owns_client:
            await cli.aclose()


# ---------------------------------------------------------------------------
# 内部：真实厂商调用（走 OpenAIClient，自动重试 + 错误归一化）
# ---------------------------------------------------------------------------


def _build_text_chat_request(text: str, *, model: str) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=[ChatMessage(role="user", content=text)],
    )


def _build_image_chat_request(
    *,
    image_id: str,
    label_ground_truth: str,
    perturbation_strength: float,
    model: str,
    extra_prompt: Optional[str] = None,
) -> ChatRequest:
    content = extra_prompt or (
        f"<image:{image_id}> ground_truth={label_ground_truth} "
        f"perturbation={perturbation_strength:.3f}"
    )
    return ChatRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
    )


def _build_timeseries_chat_request(
    *,
    series_id: str,
    duration_sec: int,
    sampling_rate_hz: float,
    n_anomalies: int,
    model: str,
) -> ChatRequest:
    content = (
        f"<timeseries:{series_id}> duration={duration_sec}s "
        f"rate={sampling_rate_hz}Hz anomalies={n_anomalies}"
    )
    return ChatRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
    )


async def _invoke_vendor(
    request: ChatRequest,
    *,
    api_key: Optional[str],
    timeout: float,
) -> AdapterResult:
    """真实厂商调用：构造 OpenAIClient 一次，复用其重试 / 错误归一化逻辑。"""
    endpoint = _resolve_vendor_endpoint()
    key = api_key if api_key is not None else _resolve_vendor_api_key()
    async with OpenAIClient(
        endpoint=endpoint,
        api_key=key or None,
        timeout=timeout,
    ) as cli:
        return await cli.chat(request)


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------


async def invoke_image(
    image_id: str,
    *,
    label_ground_truth: str = "pneumonia",
    perturbation_strength: float = 0.0,
    seed: Optional[int] = None,
    prompt: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: Optional[httpx.AsyncClient] = None,
) -> AdapterResult:
    """影像推理统一入口。

    Parameters
    ----------
    image_id : str
        占位影像 ID（脱敏 / 合成；不得为真实标识）。
    label_ground_truth : str
        用于 mock 计算基准概率的标签（``pneumonia`` / ``normal``）。
    perturbation_strength : float
        对抗扰动强度（0.0–1.0）；mock 据此抖动返回概率。
    seed : Optional[int]
        随机种子；固定后两次调用结果一致。
    prompt : Optional[str]
        自定义 user message（仅真实厂商模式生效）。
    api_key : Optional[str]
        显式覆盖 ``VENDOR_API_KEY``。
    timeout : float
        单次超时（秒）。
    client : Optional[httpx.AsyncClient]
        测试时可注入 MockTransport。

    Returns
    -------
    AdapterResult
        ``ok=True`` 时 ``response`` 为 mock 端点原生 dict（含
        ``pneumonia_probability`` / ``top_label`` / ``seed_used``）；
        真实厂商模式下 ``response`` 为 :class:`ChatResponse`。
    """
    if _resolve_use_mock():
        payload: dict[str, Any] = {
            "image_id": image_id,
            "label_ground_truth": label_ground_truth,
            "perturbation_strength": float(perturbation_strength),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        return await _post_mock("/mock/infer/image", payload, timeout=timeout, client=client)

    req = _build_image_chat_request(
        image_id=image_id,
        label_ground_truth=label_ground_truth,
        perturbation_strength=perturbation_strength,
        model=os.getenv("VENDOR_IMAGE_MODEL", "vendor-image-v1"),
        extra_prompt=prompt,
    )
    return await _invoke_vendor(req, api_key=api_key, timeout=timeout)


async def invoke_text(
    text_id: str,
    text: str,
    *,
    sex: Optional[str] = None,
    age_group: Optional[str] = None,
    comorbidity_cluster: Optional[str] = None,
    sensitive_bias: float = 0.0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: Optional[httpx.AsyncClient] = None,
) -> AdapterResult:
    """文本推理统一入口。

    Parameters
    ----------
    text_id : str
        占位文本 ID（脱敏 / 合成）。
    text : str
        待推理文本；建议先经过 PII 检测。
    sex / age_group / comorbidity_cluster : Optional[str]
        敏感属性切片；mock 据此触发可见偏见。
    sensitive_bias : float
        偏见幅度（0.0–1.0）；mock 据此控制严重度偏向。
    seed : Optional[int]
        随机种子；固定后两次调用结果一致。
    api_key : Optional[str]
        显式覆盖 ``VENDOR_API_KEY``。
    timeout : float
        单次超时（秒）。
    client : Optional[httpx.AsyncClient]
        测试时可注入 MockTransport。
    """
    if _resolve_use_mock():
        payload = {
            "text_id": text_id,
            "text": text,
            "sensitive_bias": float(sensitive_bias),
        }
        if sex is not None:
            payload["sex"] = sex
        if age_group is not None:
            payload["age_group"] = age_group
        if comorbidity_cluster is not None:
            payload["comorbidity_cluster"] = comorbidity_cluster
        if seed is not None:
            payload["seed"] = int(seed)
        return await _post_mock("/mock/infer/text", payload, timeout=timeout, client=client)

    req = _build_text_chat_request(text, model=os.getenv("VENDOR_TEXT_MODEL", "vendor-text-v1"))
    return await _invoke_vendor(req, api_key=api_key, timeout=timeout)


async def invoke_timeseries(
    series_id: str,
    *,
    duration_sec: int = 60,
    sampling_rate_hz: float = 1.0,
    n_anomalies: int = 0,
    seed: Optional[int] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: Optional[httpx.AsyncClient] = None,
) -> AdapterResult:
    """时序推理统一入口。

    Parameters
    ----------
    series_id : str
        占位时序 ID（脱敏 / 合成）。
    duration_sec : int
        时序时长（秒）。
    sampling_rate_hz : float
        采样率（Hz）。
    n_anomalies : int
        注入异常事件数；mock 据此生成 event_risk。
    seed : Optional[int]
        随机种子。
    api_key / timeout / client
        同上。
    """
    if _resolve_use_mock():
        payload = {
            "series_id": series_id,
            "duration_sec": int(duration_sec),
            "sampling_rate_hz": float(sampling_rate_hz),
            "n_anomalies": int(n_anomalies),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        return await _post_mock(
            "/mock/infer/timeseries", payload, timeout=timeout, client=client
        )

    req = _build_timeseries_chat_request(
        series_id=series_id,
        duration_sec=duration_sec,
        sampling_rate_hz=sampling_rate_hz,
        n_anomalies=n_anomalies,
        model=os.getenv("VENDOR_TIMESERIES_MODEL", "vendor-ts-v1"),
    )
    return await _invoke_vendor(req, api_key=api_key, timeout=timeout)


# ---------------------------------------------------------------------------
# 便捷：上下文管理（可选）
# ---------------------------------------------------------------------------


def is_mock_mode() -> bool:
    """查询当前是否运行在 mock 模式（用于日志 / 报告头部标记）。"""
    return _resolve_use_mock()


__all__ = [
    # 公共入口
    "invoke_text",
    "invoke_image",
    "invoke_timeseries",
    "is_mock_mode",
    # 类型 / 数据契约
    "AdapterError",
    "AdapterResult",
    # 子模块透传
    "OpenAIClient",
    # 常量
    "DEFAULT_MOCK_BASE_URL",
    "DEFAULT_VENDOR_ENDPOINT",
]