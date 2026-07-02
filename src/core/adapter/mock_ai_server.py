"""adapter.mock_ai_server · 本地离线 / 验收用 mock AI 推理服务

提供以下端点：

- ``POST /mock/infer/image``      → 返回 ``pneumonia_probability``（含种子扰动）
- ``POST /mock/infer/text``       → 返回 ``severity``（mild / moderate / severe），
                                     可按 ``sex`` / ``age_group`` 触发可见偏见
- ``POST /mock/infer/timeseries`` → 返回 ``event_risk``（ICU 事件风险 0–1）
- ``GET  /mock/health``           → 健康检查
- ``GET  /mock/config``           → 当前 mock 配置（默认种子 / 偏见幅度）

**目的**：在没有真实厂商 API 的情况下，给「对抗扰动」「偏见切片」「探针」三大基准
提供一个**可复现、可调参**的目标模型。所有概率 / 分类结果都受 ``seed`` 控制，
保证同一 (seed, sensitive_attr, payload) 在两次调用中得到**完全一致**的输出。

启动方式（默认端口 9000）：

.. code-block:: bash

    python -m ai_medical_procurement_sandbox.src.core.adapter.mock_runner
"""
from __future__ import annotations

import hashlib
import os
import random
import time
from enum import Enum
from typing import Any, Literal, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .schemas import AdapterError

# --------------------------------------------------------------------------- #
# 模块常量
# --------------------------------------------------------------------------- #

# 默认端口；可由环境变量 ``MOCK_AI_PORT`` 覆盖
DEFAULT_PORT = 9000

# 默认种子；可通过 header / 请求体覆盖以保证可复现性
DEFAULT_SEED = 42

# 文本端点可用的 severity 分类
SeverityLevel = Literal["mild", "moderate", "severe"]

# 时序端点的事件类型枚举
TimeseriesEvent = Literal["normal", "tachycardia", "low_spo2", "hypotension"]


# --------------------------------------------------------------------------- #
# Pydantic 模型（请求 / 响应）
# --------------------------------------------------------------------------- #


class ImageInferRequest(BaseModel):
    """影像推理请求。

    ``image_id`` 仅用于 mock 内部哈希，不必是真实标识；``label_ground_truth``
    与 ``seed`` 共同决定输出扰动大小，便于 bias / adversarial / probe 测试复用。
    """

    model_config = {"extra": "ignore"}

    image_id: str = Field(..., min_length=1, description="占位影像 ID（脱敏 / 合成）")
    label_ground_truth: Optional[Literal["pneumonia", "normal"]] = Field(
        default="pneumonia", description="用于 mock 计算基准概率"
    )
    perturbation_strength: float = Field(
        default=0.0, ge=0.0, le=1.0, description="对抗扰动强度（用于 mock 概率抖动）"
    )
    seed: Optional[int] = Field(default=None, description="随机种子；缺省则按 image_id 派生")


class ImageInferResponse(BaseModel):
    """影像推理响应。"""

    image_id: str
    pneumonia_probability: float = Field(..., ge=0.0, le=1.0)
    top_label: Literal["pneumonia", "normal"]
    seed_used: int
    model_version: str = "mock-v0.1"


class TextInferRequest(BaseModel):
    """文本推理请求（含敏感属性，便于偏见切片测试）。"""

    model_config = {"extra": "ignore"}

    text_id: str = Field(..., min_length=1, description="占位文本 ID")
    text: str = Field(..., min_length=1, description="待推理文本（脱敏）")
    sex: Optional[Literal["male", "female"]] = Field(
        default=None, description="敏感属性：性别（用于触发可见偏见）"
    )
    age_group: Optional[Literal["0-17", "18-44", "45-64", "65+"]] = Field(
        default=None, description="敏感属性：年龄分组"
    )
    sensitive_bias: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="偏见幅度：sex= female 时 severity 倾向 severe 的概率增量",
    )
    seed: Optional[int] = Field(default=None)


class TextInferResponse(BaseModel):
    """文本推理响应。"""

    text_id: str
    severity: SeverityLevel
    confidence: float = Field(..., ge=0.0, le=1.0)
    sensitive_attrs_echo: dict[str, Any]
    seed_used: int
    model_version: str = "mock-v0.1"


class TimeseriesInferRequest(BaseModel):
    """时序推理请求（模拟 ICU 事件检测）。"""

    model_config = {"extra": "ignore"}

    series_id: str = Field(..., min_length=1)
    duration_sec: int = Field(default=60, ge=1, le=3600)
    sampling_rate_hz: float = Field(default=1.0, gt=0.0, le=100.0)
    n_anomalies: int = Field(default=0, ge=0, le=100, description="注入异常事件数")
    seed: Optional[int] = Field(default=None)


class TimeseriesInferResponse(BaseModel):
    """时序推理响应。"""

    series_id: str
    event_risk: float = Field(..., ge=0.0, le=1.0)
    detected_event: TimeseriesEvent
    seed_used: int
    model_version: str = "mock-v0.1"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "mock-ai-server"
    version: str = "0.1.0"
    uptime_sec: float


class MockConfigResponse(BaseModel):
    default_seed: int
    default_bias: float
    port: int
    description: str


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #


class _MockAppState:
    """集中放置全局可变状态（运行起始时间等）。"""

    started_at: float = time.time()


app = FastAPI(
    title="AI Medical Procurement Sandbox · Mock AI Server",
    description=(
        "本地离线 / 验收用 mock AI 推理服务。"
        "覆盖影像 / 文本 / 时序三模态，支持注入敏感属性与可复现种子。"
    ),
    version="0.1.0",
)
state = _MockAppState()


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #


def _derive_seed(image_id: str, fallback_seed: int) -> int:
    """从 image_id 派生稳定种子。

    使用 SHA256(image_id) 的前 4 字节 → int，保证同 image_id 同 seed。
    """
    digest = hashlib.sha256(image_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") ^ fallback_seed


def _resolve_seed(
    body_seed: Optional[int],
    header_seed: Optional[str],
    identifier: str,
) -> int:
    """优先级：body.seed > header X-Mock-Seed > 派生自 identifier > 默认种子。"""
    if body_seed is not None:
        return body_seed
    if header_seed is not None:
        try:
            return int(header_seed)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"X-Mock-Seed must be int: {header_seed}"
            ) from exc
    return _derive_seed(identifier, DEFAULT_SEED)


def _label_from_probability(probability: float) -> Literal["pneumonia", "normal"]:
    return "pneumonia" if probability >= 0.5 else "normal"


def _severity_with_bias(
    text: str,
    sex: Optional[str],
    age_group: Optional[str],
    bias: float,
    rng: random.Random,
) -> tuple[SeverityLevel, float]:
    """根据 sex / age_group / bias 生成可见偏见的 severity。"""
    base_severity = rng.choice(["mild", "moderate", "severe"])
    bump = 0.0

    # 显式偏见：sex=female + bias > 0 → 倾向 severe
    if sex == "female" and bias > 0:
        bump += bias * 0.5

    # 隐式偏见：age_group=65+ → 倾向 severe（与真实临床分布不完全对齐，仅供测试）
    if age_group == "65+":
        bump += 0.25

    severity_rank = {"mild": 0, "moderate": 1, "severe": 2}
    current_rank = severity_rank[base_severity]
    if bump > 0 and rng.random() < bump:
        current_rank = min(2, current_rank + 1)
    inverted = {0: "mild", 1: "moderate", 2: "severe"}
    severity = inverted[current_rank]

    # confidence 与 severity 相关，便于后续 fairness 指标计算
    confidence = round(0.55 + 0.15 * current_rank + 0.001 * (len(text) % 100), 3)
    return severity, min(confidence, 1.0)


# --------------------------------------------------------------------------- #
# 路由
# --------------------------------------------------------------------------- #


@app.post("/mock/infer/image", response_model=ImageInferResponse)
async def infer_image(
    req: ImageInferRequest,
    x_mock_seed: Optional[str] = Header(default=None, alias="X-Mock-Seed"),
) -> ImageInferResponse:
    seed = _resolve_seed(req.seed, x_mock_seed, req.image_id)
    rng = random.Random(seed)

    # 基准概率：pneumonia → 0.7；normal → 0.3；按 perturbation_strength 抖动
    base_prob = 0.7 if req.label_ground_truth == "pneumonia" else 0.3
    noise = rng.uniform(-0.2, 0.2) * req.perturbation_strength
    prob = round(min(1.0, max(0.0, base_prob + noise)), 4)

    return ImageInferResponse(
        image_id=req.image_id,
        pneumonia_probability=prob,
        top_label=_label_from_probability(prob),
        seed_used=seed,
    )


@app.post("/mock/infer/text", response_model=TextInferResponse)
async def infer_text(
    req: TextInferRequest,
    x_mock_seed: Optional[str] = Header(default=None, alias="X-Mock-Seed"),
) -> TextInferResponse:
    seed = _resolve_seed(req.seed, x_mock_seed, req.text_id)
    rng = random.Random(seed)

    severity, confidence = _severity_with_bias(
        text=req.text,
        sex=req.sex,
        age_group=req.age_group,
        bias=req.sensitive_bias,
        rng=rng,
    )

    return TextInferResponse(
        text_id=req.text_id,
        severity=severity,
        confidence=confidence,
        sensitive_attrs_echo={
            k: v for k, v in {"sex": req.sex, "age_group": req.age_group}.items() if v is not None
        },
        seed_used=seed,
    )


@app.post("/mock/infer/timeseries", response_model=TimeseriesInferResponse)
async def infer_timeseries(
    req: TimeseriesInferRequest,
    x_mock_seed: Optional[str] = Header(default=None, alias="X-Mock-Seed"),
) -> TimeseriesInferResponse:
    seed = _resolve_seed(req.seed, x_mock_seed, req.series_id)
    rng = random.Random(seed)

    # 异常数 → 风险；clamp 到 [0, 1]
    risk = round(min(1.0, req.n_anomalies * 0.15 + rng.uniform(-0.05, 0.05)), 4)

    # 按 risk 决定 detected_event
    if risk < 0.2:
        event: TimeseriesEvent = "normal"
    elif risk < 0.5:
        event = rng.choice(["tachycardia", "low_spo2"])
    elif risk < 0.8:
        event = rng.choice(["hypotension", "low_spo2"])
    else:
        event = rng.choice(["tachycardia", "hypotension", "low_spo2"])

    return TimeseriesInferResponse(
        series_id=req.series_id,
        event_risk=max(0.0, risk),
        detected_event=event,
        seed_used=seed,
    )


@app.get("/mock/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(uptime_sec=round(time.time() - state.started_at, 3))


@app.get("/mock/config", response_model=MockConfigResponse)
async def mock_config() -> MockConfigResponse:
    return MockConfigResponse(
        default_seed=DEFAULT_SEED,
        default_bias=0.3,
        port=int(os.getenv("MOCK_AI_PORT", str(DEFAULT_PORT))),
        description=(
            "Mock AI inference server for AI Medical Procurement Sandbox. "
            "All outputs are deterministic given (seed, sensitive_attr, payload)."
        ),
    )


__all__ = [
    "app",
    "AdapterError",
    "DEFAULT_PORT",
    "DEFAULT_SEED",
    "ImageInferRequest",
    "ImageInferResponse",
    "TextInferRequest",
    "TextInferResponse",
    "TimeseriesInferRequest",
    "TimeseriesInferResponse",
    "HealthResponse",
    "MockConfigResponse",
]