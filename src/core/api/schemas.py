"""Pydantic 请求 / 响应模型（任务 #43）。

约束：

- 请求 / 响应模型严格用 ``pydantic.BaseModel``，便于 FastAPI 自动生成 OpenAPI。
- 不复用业务侧 ``dataclass``（避免 ``model_dump_json`` 与 ORM 风格序列化混淆）；
  在 ``routes.py`` 中通过 ``to_dict()`` / ``to_json()`` 显式转 dict。
- 字段命名遵循 ``snake_case``（与 YAML / 业务侧一致），输出 JSON 字段不变。
- ``weight`` / ``score`` / ``grade`` 字段加约束，避免「0~100 之外」或「非枚举等级」脏数据进入。
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# 通用：模型规格 + 样本
# ---------------------------------------------------------------------------

ModalityLiteral = Literal["text", "image", "timeseries", "mixed"]
GradeLiteral = Literal["low", "medium", "high", "unacceptable"]
SensitiveLiteral = Literal["sex", "age_group", "comorbidity_cluster"]


class ModelSpecIn(BaseModel):
    """候选模型规格（兼容 bias.runner.ModelSpec / probe.runner.ModelSpec）。"""

    model_config = ConfigDict(extra="allow")

    model_id: str = Field(..., min_length=1, max_length=128)
    vendor_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    sensitive_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    description: Optional[str] = None

    @field_validator("model_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model_id must be non-empty")
        return v.strip()


class SampleIn(BaseModel):
    """单条测试样本（脱敏样例；不引入真实标识约束）。

    ``text`` / ``image_b64`` / ``heart_rate`` 三选一存在；其他字段透传。
    """

    model_config = ConfigDict(extra="allow")

    sample_id: Optional[str] = None
    text: Optional[str] = None
    label: Optional[str] = None
    sensitive: Optional[Dict[str, Any]] = None
    modality: Optional[ModalityLiteral] = None
    # 时序数据（可选；如出现则视为心跳序列）
    heart_rate: Optional[List[float]] = None
    spo2: Optional[List[float]] = None
    systolic_bp: Optional[List[float]] = None


# ---------------------------------------------------------------------------
# 业务请求模型
# ---------------------------------------------------------------------------


class EvaluateRequest(BaseModel):
    """POST /evaluate 请求体。"""

    model_config = ConfigDict(extra="forbid")

    model_spec: ModelSpecIn
    samples: List[SampleIn] = Field(default_factory=list)
    modality: ModalityLiteral = "text"
    sensitive_attr: SensitiveLiteral = "sex"
    weights: Optional[Dict[Literal["adversarial", "bias", "probe"], float]] = None
    vendor_baseline: Optional[Dict[str, Any]] = None
    comparison_models: Optional[List[ModelSpecIn]] = None
    run_attribution: bool = True
    run_horizontal_compare: bool = False
    seed: int = Field(default=42, ge=0)
    n_replay: int = Field(default=10, ge=1, le=200)

    @field_validator("weights")
    @classmethod
    def _check_weights(cls, v: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if v is None:
            return v
        s = sum(v.values())
        if abs(s - 1.0) > 1e-3:
            raise ValueError(f"weights must sum to 1.0, got {s}")
        return v


class ReportRequest(BaseModel):
    """POST /report 请求体（基于已存在的 evaluate 缓存 id）。"""

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str = Field(..., min_length=1)
    format: Literal["pdf", "docx", "json", "all"] = "all"
    language: Literal["zh", "en"] = "zh"
    include_suggestions: bool = True
    test_operator: str = "信息科-未指定"
    test_institution: str = "测试医院-未指定"


class CompareRequest(BaseModel):
    """POST /compare 请求体（两份 ScoringOutput JSON 字符串）。"""

    model_config = ConfigDict(extra="forbid")

    v1_label: str = "v1"
    v2_label: str = "v2"
    v1: str = Field(..., description="v1 ScoringOutput JSON 字符串")
    v2: str = Field(..., description="v2 ScoringOutput JSON 字符串")
    detect_new_risk: bool = True
    format: Literal["html", "docx", "json"] = "json"


# ---------------------------------------------------------------------------
# 业务响应模型
# ---------------------------------------------------------------------------


class EvaluateResponse(BaseModel):
    """POST /evaluate 响应。"""

    model_config = ConfigDict(extra="allow")

    evaluation_id: str
    score: float = Field(..., ge=0.0, le=100.0)
    grade: GradeLiteral
    sub_scores: Dict[Literal["adversarial", "bias", "probe"], float]
    attribution: Optional[Dict[str, Any]] = None
    baseline_diff: Optional[Dict[str, Any]] = None
    model_comparison: Optional[Dict[str, Any]] = None
    degradation_notes: List[str] = Field(default_factory=list)
    timestamp: str
    summary_hash: str


class ReportFile(BaseModel):
    format: Literal["pdf", "docx", "json"]
    path: str
    size_bytes: int


class ReportResponse(BaseModel):
    evaluation_id: str
    files: List[ReportFile] = Field(default_factory=list)
    suggestions_count: int = 0
    audit_chain_ok: bool = True


class CompareResponse(BaseModel):
    v1_label: str
    v2_label: str
    n_changed: int
    score_delta: float
    grade_changed: bool
    new_risk_dimensions: List[Dict[str, Any]] = Field(default_factory=list)
    diff_path: Optional[str] = None
    summary_hash: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    api_key_configured: bool


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: Dict[str, bool]
    missing: List[str] = Field(default_factory=list)


class MetricsResponse(BaseModel):
    """轻量 metrics 响应（避免引入 prometheus_client 强依赖）。

    暴露：累计请求数 / 累计失败数 / 累计 latency（秒）/ 当前 evaluate 缓存大小。
    """

    requests_total: int
    failures_total: int
    latency_seconds_total: float
    evaluation_cache_size: int
    uptime_seconds: float


# ---------------------------------------------------------------------------
# 错误响应（统一形状）
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    detail: str
    error_type: str
    status_code: int


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _resolve_sensitive_attr(data: Any) -> Any:
    """把 dict-like 的 sensitive 字段解析为 :class:`SensitiveAttr`。

    - ``data`` 为 :class:`SensitiveAttr` 实例：直接返回。
    - ``data`` 为 dict：调用 :meth:`SensitiveAttr.from_dict`。
    - ``data`` 为 None：返回 :class:`SensitiveAttr` 全 None 默认值。
    - 任何异常：返回 :class:`SensitiveAttr` 全 None 默认值（不阻断请求）。
    """
    try:
        from ai_medical_procurement_sandbox.src.core.datasets.schemas import (  # type: ignore
            SensitiveAttr as _SensitiveAttr,
        )
    except Exception:  # noqa: BLE001
        return None

    if isinstance(data, _SensitiveAttr):
        return data
    if isinstance(data, dict):
        try:
            return _SensitiveAttr.from_dict(data)
        except Exception:  # noqa: BLE001
            return _SensitiveAttr()
    return _SensitiveAttr()