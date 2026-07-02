"""adapter.schemas · OpenAI-compatible 协议 Pydantic 模型与错误枚举

供 :pymod:`ai_medical_procurement_sandbox.src.core.adapter.openai_compatible`
与 mock_ai_server 共享的数据契约。
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AdapterError(str, Enum):
    """Adapter 层错误归一化枚举。

    所有底层异常（HTTP 4xx / 5xx、网络中断、超时、解析失败、限流等）
    在 ``openai_compatible.OpenAIClient`` 中都被规约到下列枚举之一，
    上层（runner / scoring）只需 ``match``/``in`` 判定即可。
    """

    TIMEOUT = "timeout"
    NETWORK = "network"
    RATE_LIMITED = "rate_limited"
    AUTH_FAILED = "auth_failed"
    BAD_REQUEST = "bad_request"
    NOT_FOUND = "not_found"
    SERVER_ERROR = "server_error"
    PARSE_ERROR = "parse_error"
    UNKNOWN = "unknown"


# --------------------------------------------------------------------------- #
# Request / Response schemas
# --------------------------------------------------------------------------- #


class ChatMessage(BaseModel):
    """单条对话消息。

    role 取 OpenAI 标准三角色 ``system`` / ``user`` / ``assistant``。
    content 支持纯文本（多模态内容由各 adapter 单独处理）。
    """

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"] = Field(..., description="消息角色")
    content: str = Field(..., description="消息文本内容")


class ChatRequest(BaseModel):
    """/chat/completions 请求体（OpenAI 兼容子集）。"""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., description="目标模型 ID")
    messages: list[ChatMessage] = Field(..., min_length=1, description="对话消息列表")
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, description="采样温度")
    max_tokens: Optional[int] = Field(default=None, ge=1, description="最大生成 token 数")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="nucleus 采样阈值")
    stream: bool = Field(default=False, description="是否流式返回")


class ChatChoice(BaseModel):
    """OpenAI 兼容响应的单条 choice。"""

    model_config = ConfigDict(extra="ignore")

    index: int = Field(..., description="choice 序号")
    message: ChatMessage = Field(..., description="模型回复消息")
    finish_reason: Optional[str] = Field(default=None, description="结束原因")


class Usage(BaseModel):
    """token 用量统计（部分厂商可能不返回，OpenAI 兼容子集。"""

    model_config = ConfigDict(extra="ignore")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ChatResponse(BaseModel):
    """/chat/completions 响应体（OpenAI 兼容子集，宽松校验）。"""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., description="响应 ID")
    object: str = Field(default="chat.completion", description="对象类型")
    created: int = Field(..., description="创建时间（Unix 秒）")
    model: str = Field(..., description="实际使用的模型 ID")
    choices: list[ChatChoice] = Field(..., min_length=1, description="生成结果")
    usage: Optional[Usage] = Field(default=None, description="token 用量")


# --------------------------------------------------------------------------- #
# Adapter-level result wrapper
# --------------------------------------------------------------------------- #


class AdapterResult(BaseModel):
    """Adapter 调用的归一化结果。

    Attributes:
        ok: 是否成功
        error: 错误归一化枚举（仅在 ok=False 时有意义）
        response: ChatResponse（仅在 ok=True 时存在）
        latency_ms: 端到端时延（毫秒）
        attempts: 实际尝试次数（含重试）
        raw_error: 底层异常消息（仅在 ok=False 时存在，便于排查）
    """

    model_config = ConfigDict(extra="ignore")

    ok: bool
    error: Optional[AdapterError] = None
    response: Optional[ChatResponse] = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    attempts: int = Field(default=1, ge=1)
    raw_error: Optional[str] = None


def map_http_status_to_error(status_code: int) -> AdapterError:
    """HTTP 状态码 → AdapterError 映射。

    集中放置便于单测覆盖（4xx / 5xx / 429 等）。
    """
    if status_code == 408:
        return AdapterError.TIMEOUT
    if status_code == 429:
        return AdapterError.RATE_LIMITED
    if status_code in (401, 403):
        return AdapterError.AUTH_FAILED
    if status_code == 404:
        return AdapterError.NOT_FOUND
    if 400 <= status_code < 500:
        return AdapterError.BAD_REQUEST
    if 500 <= status_code < 600:
        return AdapterError.SERVER_ERROR
    return AdapterError.UNKNOWN


def parse_error_payload(body: Any) -> str:
    """从错误响应体中提取可读消息。

    支持 ``{"error": {"message": ...}}`` (OpenAI) 与 ``{"detail": ...}`` (FastAPI)。
    """
    if isinstance(body, dict):
        if isinstance(body.get("error"), dict):
            return str(body["error"].get("message", body["error"]))
        if "message" in body:
            return str(body["message"])
        if "detail" in body:
            detail = body["detail"]
            if isinstance(detail, list) and detail:
                return str(detail[0])
            return str(detail)
    if isinstance(body, str) and body:
        return body
    return ""
