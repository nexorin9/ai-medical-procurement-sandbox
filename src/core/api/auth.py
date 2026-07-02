"""API Key 中间件（任务 #43）。

设计要点（与手册 §「API Key 中间件占位」一致）：

1. **占位实现** — 仅校验 ``X-API-Key`` header 与 ``Settings.api_key`` 是否匹配；
   未配置时（``api_key == ""`` 或 ``None``）仅 ``logger.warning``，**不强制鉴权**
   （开发友好；生产部署应通过反向代理层加固）。
2. **延迟加载配置** — :func:`get_settings` 在第一次请求时构造，避免 import 期间
   因 .env 缺失导致整个进程崩溃。
3. **可单测覆盖** — 通过 :func:`require_api_key` 的 dependency 形式提供，便于
   pytest 在 ``app.dependency_overrides`` 注入 fake。
4. **路径豁免** — :data:`AUTH_EXEMPT_PATHS` 中的可观测路由（``/health`` 、
   ``/ready`` 、``/metrics``、``/docs``、``/openapi.json``、``/redoc``）默认
   免鉴权，便于监控探针访问。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Iterable, Optional, Set

from fastapi import Header, HTTPException, status

logger = logging.getLogger(__name__)


# 默认豁免路径集合（可观测 + 文档）
AUTH_EXEMPT_PATHS: Set[str] = {
    "/health",
    "/ready",
    "/metrics",
    "/docs",
    "/openapi.json",
    "/redoc",
    "/docs/oauth2-redirect",
}


# Settings 默认值（与 config.py 一致）；视为「未显式配置」的占位符
_PLACEHOLDER_API_KEYS: Set[str] = {
    "",
    "local-dev-api-key",
}


def _read_api_key_from_env() -> Optional[str]:
    """从 ``API_KEY`` 环境变量读取 API key。

    **不**读 ``Settings.api_key``（其默认值 ``"local-dev-api-key"`` 是开发占位符，
    不能视为生产鉴权 key），仅看运行时环境变量；环境变量缺失 / 空 / 等于占位符
    都视为「未配置」（开发模式）。
    """
    env_key = os.environ.get("API_KEY")
    if env_key is None:
        return None
    env_key = env_key.strip()
    if not env_key or env_key in _PLACEHOLDER_API_KEYS:
        return None
    return env_key


def is_api_key_configured() -> bool:
    """是否配置了非空 API key。"""
    k = _read_api_key_from_env()
    return bool(k and k.strip())


def require_api_key(
    x_api_key: Optional[str] = Header(
        default=None,
        alias="X-API-Key",
        description="API Key（X-API-Key header；与 .env API_KEY 一致）",
    ),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> str:
    """FastAPI dependency：校验 API Key。

    - 当 ``api_key`` 未配置时：仅 ``logger.warning``，放行（开发模式）。
    - 当 ``api_key`` 已配置但 header 缺失 / 不匹配：抛 ``401``。
    - 支持 ``Authorization: Bearer <key>`` 与 ``X-API-Key: <key>`` 两种形式。
    """
    configured = _read_api_key_from_env()
    if not configured:
        # 未配置：放行 + 一次性警告（用 has_warned 节流）
        if not getattr(require_api_key, "_has_warned", False):
            logger.warning(
                "API_KEY 未配置，/evaluate /report /compare 路由以开发模式放行。"
                "生产环境务必在 .env 设置 API_KEY=*** 后重启。"
            )
            require_api_key._has_warned = True  # type: ignore[attr-defined]
        return "dev-mode"

    supplied: Optional[str] = None
    if x_api_key:
        supplied = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()

    if not supplied:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 API Key：需在 X-API-Key header 或 Authorization: Bearer 中提供",
        )
    if supplied != configured:
        # 不在日志中泄露 key 内容
        logger.warning("API Key 不匹配（长度 %d）", len(supplied))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key 不匹配",
        )
    return supplied


def is_path_exempt(path: str, exempt: Optional[Iterable[str]] = None) -> bool:
    """判断 ``path`` 是否在豁免集合中。"""
    items = set(exempt) if exempt is not None else AUTH_EXEMPT_PATHS
    # 精确匹配 + 前缀匹配（/docs 与 /docs/oauth2-redirect 同源）
    if path in items:
        return True
    for ex in items:
        if path.startswith(ex + "/"):
            return True
    return False


def attach_auth_middleware(app: Any) -> None:
    """把 API Key 校验挂到 FastAPI app 的 middleware 链上。

    选用 ``BaseHTTPMiddleware`` 而非 dependency，是为了在路由匹配**之前**拦截，
    并对豁免路径直接放行；同时保留 dependency 形式供单测覆盖。
    """

    @app.middleware("http")
    async def _api_key_middleware(request: Any, call_next: Any):  # type: ignore[no-redef]
        path = request.url.path
        if is_path_exempt(path):
            return await call_next(request)
        # 复用 dependency 逻辑（构造一个伪 header 调用）
        x_api_key = request.headers.get("x-api-key")
        authorization = request.headers.get("authorization")
        configured = _read_api_key_from_env()
        if not configured:
            if not getattr(attach_auth_middleware, "_has_warned", False):
                logger.warning("API_KEY 未配置，middleware 放行（开发模式）")
                attach_auth_middleware._has_warned = True  # type: ignore[attr-defined]
            return await call_next(request)
        supplied = x_api_key or (
            authorization[7:].strip()
            if authorization and authorization.lower().startswith("bearer ")
            else None
        )
        if not supplied or supplied != configured:
            from fastapi.responses import JSONResponse

            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "API Key 缺失或不匹配", "error_type": "auth"},
            )
        return await call_next(request)