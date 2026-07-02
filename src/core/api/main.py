"""FastAPI app + lifespan + CORS（任务 #43）。

入口：

- :func:`create_app` — 工厂函数（便于单测构造独立 app / 挂中间件）
- :data:`app` — 默认实例（``uvicorn src.core.api.main:app`` 直接启动）

设计要点：

1. **CORS 默认全放开**（开发模式）；生产部署应通过环境变量收紧
   （``Settings.cors_origins``）。
2. **lifespan** — 仅在启动 / 关闭时打日志，**不**做耗时初始化（避免阻塞启动）。
3. **OpenAPI 自动** — :func:`create_app` 不显式配置 ``title`` / ``version``，
   沿用 :class:`fastapi.FastAPI` 默认值；便于 :func:`test_api.py` 校验 ``/docs``。
4. **Auth middleware 兜底** — :func:`auth.attach_auth_middleware` 路由层校验
   与中间件层校验同时存在；中间件层在路由匹配**之前**拦截，避开 dependency
   与 Request 上下文的耦合。
5. **Exception handler** — 任何未捕获异常统一返回 JSON ``{"detail": "...", "error_type": "..."}``，
   便于前端解析。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .auth import AUTH_EXEMPT_PATHS, attach_auth_middleware, is_api_key_configured
from .routes import router as api_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _default_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """默认 lifespan：启动 / 关闭日志。

    不做耗时初始化（避免阻塞启动；评测模块在第一次请求时懒加载）。
    """
    logger.info("api.main: starting FastAPI app")
    if is_api_key_configured():
        logger.info("api.main: API_KEY 已配置（生产模式）")
    else:
        logger.warning("api.main: API_KEY 未配置（开发模式 — 请在生产环境设置 API_KEY）")
    try:
        yield
    finally:
        logger.info("api.main: shutting down FastAPI app")


def create_app(
    *,
    title: str = "AI Medical Procurement Sandbox API",
    version: str = "0.1.0",
    cors_origins: Optional[list] = None,
    lifespan: Any = None,
) -> FastAPI:
    """工厂函数：构造 FastAPI app。

    Args:
        title: OpenAPI 标题。
        version: OpenAPI 版本。
        cors_origins: CORS 白名单；``None`` 时默认 ``["*"]``（开发模式）。
        lifespan: 自定义 lifespan；``None`` 时走 :func:`_default_lifespan`。
    """

    app = FastAPI(
        title=title,
        version=version,
        lifespan=lifespan or _default_lifespan,
    )

    # --- CORS（默认放开，便于本地 vite dev 代理） ---
    origins = cors_origins if cors_origins is not None else ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Auth middleware（与 routes.py 中的 require_api_key dependency 双保险） ---
    attach_auth_middleware(app)

    # --- 业务 + 可观测路由 ---
    app.include_router(api_router)

    # --- 异常 handler：统一 JSON 形状 ---
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # exc.errors() 中的 ctx 可能含 ValueError 等不可 JSON 序列化的对象
        # 这里显式只保留 type/loc/msg/input，避免在响应序列化时再炸一次。
        safe_errors: list = []
        for err in exc.errors():
            safe = {
                "type": err.get("type"),
                "loc": list(err.get("loc") or []),
                "msg": err.get("msg"),
            }
            inp = err.get("input")
            try:
                import json as _json

                _json.dumps(inp)
                safe["input"] = inp
            except Exception:  # noqa: BLE001
                safe["input"] = repr(inp)
            safe_errors.append(safe)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "请求参数校验失败",
                "error_type": "validation",
                "errors": safe_errors,
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("api.main: 未捕获异常 at %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": f"内部错误: {type(exc).__name__}: {exc}",
                "error_type": "internal",
            },
        )

    return app


# 默认实例：``uvicorn ai_medical_procurement_sandbox.src.core.api.main:app --port 8000``
app = create_app()


def get_app_for_test() -> FastAPI:
    """供单测 / doctest 使用的工厂快捷。"""
    return create_app()


__all__ = [
    "app",
    "create_app",
    "get_app_for_test",
    "AUTH_EXEMPT_PATHS",
]