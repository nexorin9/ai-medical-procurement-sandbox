"""api · FastAPI 后端路由

- ``main``：FastAPI app + lifespan + CORS
- ``routes``：业务路由 (/evaluate /report /compare /seed) + 可观测路由 (/health /ready /metrics)
- ``auth``：API Key 中间件占位
- ``schemas``：Pydantic 请求 / 响应模型
"""

from __future__ import annotations

from .auth import (
    AUTH_EXEMPT_PATHS,
    attach_auth_middleware,
    is_api_key_configured,
    is_path_exempt,
    require_api_key,
)
from .main import app, create_app, get_app_for_test
from .routes import (
    load_cached_evaluation,
    router as api_router,
)

__all__ = [
    # main
    "app",
    "create_app",
    "get_app_for_test",
    # routes
    "api_router",
    "load_cached_evaluation",
    # auth
    "AUTH_EXEMPT_PATHS",
    "attach_auth_middleware",
    "is_api_key_configured",
    "is_path_exempt",
    "require_api_key",
]