"""adapter.mock_runner · mock AI 服务启动入口

支持命令行参数：

- ``--host``  监听地址（默认 0.0.0.0）
- ``--port``  监听端口（默认 9000，可由环境变量 MOCK_AI_PORT 覆盖）
- ``--reload``  开发模式热重载

使用示例：

.. code-block:: bash

    python -m ai_medical_procurement_sandbox.src.core.adapter.mock_runner --port 9000
"""
from __future__ import annotations

import argparse
import os

import uvicorn

from .mock_ai_server import DEFAULT_PORT, app


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ai-medical-procurement-sandbox-mock",
        description="启动 AI 医疗采购前自测沙盘 mock AI 推理服务。",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("MOCK_AI_HOST", "0.0.0.0"),
        help="监听地址（默认 0.0.0.0，可由 MOCK_AI_HOST 覆盖）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MOCK_AI_PORT", str(DEFAULT_PORT))),
        help=f"监听端口（默认 {DEFAULT_PORT}）",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="开发模式：开启 uvicorn 热重载",
    )
    parser.add_argument(
        "--log-level",
        default=os.getenv("LOG_LEVEL", "info"),
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="uvicorn 日志级别（默认 info）",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    uvicorn.run(
        "ai_medical_procurement_sandbox.src.core.adapter.mock_ai_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()