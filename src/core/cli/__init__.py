"""cli · Typer 命令行入口

子命令：
- ``evaluate``：跑三类基准（对抗扰动 / 偏见切片 / 输入探针）+ 输出评分
- ``report``：导出 NMPA 报告（PDF / docx / JSON）
- ``compare``：历史版本 diff（v1 vs v2）
- ``seed``：生成脱敏样例测试集到本地

入口函数：
- :func:`main` — 编排层 ``python -m ...`` / ``ai-sandbox`` 调用
- :func:`build_app` — 工厂函数（便于单测构造独立 Typer app）
"""

from __future__ import annotations

import logging
from typing import Optional

import typer

from .compare import compare_app
from .evaluate import evaluate_app
from .report import report_app
from .seed import seed_app

logger = logging.getLogger(__name__)

# 顶层 Typer app（pyproject entry point 入口）
app = typer.Typer(
    name="ai-sandbox",
    help="医疗 AI 采购前自测沙盘 — 对候选 AI 模型跑对抗扰动 / 偏见切片 / 输入探针三类基准。",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

# 4 个子命令作为 sub-typer 注册
app.add_typer(evaluate_app, name="evaluate", help="跑三类基准 + 输出评分 + JSON 落盘")
app.add_typer(report_app, name="report", help="导出 NMPA 报告（PDF / docx / JSON）")
app.add_typer(compare_app, name="compare", help="历史版本对比（v1 vs v2 diff）")
app.add_typer(seed_app, name="seed", help="生成脱敏样例测试集到本地")


def build_app() -> typer.Typer:
    """构造顶层 Typer app 工厂（便于单测构造独立实例 / 不污染全局）。"""
    local_app = typer.Typer(
        name="ai-sandbox",
        help="医疗 AI 采购前自测沙盘",
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    local_app.add_typer(evaluate_app, name="evaluate")
    local_app.add_typer(report_app, name="report")
    local_app.add_typer(compare_app, name="compare")
    local_app.add_typer(seed_app, name="seed")
    return local_app


def main() -> None:
    """pyproject entry point: ``ai-sandbox ...``"""
    try:
        app()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        # Typer 默认对未捕获异常 traceback 打印冗长；CLI 友好提示
        typer.echo(f"[ai-sandbox] 错误: {exc}", err=True)
        raise typer.Exit(code=1)


__all__ = ["app", "build_app", "main"]