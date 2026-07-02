"""cli.report · 导出 NMPA 报告（PDF / docx / JSON + 审计 trail + 修复建议）

设计要点：

1. **复用 ``report.pipeline`` 端到端入口** — 单一真源，三格式共享
   时间戳 / 字段顺序 / 审计 trail。
2. **输入既支持 ScoringOutput JSON 也支持 ``evaluate run`` 落盘结果** —
   兼容 ``--scoring ./scoring_output.json`` + ``--samples <modality,n>``
   二次生成（仅供 demo / CI 流水线）。
3. **签字位留白 + 中文报告** — 默认 ``language=zh``，包含信息科 / 医务
   / 法务三栏签字位。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..bias.runner import ModelSpec
from ..datasets import unified_loader
from ..report.pipeline import render_full_nmpa_report_to_dir
from ..scoring.pipeline import ScoringOutput

logger = logging.getLogger(__name__)
console = Console(stderr=False)

report_app = typer.Typer(
    name="report",
    help="导出 NMPA 报告（PDF / docx / JSON）",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _load_scoring_output(path: Path) -> ScoringOutput:
    """从 JSON 文件读 ScoringOutput（仅重建顶层字段，**不**重跑）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # 注：完整重建 dataclass 需要 import 内部类；这里走「直接调用
    # render_full_nmpa_report」风格——to_dict() 已经把所有字段序列化，
    # 下游 pipeline 接受 Mapping（见 report.pipeline._coerce_model_spec /
    # _scoring_summary_for_audit）。
    return data  # type: ignore[return-value]


@report_app.command("render")
def report_render(
    scoring: Path = typer.Option(
        Path("./scoring_output.json"),
        "--scoring",
        "-s",
        help="ScoringOutput JSON 路径（来自 evaluate run）",
    ),
    output_dir: Path = typer.Option(
        Path("./nmpa_report"),
        "--output",
        "-o",
        help="NMPA 报告三格式 + 审计 log 落盘目录",
    ),
    vendor_id: str = typer.Option(
        "mock-vendor-A", "--vendor", "-v", help="候选模型标识"
    ),
    modality: str = typer.Option("text", "--modality", "-m", help="数据模态"),
    samples_n: int = typer.Option(30, "--samples", "-n", help="回填 n_samples 字段"),
    test_operator: str = typer.Option(
        "信息科-未指定", "--operator", help="测试人"
    ),
    test_institution: str = typer.Option(
        "测试医院-未指定", "--institution", help="测试机构"
    ),
    language: str = typer.Option("zh", "--lang", help="zh / en"),
    include_suggestions: bool = typer.Option(
        True, "--suggestions/--no-suggestions", help="生成修复建议"
    ),
) -> None:
    """根据 ScoringOutput JSON 导出 NMPA 三格式报告 + 审计 trail。"""
    scoring_data = _load_scoring_output(scoring)

    # 重新加载测试集摘要（仅供 NmpaReport.test_dataset 字段填充）
    ds = unified_loader(modality=modality, n=samples_n if samples_n > 0 else 30)
    samples = list(ds.samples)

    model_spec = ModelSpec(
        model_id=vendor_id,
        sensitive_bias=0.0,
        description=f"{vendor_id} | cli-report",
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pkg = render_full_nmpa_report_to_dir(
        scoring_output=scoring_data,
        output_dir=output_dir,
        model_spec=model_spec,
        samples=samples,
        modality=modality,
        test_operator=test_operator,
        test_institution=test_institution,
        language=language,
        include_suggestions=include_suggestions,
    )

    summary = pkg.to_dict()
    console.print(f"[green]✓[/green] NMPA 报告已生成：{output_dir}/")
    for k in ("pdf_path", "docx_path", "json_path", "audit_path", "suggestions_path"):
        v = summary.get(k)
        if v:
            console.print(f"  · {k}: {v}")
    console.print(f"  · grade: {summary.get('grade')}  score: {summary.get('overall_score')}")
    console.print(f"  · audit_is_valid: {summary.get('audit_is_valid')}")


__all__ = ["report_app", "report_render"]