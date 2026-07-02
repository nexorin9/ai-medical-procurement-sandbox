"""cli.compare · 历史版本 diff（v1 vs v2）

设计要点：

1. **复用 ``compare.diff_engine`` + ``compare.risk_delta``** — 两份
   ScoringOutput / NmpaReport JSON 走统一 diff 入口。
2. **输出三件套** — 控制台摘要 + HTML（人读）+ docx（采购评估会签单附件）。
3. **零 LLM 路径** — diff 与风险检测均为规则 + 阈值判断，不调用任何 LLM。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..compare import (
    detect_new_risk_dimensions,
    diff_two_reports,
    render_diff_docx,
    render_diff_html,
    write_diff_docx,
    write_diff_html,
)

logger = logging.getLogger(__name__)
console = Console(stderr=False)

compare_app = typer.Typer(
    name="compare",
    help="历史版本对比（v1 vs v2 diff）",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@compare_app.command("diff")
def compare_diff(
    v1: Path = typer.Option(..., "--v1", help="v1 ScoringOutput JSON 路径"),
    v2: Path = typer.Option(..., "--v2", help="v2 ScoringOutput JSON 路径"),
    output_dir: Path = typer.Option(
        Path("./compare_out"),
        "--output",
        "-o",
        help="diff 三件套 + 新风险维度清单落盘目录",
    ),
    sub_score_drop_threshold: float = typer.Option(
        5.0, "--sub-score-drop", help="sub_score 下降判定阈值（百分点）"
    ),
) -> None:
    """对比两份 ScoringOutput，输出 diff JSON + 新风险维度 + HTML/docx。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_v1 = json.loads(Path(v1).read_text(encoding="utf-8"))
    report_v2 = json.loads(Path(v2).read_text(encoding="utf-8"))

    diff_result = diff_two_reports(report_v1, report_v2)
    risk_delta = detect_new_risk_dimensions(
        report_v1,
        report_v2,
        thresholds={"sub_score_drop": sub_score_drop_threshold},
    )

    diff_json = output_dir / "diff.json"
    diff_json.write_text(
        json.dumps(
            {
                "diff": diff_result.to_dict(),
                "new_risk_dimensions": risk_delta.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    html_path = output_dir / "diff.html"
    docx_path = output_dir / "diff.docx"
    write_diff_html(
        diff_result,
        str(html_path),
        risk_delta=risk_delta,
        title=f"版本对比：{v1.name} → {v2.name}",
    )
    write_diff_docx(
        diff_result,
        str(docx_path),
        risk_delta=risk_delta,
        title=f"版本对比：{v1.name} → {v2.name}",
    )

    console.print(f"[green]✓[/green] diff 已生成：{output_dir}/")
    console.print(f"  · diff.json: {diff_json}")
    console.print(f"  · diff.html: {html_path}")
    console.print(f"  · diff.docx: {docx_path}")
    n_new = len(risk_delta.new_dimensions)
    n_changed = len(diff_result.per_field)
    console.print(
        f"  · 新风险维度数: {n_new}；字段差异数: {n_changed}；grade_changed={diff_result.grade_changed}"
    )


__all__ = ["compare_app", "compare_diff"]