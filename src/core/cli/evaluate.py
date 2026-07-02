"""cli.evaluate · 跑三类基准 + 输出评分 + JSON 落盘

设计要点：

1. **CLI-friendly 默认值** — ``--samples 30 --modality text``，避免在
   没有 vendor endpoint 时连 5 分钟都跑不完。
2. **结果落盘 + 控制台摘要** — 同时输出 ``scoring_output.json``（供
   ``report`` 子命令消费）+ 风险等级 + 三类分项到 stdout。
3. **mock 模式 fallback** — ``--use-mock-ai`` 强制走本地 mock（端口
   9000），便于 demo / CI。
4. **不阻塞** — 评测失败时记录 ``runner_errors`` 仍写入 JSON，不让 CI
   因单个 runner 失败全盘失败。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ..adversarial.runner import run_adversarial_benchmark
from ..bias.runner import ModelSpec, run_bias_benchmark
from ..datasets import unified_loader
from ..probe.runner import run_probe_benchmark
from ..scoring.pipeline import (
    ScoringOutput,
    run_full_scoring,
    write_scoring_output_json,
)

logger = logging.getLogger(__name__)
console = Console(stderr=False)

evaluate_app = typer.Typer(
    name="evaluate",
    help="跑三类基准 + 输出评分 + JSON 落盘",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _print_summary(output: ScoringOutput, model_id: str) -> None:
    """用 rich 把评分摘要打印到 stdout（与 PDF 报告区分）。"""
    grade_color = {
        "low": "green",
        "medium": "yellow",
        "high": "red",
        "unacceptable": "bold red",
    }.get(output.grade, "white")
    console.print(
        f"[bold]模型 {model_id}[/bold] → "
        f"score=[bold]{output.score:.2f}[/bold] "
        f"grade=[{grade_color}]{output.grade}[/{grade_color}]"
    )
    table = Table(title="三类分项", show_lines=False)
    table.add_column("维度", style="cyan")
    table.add_column("分值", justify="right")
    table.add_column("权重", justify="right")
    for k, v in output.sub_scores.items():
        score_str = f"{v:.2f}" if v is not None else "[dim]n/a[/dim]"
        w = output.weights.get(k, 0.0)
        table.add_row(k, score_str, f"{w:.2f}")
    console.print(table)
    if output.degradation_notes:
        console.print("[dim]降级说明：[/dim]")
        for note in output.degradation_notes:
            console.print(f"  · {note}")


@evaluate_app.command("run")
def evaluate_run(
    vendor_id: str = typer.Option(
        "mock-vendor-A",
        "--vendor",
        "-v",
        help="候选模型标识（写入评分输出 + 审计 trail）",
    ),
    samples_n: int = typer.Option(
        30,
        "--samples",
        "-n",
        help="测试样本数（≤0 时按 modality 默认）",
    ),
    modality: str = typer.Option(
        "text",
        "--modality",
        "-m",
        help="模态：text / imaging / timeseries",
    ),
    sensitive_attr: str = typer.Option(
        "sex",
        "--sensitive",
        "-s",
        help="偏见切片敏感属性：sex / age_group / comorbidity_cluster",
    ),
    output: Path = typer.Option(
        Path("./scoring_output.json"),
        "--output",
        "-o",
        help="ScoringOutput JSON 落盘路径",
    ),
    use_mock_ai: bool = typer.Option(
        True,
        "--use-mock-ai/--use-vendor-ai",
        help="强制走本地 mock（默认 True）",
    ),
    seed: int = typer.Option(42, "--seed", help="随机种子（可复现）"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="仅输出 JSON（不打印摘要）"),
) -> None:
    """跑三类基准（对抗扰动 / 偏见切片 / 输入探针）+ 评分 + JSON 落盘。"""
    # 0) 加载测试集
    ds = unified_loader(modality=modality, n=samples_n if samples_n > 0 else 30)
    samples = ds.samples
    console.print(
        f"[dim]已加载 {len(samples)} 条 {modality} 样本（脱敏合成）[/dim]"
    )

    # 1) 构造 ModelSpec
    model_spec = ModelSpec(
        model_id=vendor_id,
        sensitive_bias=0.0,
        description=f"{vendor_id} | cli-evaluate | seed={seed}",
        vendor_endpoint=None if use_mock_ai else "https://vendor.example.com/v1/chat/completions",
        api_key=None,
    )

    # 2) 跑端到端评分（异步）
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scoring_output: ScoringOutput = run_full_scoring(
        samples=list(samples),
        model_spec=model_spec,
        modality=modality,
        sensitive_attr=sensitive_attr,
        seed=seed,
    )

    # 3) 落盘
    write_scoring_output_json(scoring_output, output_path)

    # 4) 控制台摘要
    if not quiet:
        _print_summary(scoring_output, vendor_id)
    console.print(f"[green]✓[/green] 评分已落盘：{output_path}")
    console.print(f"  score={scoring_output.score:.2f} grade={scoring_output.grade}")
    console.print(f"  benchmark_summary_hash={scoring_output.benchmark_summary_hash}")


# 兼容旧调用：``ai-sandbox evaluate --vendor X`` 也走同一函数
@evaluate_app.callback(invoke_without_command=True)
def _evaluate_default(
    ctx: typer.Context,
    vendor_id: str = typer.Option("mock-vendor-A", "--vendor", "-v"),
    samples_n: int = typer.Option(30, "--samples", "-n"),
    modality: str = typer.Option("text", "--modality", "-m"),
    sensitive_attr: str = typer.Option("sex", "--sensitive", "-s"),
    output: Path = typer.Option(Path("./scoring_output.json"), "--output", "-o"),
    use_mock_ai: bool = typer.Option(True, "--use-mock-ai/--use-vendor-ai"),
    seed: int = typer.Option(42, "--seed"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """无子命令时直接跑评估（与 ``evaluate run`` 等价）。"""
    if ctx.invoked_subcommand is not None:
        return
    evaluate_run(
        vendor_id=vendor_id,
        samples_n=samples_n,
        modality=modality,
        sensitive_attr=sensitive_attr,
        output=output,
        use_mock_ai=use_mock_ai,
        seed=seed,
        quiet=quiet,
    )


__all__ = ["evaluate_app", "evaluate_run"]