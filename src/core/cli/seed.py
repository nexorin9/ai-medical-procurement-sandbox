"""cli.seed · 生成脱敏样例测试集到本地

设计要点：

1. **三模态** — text / imaging / timeseries，与 datasets 工厂一致。
2. **no-real-PII 自检** — 生成后跑 :func:`pii_checker.check_no_pii`，
   命中真实身份证 / 手机号 / 姓名占位则报错退出（exit code 2）。
3. **JSON 落盘** — 默认 ``./samples/<modality>_<n>.json``，结构与
   ``evaluate run`` 输入一致。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..datasets import unified_loader
from ..datasets.pii_checker import check_no_pii

logger = logging.getLogger(__name__)
console = Console(stderr=False)

seed_app = typer.Typer(
    name="seed",
    help="生成脱敏样例测试集到本地",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _serialize_sample(sample: object) -> dict:
    """把 dataclass sample 转 JSON-friendly dict（与 ``evaluate run`` 兼容）。"""
    if hasattr(sample, "__dict__"):
        d = dict(sample.__dict__)
    elif isinstance(sample, dict):
        d = dict(sample)
    else:
        d = {"raw": str(sample)}
    # ndarray → list（与 unified_loader 输出兼容）
    import numpy as _np
    from enum import Enum as _Enum

    for k, v in list(d.items()):
        if isinstance(v, _np.ndarray):
            d[k] = v.tolist()
        elif isinstance(v, _Enum):
            d[k] = v.value
        elif hasattr(v, "__class__") and not isinstance(v, (str, int, float, bool, list, dict, type(None))):
            # SensitiveAttr 等自定义类 → 尝试 str(value)
            try:
                import json as _json
                _json.dumps(v)
                d[k] = v  # 已可序列化
            except TypeError:
                d[k] = str(v)
    return d


@seed_app.command("generate")
def seed_generate(
    modality: str = typer.Option("text", "--modality", "-m", help="text / imaging / timeseries"),
    n: int = typer.Option(100, "--samples", "-n", help="样本数"),
    output: Path = typer.Option(
        Path("./samples/seed_text_100.json"),
        "--output",
        "-o",
        help="落盘路径（默认 ./samples/seed_<modality>_<n>.json）",
    ),
    sensitive_attr: str = typer.Option(
        "sex",
        "--sensitive",
        "-s",
        help="敏感属性分布（影响合成）",
    ),
    seed: int = typer.Option(42, "--seed", help="随机种子"),
    pii_check: bool = typer.Option(
        True, "--pii-check/--no-pii-check", help="生成后跑 no-real-PII 自检"
    ),
) -> None:
    """生成脱敏样例测试集（text / imaging / timeseries）到本地 JSON。"""
    ds = unified_loader(modality=modality, n=n, sensitive_dist={sensitive_attr: ["m", "f"]})
    samples = list(ds.samples)
    payload = {
        "modality": modality,
        "n_samples": len(samples),
        "seed": seed,
        "sensitive_attr": sensitive_attr,
        "samples": [_serialize_sample(s) for s in samples],
    }
    if pii_check:
        # 仅 text 模态跑 no-real-PII 自检
        if modality == "text":
            for s in samples:
                text = getattr(s, "text", None)
                if text and not check_no_pii(text):
                    console.print(
                        f"[red]✗[/red] no-real-PII 自检失败（疑似真实标识）：{text[:60]!r}..."
                    )
                    raise typer.Exit(code=2)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(f"[green]✓[/green] 已生成 {len(samples)} 条 {modality} 样本：{output}")
    if pii_check and modality == "text":
        console.print("  · no-real-PII 自检通过")


__all__ = ["seed_app", "seed_generate"]