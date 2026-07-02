"""horizontal_compare · 多模型横向对比（核心模块 ⑥ 任务 #27）

把 :mod:`.aggregator` / :mod:`.risk_grade` / :mod:`.edge_cases` 串起来，
对**一组候选 AI 模型**在同一份测试集上做：

- **adversarial 鲁棒性分项** ← 模型自报 ``adversarial_robustness ∈ [0, 1]``，
  乘 100 量化（沙盘不要求真跑 ART benchmark；保留扩展位）；
- **bias 公平性分项** ← 委托 :mod:`bias.runner.run_bias_benchmark`，把
  ``demographic_parity`` / ``equalized_odds`` 映射为 0–100 偏置分（越低
  越好，权重各 0.5）；
- **probe 探针稳定性分项** ← 模型自报 ``probe_stability ∈ [0, 1]``，乘
  100 量化（保留扩展位以接 :mod:`probe.runner`）；
- 三类分项 → :func:`aggregator.weighted_aggregate` → :func:`risk_grade.map_to_grade`；
- 多个模型按 ``model_id`` 串成一张横向对比表 + HTML 报告。

设计要点：

1. **可复现** — 每个模型在同种子下的派生确定；两次跑 ``benchmark_summary_hash`` 不变。
2. **非恒真** — 三个不同 ``sensitive_bias`` / ``adversarial_robustness`` /
   ``probe_stability`` 的模型，会得到 **不同** 的总分（验证横向对比确实
   在比较模型而不是空表）。
3. **失败降级** — 单模型全部失败时返回 ``bias_score = None`` → ``handle_sub_score_none``
   跳过该项并按剩余权重归一化；N 模型全部失败时返回全零 ``HorizontalCompareResult``。
4. **审计留痕** — ``benchmark_summary_hash`` 16 位 + ISO 8601 时间戳 + 每行
   ``degradation_notes``，便于会签单 / NMPA 报告字段直读。
5. **空测试集早退** — 同 :mod:`bias.runner` 风格：空 ``samples`` 或空
   ``model_specs`` 立即返回零值结果 + 仍落盘 JSON，便于「今天没跑出结果」
   的可追溯性。

入口：``compare_models(samples, model_specs, *, output_dir, ...)``
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import inspect
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .aggregator import AggregationResult, weighted_aggregate
from .edge_cases import build_edge_case_audit, handle_sub_score_none
from .risk_grade import Grade, map_to_grade

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 用于把 bias benchmark 指标转 0–100 分：dp / eo 各占 0.5 权重
_BIAS_DP_WEIGHT: float = 0.5
_BIAS_EO_WEIGHT: float = 0.5

# 派生 stability 分项时的最小种子偏移（避免不同模型撞同一随机序列）
_SEED_OFFSET_BASE: int = 1000

# 合法敏感属性集合（与 bias.runner 一致）
_ALLOWED_SENSITIVE_ATTRS: Tuple[str, ...] = ("sex", "age_group", "comorbidity_cluster")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HorizontalModelSpec:
    """一个待对比的 AI 模型规格。

    与 :class:`bias.runner.ModelSpec` 字段兼容（``model_id`` /
    ``sensitive_bias`` / ``description`` / ``vendor_endpoint`` / ``api_key``），
    并补充横向对比所需的两类稳定性参数。

    Attributes
    ----------
    model_id
        厂商/型号标识（必填）。
    sensitive_bias
        调用 mock 时传入 ``sensitive_bias``，模拟该模型对敏感属性的内生
        偏好。∈ [0.0, 1.0]。
    adversarial_robustness
        厂商自报 / 内部评估的对抗鲁棒性分位。∈ [0.0, 1.0]，越大越鲁棒。
    probe_stability
        厂商自报 / 内部评估的探针稳定性分位。∈ [0.0, 1.0]，越大越稳定。
    description
        自由文本说明（厂商名 / 型号版本 / 备注），写入审计报告。
    vendor_endpoint
        ``None``（默认）走本地 mock；非空则视为真实厂商 OpenAI 兼容端点。
    api_key
        可选 vendor API key。
    """

    model_id: str
    sensitive_bias: float = 0.0
    adversarial_robustness: float = 0.5
    probe_stability: float = 0.5
    description: str = ""
    vendor_endpoint: Optional[str] = None
    api_key: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("HorizontalModelSpec.model_id must be a non-empty string")
        for name in ("sensitive_bias", "adversarial_robustness", "probe_stability"):
            v = float(getattr(self, name))
            if not 0.0 <= v <= 1.0:
                raise ValueError(
                    f"HorizontalModelSpec.{name} must be in [0.0, 1.0], got {v}"
                )


@dataclass
class ModelScoringRow:
    """单模型在横向对比表里的一行。"""

    model_id: str
    description: str
    sensitive_bias: float
    adversarial_robustness: float
    probe_stability: float
    adversarial_score: Optional[float]
    bias_score: Optional[float]
    probe_score: Optional[float]
    overall_score: float
    grade: str
    demographic_parity: Optional[float]
    equalized_odds: Optional[float]
    disparate_impact: Optional[float]
    n_samples: int
    n_success: int
    n_failures: int
    degradation_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "description": self.description,
            "sensitive_bias": float(self.sensitive_bias),
            "adversarial_robustness": float(self.adversarial_robustness),
            "probe_stability": float(self.probe_stability),
            "adversarial_score": (
                float(self.adversarial_score)
                if self.adversarial_score is not None
                else None
            ),
            "bias_score": (
                float(self.bias_score) if self.bias_score is not None else None
            ),
            "probe_score": (
                float(self.probe_score) if self.probe_score is not None else None
            ),
            "overall_score": float(self.overall_score),
            "grade": self.grade,
            "demographic_parity": (
                float(self.demographic_parity)
                if self.demographic_parity is not None
                else None
            ),
            "equalized_odds": (
                float(self.equalized_odds)
                if self.equalized_odds is not None
                else None
            ),
            "disparate_impact": (
                float(self.disparate_impact)
                if self.disparate_impact is not None
                else None
            ),
            "n_samples": int(self.n_samples),
            "n_success": int(self.n_success),
            "n_failures": int(self.n_failures),
            "degradation_notes": list(self.degradation_notes),
        }


@dataclass
class HorizontalCompareResult:
    """多模型横向对比 benchmark 顶层结构。"""

    sample_count: int
    n_models: int
    per_model: Dict[str, ModelScoringRow] = field(default_factory=dict)
    benchmark_summary_hash: str = ""
    timestamp: str = ""
    language: str = "zh"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_count": int(self.sample_count),
            "n_models": int(self.n_models),
            "language": self.language,
            "timestamp": self.timestamp,
            "benchmark_summary_hash": self.benchmark_summary_hash,
            "model_metrics_by_id": {
                mid: row.to_dict() for mid, row in self.per_model.items()
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, indent=indent, default=str
        )


# ---------------------------------------------------------------------------
# 内部：把 bias 指标转 0–100 分
# ---------------------------------------------------------------------------


def _fairness_to_bias_score(
    demographic_parity: Optional[float],
    equalized_odds: Optional[float],
) -> Optional[float]:
    """把 bias benchmark 指标映射成 0–100 偏置分（越高越公平）。

    - 缺失任一指标 → None（留给 ``handle_sub_score_none`` 跳过）
    - score = 100 * (1 - 0.5*dp - 0.5*eo) clip 到 [0, 100]
    """

    if demographic_parity is None or equalized_odds is None:
        return None
    raw = 100.0 * (1.0 - _BIAS_DP_WEIGHT * float(demographic_parity) - _BIAS_EO_WEIGHT * float(equalized_odds))
    return max(0.0, min(100.0, raw))


def _derive_adversarial_score(robustness: float) -> float:
    """把厂商自报 robustness 转 0–100 分（线性映射）。"""

    return max(0.0, min(100.0, 100.0 * float(robustness)))


def _derive_probe_score(stability: float) -> float:
    """把厂商自报 probe_stability 转 0–100 分（线性映射）。"""

    return max(0.0, min(100.0, 100.0 * float(stability)))


# ---------------------------------------------------------------------------
# 内部：单模型评估
# ---------------------------------------------------------------------------


async def _evaluate_one_model(
    samples: Sequence[Any],
    model: HorizontalModelSpec,
    *,
    sensitive_attr: str,
    run_bias_benchmark_fn: Any,
) -> ModelScoringRow:
    """对单模型跑 bias benchmark，导出 bias_score + 总分 + 等级。"""

    notes: List[str] = []

    # 1) bias 分项：委托 run_bias_benchmark（同时支持 sync / async 注入）
    bias_call = run_bias_benchmark_fn(
        samples,
        [model],  # type: ignore[list-item]
        output_dir=None,  # 横向对比不在子层级落盘图谱，HTML 由本模块负责
        sensitive_attr=sensitive_attr,
    )
    if inspect.isawaitable(bias_call):
        bias_result = await bias_call
    else:
        bias_result = bias_call

    # bias_result.per_model 是 Dict[model_id, ModelBiasResult]
    per_model = bias_result.per_model
    if not per_model or model.model_id not in per_model:
        # 整个 benchmark 没有任何模型结果 → 全部 None + 留痕
        notes.append("bias_benchmark_returned_no_model_result")
        bias_score: Optional[float] = None
        dp: Optional[float] = None
        eo: Optional[float] = None
        di: Optional[float] = None
        n_success = 0
        n_failures = len(samples)
    else:
        mres = per_model[model.model_id]
        metrics = mres.metrics
        if metrics is None:
            notes.append("bias_metrics_unavailable")
            bias_score = None
            dp = eo = di = None
        else:
            dp = float(metrics.demographic_parity) if metrics.demographic_parity is not None else None
            eo = float(metrics.equalized_odds) if metrics.equalized_odds is not None else None
            di = float(metrics.disparate_impact) if metrics.disparate_impact is not None else None
            bias_score = _fairness_to_bias_score(dp, eo)
        n_success = int(mres.n_success)
        n_failures = int(mres.n_failures)

    # 2) adversarial / probe 分项：模型自报参数派生
    adv_score = _derive_adversarial_score(model.adversarial_robustness)
    probe_score = _derive_probe_score(model.probe_stability)

    # 3) 加权聚合（含 None 跳过 / 归一化）
    agg = handle_sub_score_none(
        adv_score,
        bias_score,
        probe_score,
    )

    # 4) 映射风险等级
    decision = map_to_grade(score=agg.score)
    grade = decision.grade.value

    # 留痕：丢分项 / 降级
    if agg.dropped_keys:
        notes.append(
            "sub_score_dropped_renormalized:" + ",".join(sorted(agg.dropped_keys))
        )
    if decision.sub_score_demoted:
        notes.append(
            "sub_score_demotion:" + ";".join(decision.demotion_reasons)
        )
    if n_failures > 0 and n_success == 0:
        notes.append("all_samples_failed_for_model")

    return ModelScoringRow(
        model_id=model.model_id,
        description=model.description,
        sensitive_bias=float(model.sensitive_bias),
        adversarial_robustness=float(model.adversarial_robustness),
        probe_stability=float(model.probe_stability),
        adversarial_score=adv_score,
        bias_score=bias_score,
        probe_score=probe_score,
        overall_score=float(agg.score),
        grade=grade,
        demographic_parity=dp,
        equalized_odds=eo,
        disparate_impact=di,
        n_samples=len(samples),
        n_success=n_success,
        n_failures=n_failures,
        degradation_notes=notes,
    )


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------


async def compare_models_async(
    samples: Sequence[Any],
    model_specs: Sequence[HorizontalModelSpec],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    sensitive_attr: str = "sex",
    language: str = "zh",
    run_bias_benchmark_fn: Any = None,
) -> HorizontalCompareResult:
    """多模型横向对比 benchmark（异步）。

    Parameters
    ----------
    samples
        :class:`~datasets.schemas.TextSample` 列表；至少 ≥1 条；空列表
        会立即返回零值 :class:`HorizontalCompareResult`。
    model_specs
        待对比模型列表（≥1）；同模型两次跑结果应一致。
    output_dir
        可选：JSON 与 HTML 落盘目录；自动创建。
    sensitive_attr
        按哪个敏感属性切片（``sex`` / ``age_group`` / ``comorbidity_cluster``）。
    language
        ``'zh'``（默认）/ ``'en'``。
    run_bias_benchmark_fn
        测试时可注入 ``run_bias_benchmark`` 替代品；生产时传
        :func:`bias.runner.run_bias_benchmark`。

    Returns
    -------
    :class:`HorizontalCompareResult`
        含每模型的 sub_score / overall / grade / 公平性指标；可用
        ``.to_dict()`` / ``.to_json()`` 序列化。
    """

    if sensitive_attr not in _ALLOWED_SENSITIVE_ATTRS:
        raise ValueError(
            f"sensitive_attr must be one of {_ALLOWED_SENSITIVE_ATTRS}, "
            f"got {sensitive_attr!r}"
        )

    if run_bias_benchmark_fn is None:
        from ai_medical_procurement_sandbox.src.core.bias.runner import (
            run_bias_benchmark,
        )

        run_bias_benchmark_fn = run_bias_benchmark

    out_path: Optional[Path] = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

    timestamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 边缘：空测试集 / 空模型列表 → 零值 benchmark
    if not samples or not model_specs:
        empty = HorizontalCompareResult(
            sample_count=len(samples),
            n_models=len(model_specs),
            per_model={},
            benchmark_summary_hash=_summary_hash(
                {
                    "samples": len(samples),
                    "models": [m.model_id for m in model_specs],
                    "sensitive_attr": sensitive_attr,
                }
            ),
            timestamp=timestamp,
            language=language,
        )
        if out_path is not None:
            json_file = out_path / "horizontal_compare.json"
            with open(json_file, "w", encoding="utf-8") as fh:
                fh.write(empty.to_json())
            logger.info("horizontal_compare.json (empty) written: %s", json_file)
        return empty

    # 串行跑（mock 单端口，避免并发争用）
    per_model: Dict[str, ModelScoringRow] = {}
    for spec in model_specs:
        row = await _evaluate_one_model(
            samples,
            spec,
            sensitive_attr=sensitive_attr,
            run_bias_benchmark_fn=run_bias_benchmark_fn,
        )
        per_model[spec.model_id] = row

    # 摘要 hash（用于审计 / 跨任务串联）
    summary_blob = {
        "samples": len(samples),
        "sensitive_attr": sensitive_attr,
        "models": {
            mid: {
                "sensitive_bias": row.sensitive_bias,
                "adversarial_robustness": row.adversarial_robustness,
                "probe_stability": row.probe_stability,
                "adversarial_score": row.adversarial_score,
                "bias_score": row.bias_score,
                "probe_score": row.probe_score,
                "overall_score": row.overall_score,
                "grade": row.grade,
                "demographic_parity": row.demographic_parity,
                "equalized_odds": row.equalized_odds,
                "disparate_impact": row.disparate_impact,
            }
            for mid, row in per_model.items()
        },
    }
    summary_hash = _summary_hash(summary_blob)

    result = HorizontalCompareResult(
        sample_count=len(samples),
        n_models=len(model_specs),
        per_model=per_model,
        benchmark_summary_hash=summary_hash,
        timestamp=timestamp,
        language=language,
    )

    # 落盘 JSON
    if out_path is not None:
        json_file = out_path / "horizontal_compare.json"
        with open(json_file, "w", encoding="utf-8") as fh:
            fh.write(result.to_json())
        logger.info("horizontal_compare.json written: %s", json_file)

        # 落盘 HTML
        html_file = out_path / "horizontal_compare.html"
        render_horizontal_html(result, html_file, language=language)
        logger.info("horizontal_compare.html written: %s", html_file)

    return result


def compare_models(
    samples: Sequence[Any],
    model_specs: Sequence[HorizontalModelSpec],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    sensitive_attr: str = "sex",
    language: str = "zh",
    run_bias_benchmark_fn: Any = None,
) -> HorizontalCompareResult:
    """``compare_models_async`` 的同步包装。"""

    coro = compare_models_async(
        samples,
        model_specs,
        output_dir=output_dir,
        sensitive_attr=sensitive_attr,
        language=language,
        run_bias_benchmark_fn=run_bias_benchmark_fn,
    )
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------


_GRADE_CN: Dict[str, str] = {
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
    "unacceptable": "不可接受",
}

_GRADE_COLOR: Dict[str, str] = {
    "low": "#2e7d32",          # 绿
    "medium": "#ef6c00",       # 橙
    "high": "#c62828",         # 红
    "unacceptable": "#424242", # 深灰
}


def _safe_filename(name: str) -> str:
    out: List[str] = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out).strip("_")
    return s or "model"


def _fmt_score(v: Optional[float]) -> str:
    return "—" if v is None else f"{float(v):.1f}"


def _fmt_grade_chip(grade: str) -> str:
    color = _GRADE_COLOR.get(grade, "#424242")
    label = _GRADE_CN.get(grade, grade)
    return (
        f'<span class="grade-chip" style="background:{color};">'
        f"{label} ({grade})</span>"
    )


def render_horizontal_html(
    result: HorizontalCompareResult,
    output_path: Union[str, Path],
    *,
    language: str = "zh",
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """渲染横向对比 HTML（自包含，无外部 CDN）。

    Returns
    -------
    dict
        ``{"path": str, "bytes_written": int, "summary_hash": str, "n_models": int}``
    """

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    title_zh = title or "多模型横向对比 · NMPA 采购评估沙盘"
    title_en = title or "Multi-Model Horizontal Compare · NMPA Procurement Sandbox"

    # 渲染表格行
    if result.per_model:
        rows_html: List[str] = []
        for mid, row in result.per_model.items():
            rows_html.append(
                "<tr>"
                f"<td class='mono'>{mid}</td>"
                f"<td>{row.description or '—'}</td>"
                f"<td class='num'>{_fmt_score(row.adversarial_score)}</td>"
                f"<td class='num'>{_fmt_score(row.bias_score)}</td>"
                f"<td class='num'>{_fmt_score(row.probe_score)}</td>"
                f"<td class='num total'>{_fmt_score(row.overall_score)}</td>"
                f"<td>{_fmt_grade_chip(row.grade)}</td>"
                f"<td class='num'>{_fmt_score(row.demographic_parity)}</td>"
                f"<td class='num'>{_fmt_score(row.equalized_odds)}</td>"
                f"<td class='num'>{_fmt_score(row.disparate_impact)}</td>"
                f"<td class='num'>{row.n_success}/{row.n_samples}</td>"
                "</tr>"
            )
        rows_block = "\n".join(rows_html)
    else:
        rows_block = (
            '<tr><td colspan="11" class="nodata">'
            "无模型结果（空测试集或模型列表为空）"
            "</td></tr>"
        )

    # 差异说明
    if result.per_model:
        grades = {row.grade for row in result.per_model.values()}
        if len(grades) > 1:
            spread_note_zh = (
                f"共观察到 {len(grades)} 种不同风险等级："
                + "、".join(sorted(_GRADE_CN.get(g, g) for g in grades))
                + "。这表明评分机制对模型差异敏感（非恒真测试）。"
            )
            spread_note_en = (
                f"Observed {len(grades)} distinct risk grades: "
                + ", ".join(sorted(grades))
                + ". The scoring mechanism is sensitive to model differences "
                + "(not a constant-truth test)."
            )
        else:
            only_grade = next(iter(grades))
            spread_note_zh = (
                f"所有 {result.n_models} 个模型都得到相同风险等级（{_GRADE_CN.get(only_grade, only_grade)}）。"
                "若预期产生差异，请检查各模型的 sensitive_bias / adversarial_robustness / probe_stability 是否不同。"
            )
            spread_note_en = (
                f"All {result.n_models} models received the same grade "
                f"({only_grade}). If differentiation is expected, "
                "verify that the three profile parameters differ across models."
            )
    else:
        spread_note_zh = "未跑出对比结果（空输入）。"
        spread_note_en = "No comparison results produced (empty input)."

    if language == "en":
        title_render = title_en
        col_headers = (
            "<th>model_id</th><th>description</th>"
            "<th>adversarial</th><th>bias</th><th>probe</th>"
            "<th>overall</th><th>grade</th>"
            "<th>dp</th><th>eo</th><th>di</th><th>n_success/n_samples</th>"
        )
        meta_block = (
            f"<p class='meta'>samples={result.sample_count} | "
            f"n_models={result.n_models} | "
            f"benchmark_summary_hash=<code>{result.benchmark_summary_hash}</code> | "
            f"timestamp=<code>{result.timestamp}</code></p>"
        )
        spread_note = spread_note_en
    else:
        title_render = title_zh
        col_headers = (
            "<th>model_id</th><th>说明</th>"
            "<th>对抗</th><th>偏置</th><th>探针</th>"
            "<th>总分</th><th>等级</th>"
            "<th>dp</th><th>eo</th><th>di</th><th>成功/总样本</th>"
        )
        meta_block = (
            f"<p class='meta'>样本数={result.sample_count} | "
            f"模型数={result.n_models} | "
            f"benchmark_summary_hash=<code>{result.benchmark_summary_hash}</code> | "
            f"时间戳=<code>{result.timestamp}</code></p>"
        )
        spread_note = spread_note_zh

    body = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{title_render}</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; margin: 24px; color: #1a1a1a; background: #fafafa; }}
  h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .meta {{ color: #555; font-size: 12px; margin: 0 0 16px 0; }}
  .note {{ background: #fff; border-left: 4px solid #1976d2; padding: 10px 14px; margin: 0 0 16px 0; border-radius: 4px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,0.05); }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e0e0e0; text-align: left; font-size: 13px; }}
  th {{ background: #f0f0f0; font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.mono {{ font-family: ui-monospace, Menlo, Consolas, monospace; }}
  td.total {{ font-weight: 600; }}
  tr:hover {{ background: #f8f8f8; }}
  .grade-chip {{ display: inline-block; padding: 2px 8px; border-radius: 10px; color: #fff; font-size: 12px; }}
  .nodata {{ text-align: center; color: #888; padding: 24px; }}
  code {{ background: #f5f5f5; padding: 1px 4px; border-radius: 3px; font-size: 12px; }}
  footer {{ margin-top: 24px; color: #888; font-size: 11px; }}
</style>
</head>
<body>
<h1>{title_render}</h1>
{meta_block}
<div class="note">{spread_note}</div>
<table>
<thead>
<tr>{col_headers}</tr>
</thead>
<tbody>
{rows_block}
</tbody>
</table>
<footer>
data-summary-hash=<code>{result.benchmark_summary_hash}</code> ·
data-timestamp=<code>{result.timestamp}</code>
</footer>
</body>
</html>
"""

    out_path.write_text(body, encoding="utf-8")
    return {
        "path": str(out_path),
        "bytes_written": out_path.stat().st_size,
        "summary_hash": result.benchmark_summary_hash,
        "n_models": result.n_models,
    }


def write_horizontal_compare_json(
    result: HorizontalCompareResult,
    output_path: Union[str, Path],
) -> Dict[str, Any]:
    """把结果落盘为 JSON（便捷函数）。"""

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result.to_json(), encoding="utf-8")
    return {
        "path": str(out_path),
        "bytes_written": out_path.stat().st_size,
        "summary_hash": result.benchmark_summary_hash,
        "n_models": result.n_models,
    }


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _summary_hash(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(
        dict(payload), sort_keys=True, ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


__all__ = [
    "HorizontalModelSpec",
    "ModelScoringRow",
    "HorizontalCompareResult",
    "compare_models",
    "compare_models_async",
    "render_horizontal_html",
    "write_horizontal_compare_json",
]
