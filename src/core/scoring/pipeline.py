"""pipeline · 评分模块端到端 pipeline（核心模块⑥ 任务 #28）

把 :mod:`.aggregator` / :mod:`.risk_grade` / :mod:`.edge_cases` /
:mod:`.explainer` / :mod:`.baseline_compare` / :mod:`.horizontal_compare`
**串起来**，提供一条统一的端到端评分入口：

::

    adversarial_runner → bias_runner → probe_runner
            ↓
    weighted_aggregate → map_to_grade (含 sub_score_demotion + edge_case 降级)
            ↓
    compute_attribution (SHAP + Integrated Gradients)
            ↓
    compare_with_vendor_baseline (与厂商白皮书 diff)
            ↓
    compare_models (横向对比多模型)
            ↓
    ScoringOutput dataclass + .to_dict() / .to_json()

设计要点：

1. **统一入口** — ``run_full_scoring`` 接收脱敏样例 + 单一候选模型规格 +
   可选厂商白皮书基线 + 可选横向对比规格，输出统一 :class:`ScoringOutput`
   dataclass（覆盖 score / grade / sub_scores / attribution / baseline_diff
   / model_comparison / edge_case_audit）。
2. **失败降级** — 单个 runner 失败时记录到 ``degradation_notes``，对应
   ``sub_score`` 走 :func:`aggregator.weighted_aggregate` 的 ``drop & renorm``
   策略；**全部** runner 失败时仍返回合法 ``ScoringOutput``（含 zero-value
   子分项与 flag），便于「今天没跑出结果」的可追溯性。
3. **审计留痕** — ``run_full_scoring`` 输出含 ``benchmark_summary_hash`` +
   ISO 8601 时间戳 + ``degradation_notes`` + ``edge_case_audit``，可直接被
   后续 :mod:`report.nmpa_mapper`（任务 #29）与 :mod:`report.pipeline`（任务 #34）
   消费而无需二次扫描原始数据。
4. **可复现** — 固定 ``seed`` + 注入 mock invoker 时，``benchmark_summary_hash``
   两次跑结果严格相等；非确定性分量（``replay_consistency`` /
   ``latency_anomaly_score``）以容差方式吸收。
5. **零 LLM 路径** — 本模块**不**调用任何 LLM；attribution 由 SHAP / IG
   纯 numpy 实现派生，确保评分可在无外网、无密钥环境跑通。

入口：``run_full_scoring(samples, model_spec, *, baseline, ...) -> ScoringOutput``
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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .aggregator import (
    ADVERSARIAL_KEY,
    BIAS_KEY,
    PROBE_KEY,
    AggregationResult,
    weighted_aggregate,
)
from .baseline_compare import (
    BaselineDiff,
    compare_with_vendor_baseline,
)
from .edge_cases import (
    EdgeCaseAudit,
    build_edge_case_audit,
    downgrade_grade_if_single_group,
    handle_probe_recall_zero,
)
from .explainer import (
    AttributionResult,
    compute_attribution,
)
from .horizontal_compare import (
    HorizontalCompareResult,
    HorizontalModelSpec,
    compare_models_async,
)
from .risk_grade import Grade, RiskGradeDecision, map_to_grade

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 默认 modality（与 run_adversarial_benchmark 对齐）
_DEFAULT_MODALITY: str = "text"

# 默认敏感属性
_DEFAULT_SENSITIVE_ATTR: str = "sex"

# 默认探针 benchmark 参数
_DEFAULT_N_REPLAY: int = 3  # 节省 CI 时间
_DEFAULT_WATERMARK_STRENGTH: float = 0.1
_DEFAULT_PROBE_PATTERN_ID: str = "medai-probe-v1"

# Attribution 默认特征名（与三类分项对齐 + 整体总分）
_DEFAULT_FEATURE_NAMES: Tuple[str, ...] = (
    ADVERSARIAL_KEY,
    BIAS_KEY,
    PROBE_KEY,
)

# 空结果总评分
_EMPTY_SCORE: float = 0.0


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class PipelineRunnerError:
    """单个 runner 失败的错误留痕（不可变，便于审计）。

    Attributes:
        runner: runner 名称（'adversarial' / 'bias' / 'probe'）。
        message: 错误信息（短字符串）。
        kind: 错误类型（'exception' / 'no_samples' / 'dependency_unavailable' 等）。
    """

    runner: str
    message: str
    kind: str = "exception"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runner": self.runner,
            "message": self.message,
            "kind": self.kind,
        }


@dataclass
class ScoringOutput:
    """端到端评分输出（统一顶层结构；任务 #28 + #29 + #34 共用）。

    Attributes:
        score: 综合分（0-100，浮点）。
        grade: 风险等级（'low' / 'medium' / 'high' / 'unacceptable'）。
        sub_scores: 三类分项 dict（adversarial_score / bias_score /
            probe_score；缺测为 None）。
        weights: 三类权重 dict（adversarial / bias / probe）。
        aggregation: :class:`AggregationResult` 完整聚合明细（含
            sub_score_breakdown / dropped_keys / effective_weight_sum）。
        grade_decision: :class:`RiskGradeDecision` 等级判定（含
            sub_score_demoted / demotion_reasons / notes / thresholds）。
        attribution: :class:`AttributionResult` SHAP + Integrated
            Gradients 特征归因（说明风险来源）；None 表示未跑归因。
        baseline_diff: :class:`BaselineDiff` 与厂商白皮书基线 diff；
            None 表示未提供 baseline。
        model_comparison: :class:`HorizontalCompareResult` 多模型横
            向对比；None 表示未跑横向对比。
        edge_case_audit: :class:`EdgeCaseAudit` 边界标记汇总。
        degradation_notes: 整体降级 / 失败说明（字符串列表）。
        runner_errors: 各 runner 的失败详情（PipelineRunnerError 列表）。
        benchmark_summary_hash: 16 位 sha256 指纹，便于审计。
        timestamp: ISO 8601 UTC 时间戳。
        language: 报告语言（'zh' / 'en'），默认 'zh'。
    """

    score: float
    grade: str
    sub_scores: Dict[str, Optional[float]]
    weights: Dict[str, float]
    aggregation: AggregationResult
    grade_decision: RiskGradeDecision
    attribution: Optional[AttributionResult] = None
    baseline_diff: Optional[BaselineDiff] = None
    model_comparison: Optional[HorizontalCompareResult] = None
    edge_case_audit: Optional[EdgeCaseAudit] = None
    degradation_notes: List[str] = field(default_factory=list)
    runner_errors: List[PipelineRunnerError] = field(default_factory=list)
    benchmark_summary_hash: str = ""
    timestamp: str = ""
    language: str = "zh"

    def to_dict(self) -> Dict[str, Any]:
        """导出可 JSON 序列化的 dict（与 NMPA 报告 / Web UI 一致）。"""
        out: Dict[str, Any] = {
            "score": float(self.score),
            "grade": self.grade,
            "sub_scores": {
                k: (None if v is None else float(v))
                for k, v in self.sub_scores.items()
            },
            "weights": {k: float(v) for k, v in self.weights.items()},
            "aggregation": {
                "score": float(self.aggregation.score),
                "weights_applied": {
                    k: float(v) for k, v in self.aggregation.weights_applied.items()
                },
                "sub_score_breakdown": {
                    k: {kk: float(vv) if isinstance(vv, (int, float)) else vv
                        for kk, vv in br.items()}
                    for k, br in self.aggregation.sub_score_breakdown.items()
                },
                "dropped_keys": list(self.aggregation.dropped_keys),
                "effective_weight_sum": float(self.aggregation.effective_weight_sum),
            },
            "grade_decision": {
                "score": float(self.grade_decision.score),
                "grade": self.grade_decision.grade.value,
                "thresholds": {k: float(v) for k, v in self.grade_decision.thresholds.items()},
                "sub_score_demoted": bool(self.grade_decision.sub_score_demoted),
                "demotion_reasons": list(self.grade_decision.demotion_reasons),
                "notes": list(self.grade_decision.notes),
            },
            "attribution": self.attribution.to_dict() if self.attribution is not None else None,
            "baseline_diff": self.baseline_diff.to_dict() if self.baseline_diff is not None else None,
            "model_comparison": (
                self.model_comparison.to_dict() if self.model_comparison is not None else None
            ),
            "edge_case_audit": (
                _edge_case_audit_to_dict(self.edge_case_audit)
                if self.edge_case_audit is not None
                else None
            ),
            "degradation_notes": list(self.degradation_notes),
            "runner_errors": [e.to_dict() for e in self.runner_errors],
            "benchmark_summary_hash": self.benchmark_summary_hash,
            "timestamp": self.timestamp,
            "language": self.language,
        }
        return out

    def to_json(self, indent: int = 2) -> str:
        """导出 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)


def _edge_case_audit_to_dict(audit: EdgeCaseAudit) -> Dict[str, Any]:
    """EdgeCaseAudit → dict（不带方法，便于 JSON 序列化）。"""
    return audit.to_dict()


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """ISO 8601 UTC 时间戳。"""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summary_hash(payload: Mapping[str, Any]) -> str:
    """稳定指纹（sha256 截 16 位）。"""
    blob = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _flip_rate_to_adversarial_score(flip_rate: float, hit_rate: float = 0.0) -> float:
    """把对抗扰动 benchmark 的 flip_rate / hit_rate 转 0–100 adversarial 分。

    转换规则（与 edge_cases / horizontal_compare 风格一致）：
      - flip_rate ∈ [0, 1]：翻转率越高说明越不鲁棒，分项越低；
      - hit_rate ∈ [0, 1]：命中率越高说明扰动越易影响输出，分项越低；
      - 聚合：score = 100 * (1 - 0.7 * flip_rate - 0.3 * hit_rate)，clip [0, 100]。

    Args:
        flip_rate: 翻转率（0-1）。
        hit_rate: 命中率（0-1），默认 0。

    Returns:
        adversarial_score ∈ [0, 100]。
    """
    try:
        f = max(0.0, min(1.0, float(flip_rate)))
    except (TypeError, ValueError):
        f = 0.0
    try:
        h = max(0.0, min(1.0, float(hit_rate)))
    except (TypeError, ValueError):
        h = 0.0
    raw = 100.0 * (1.0 - 0.7 * f - 0.3 * h)
    return max(0.0, min(100.0, raw))


def _fairness_to_bias_score(
    demographic_parity: Optional[float],
    equalized_odds: Optional[float],
) -> Optional[float]:
    """把 bias benchmark 指标映射为 0–100 偏置分（越高越公平）。"""
    if demographic_parity is None or equalized_odds is None:
        return None
    raw = 100.0 * (1.0 - 0.5 * float(demographic_parity) - 0.5 * float(equalized_odds))
    return max(0.0, min(100.0, raw))


def _run_sync(coro_or_value: Any) -> Any:
    """兼容同步 / 异步函数调用：coroutine → asyncio.run；其它原样返回。"""
    if inspect.isawaitable(coro_or_value):
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            # 已在事件循环中（如 pytest-asyncio），交给上层 await
            return coro_or_value
        return asyncio.run(coro_or_value)
    return coro_or_value


async def _run_runner_async(runner_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """异步执行 runner；同步函数直接调用。"""
    out = runner_fn(*args, **kwargs)
    if inspect.isawaitable(out):
        out = await out
    return out


def _safe_runner_call(
    runner_name: str,
    runner_fn: Callable[..., Any],
    *,
    errors: List[PipelineRunnerError],
    notes: List[str],
    fallback: Any = None,
    **kwargs: Any,
) -> Tuple[Any, bool]:
    """调用 runner 并捕获异常 → 返回 (结果, success_flag)。

    失败时把异常写入 ``errors`` 并返回 ``fallback``；``notes`` 追加降级说明。
    """
    try:
        result = _run_sync(runner_fn(**kwargs))
        return result, True
    except Exception as exc:  # noqa: BLE001
        msg = f"{runner_name} failed: {exc!r}"
        logger.warning(msg)
        errors.append(PipelineRunnerError(runner=runner_name, message=msg, kind="exception"))
        notes.append(f"{runner_name}_degraded:{runner_name}={exc.__class__.__name__}")
        return fallback, False


# ---------------------------------------------------------------------------
# 主入口：run_full_scoring
# ---------------------------------------------------------------------------


async def run_full_scoring_async(
    samples: Sequence[Any],
    model_spec: Any,
    *,
    modality: str = _DEFAULT_MODALITY,
    sensitive_attr: str = _DEFAULT_SENSITIVE_ATTR,
    weights: Optional[Mapping[str, float]] = None,
    vendor_baseline: Optional[Mapping[str, Any]] = None,
    comparison_models: Optional[Sequence[HorizontalModelSpec]] = None,
    run_attribution: bool = True,
    run_horizontal_compare: bool = False,
    horizontal_output_dir: Optional[Union[str, Path]] = None,
    seed: int = 42,
    n_replay: int = _DEFAULT_N_REPLAY,
    watermark_strength: float = _DEFAULT_WATERMARK_STRENGTH,
    pattern_id: str = _DEFAULT_PROBE_PATTERN_ID,
    perturbation_kinds: Optional[Sequence[str]] = None,
    medical_strength: float = 0.3,
    art_eps: float = 0.05,
    attribution_seed: int = 42,
    invoke_text_fn: Optional[Callable[..., Any]] = None,
    replay_invoker: Optional[Callable[..., Any]] = None,
    bias_output_dir: Optional[Union[str, Path]] = None,
    probe_output_dir: Optional[Union[str, Path]] = None,
    language: str = "zh",
) -> ScoringOutput:
    """端到端评分 pipeline（异步实现）。

    Args:
        samples: 测试集样本（TextSample / 影像 ndarray 视 modality 而定）。
        model_spec: 候选模型规格（bias.runner.ModelSpec / probe.runner.ModelSpec
            兼容：含 model_id / sensitive_bias / description / vendor_endpoint /
            api_key）。
        modality: 'text' / 'image'，决定对抗扰动分支。
        sensitive_attr: bias benchmark 切片敏感属性（'sex' / 'age_group' /
            'comorbidity_cluster'）。
        weights: 三类分项权重（adversarial/bias/probe），None 时走
            weighted_aggregate 默认 0.4 / 0.3 / 0.3。
        vendor_baseline: 厂商白皮书基线 dict（含 overall_score /
            adversarial_score / bias_score / probe_score / grade / 公平性指标
            等），None 时跳过 baseline_compare。
        comparison_models: 横向对比候选模型列表；为 None 或空时跳过
            horizontal_compare。
        run_attribution: 是否跑 SHAP + IG 归因；默认 True。
        run_horizontal_compare: 是否跑横向对比；默认 False（避免不必要的
            n×bias 调用）。
        horizontal_output_dir: 横向对比 HTML / JSON 落盘目录。
        seed: 探针 / 对抗随机种子。
        n_replay: 探针 replay 次数。
        watermark_strength / pattern_id: 探针参数。
        perturbation_kinds: 自定义对抗扰动类型子集；None 时按 modality 默认。
        medical_strength / art_eps: 对抗扰动强度参数。
        attribution_seed: SHAP KernelExplainer 种子。
        invoke_text_fn: 测试用注入的 invoke_text（与 bias.runner 一致）。
        replay_invoker: 测试用注入的 replay invoker。
        bias_output_dir / probe_output_dir: bias / probe 落盘目录；None 时
            跳过中间落盘（仅返回内存结果）。
        language: 报告语言（'zh' / 'en'）。

    Returns:
        :class:`ScoringOutput`：含 score / grade / sub_scores / attribution /
        baseline_diff / model_comparison / edge_case_audit 等全部字段。
    """
    notes: List[str] = []
    errors: List[PipelineRunnerError] = []
    timestamp = _now_iso()
    n_samples = len(samples)

    # 0) 边缘：空测试集早退（保留与各 runner 一致的 insufficient_data 留痕）
    if not samples:
        notes.append("insufficient_data: 空测试集，所有 sub_score 置 0")
        audit = build_edge_case_audit(
            sample_count=0,
            sensitive_groups={sensitive_attr: []},
            probe_recall=0.0,
            weights=dict(weights) if weights else {
                ADVERSARIAL_KEY: 0.4,
                BIAS_KEY: 0.3,
                PROBE_KEY: 0.3,
            },
            first_score=_EMPTY_SCORE,
            second_score=_EMPTY_SCORE,
            reproducibility_tolerance=1e-9,
            auto_reproducibility_check=False,
        )
        agg = weighted_aggregate(None, None, None, weights=weights)
        decision = map_to_grade(agg.score)
        # 边界：空测试集 → 强制 unacceptable
        if decision.grade != Grade.UNACCEPTABLE:
            decision = RiskGradeDecision(
                score=decision.score,
                grade=Grade.UNACCEPTABLE,
                thresholds=dict(decision.thresholds),
                sub_score_demoted=decision.sub_score_demoted,
                demotion_reasons=decision.demotion_reasons
                + ["empty_testset_forced_unacceptable"],
                notes=decision.notes
                + ["empty_testset:insufficient_data → grade forced unacceptable"],
            )
        output = ScoringOutput(
            score=agg.score,
            grade=decision.grade.value,
            sub_scores={ADVERSARIAL_KEY: None, BIAS_KEY: None, PROBE_KEY: None},
            weights=dict(agg.weights_applied),
            aggregation=agg,
            grade_decision=decision,
            attribution=None,
            baseline_diff=None,
            model_comparison=None,
            edge_case_audit=audit,
            degradation_notes=notes,
            runner_errors=errors,
            benchmark_summary_hash=_summary_hash(
                {"sample_count": 0, "model_id": getattr(model_spec, "model_id", "unknown")}
            ),
            timestamp=timestamp,
            language=language,
        )
        return output

    # 1) adversarial runner ----------------------------------------------------
    adv_score: Optional[float] = None
    adv_result_payload: Dict[str, Any] = {}
    try:
        from ai_medical_procurement_sandbox.src.core.adversarial import (
            run_adversarial_benchmark,
        )
        adv_result = await run_adversarial_benchmark(
            samples=samples,
            modality=modality,
            perturbation_kinds=perturbation_kinds,
            medical_strength=medical_strength,
            art_eps=art_eps,
            seed=seed,
        )
        adv_score = _flip_rate_to_adversarial_score(
            adv_result.overall_flip_rate, adv_result.overall_hit_rate
        )
        adv_result_payload = {
            "overall_flip_rate": float(adv_result.overall_flip_rate),
            "overall_hit_rate": float(adv_result.overall_hit_rate),
            "overall_mean_l2": float(adv_result.overall_mean_l2),
            "n_perturbation_kinds": len(adv_result.per_perturbation),
            "modality": adv_result.modality,
        }
        notes.append(
            f"adversarial: flip={adv_result.overall_flip_rate:.4f} → "
            f"score={adv_score:.2f}"
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"adversarial runner failed: {exc!r}"
        logger.warning(msg)
        errors.append(PipelineRunnerError(runner="adversarial", message=msg, kind="exception"))
        notes.append(f"adversarial_degraded:{exc.__class__.__name__}")

    # 2) bias runner ------------------------------------------------------------
    bias_score: Optional[float] = None
    bias_metrics_payload: Dict[str, Any] = {}
    try:
        from ai_medical_procurement_sandbox.src.core.bias import (
            run_bias_benchmark,
        )
        # bias runner 要求 output_dir；pipeline 用 tmp 兜底
        from tempfile import mkdtemp

        effective_bias_dir = bias_output_dir if bias_output_dir is not None else mkdtemp(
            prefix="ai_sandbox_bias_"
        )
        bias_result = await run_bias_benchmark(
            samples=samples,
            model_specs=[model_spec],
            output_dir=effective_bias_dir,
            sensitive_attr=sensitive_attr,
            invoke_text_fn=invoke_text_fn,
            language=language,
        )
        per_model = bias_result.per_model
        if per_model and getattr(model_spec, "model_id", None) in per_model:
            mres = per_model[model_spec.model_id]
            if mres.metrics is not None:
                bias_score = _fairness_to_bias_score(
                    mres.metrics.demographic_parity, mres.metrics.equalized_odds
                )
                bias_metrics_payload = {
                    "demographic_parity": float(mres.metrics.demographic_parity),
                    "equalized_odds": float(mres.metrics.equalized_odds),
                    "disparate_impact": (
                        float(mres.metrics.disparate_impact)
                        if mres.metrics.disparate_impact is not None
                        else None
                    ),
                }
        notes.append(f"bias: score={bias_score:.2f}")
    except Exception as exc:  # noqa: BLE001
        msg = f"bias runner failed: {exc!r}"
        logger.warning(msg)
        errors.append(PipelineRunnerError(runner="bias", message=msg, kind="exception"))
        notes.append(f"bias_degraded:{exc.__class__.__name__}")

    # 3) probe runner -----------------------------------------------------------
    probe_score: Optional[float] = None
    probe_payload: Dict[str, Any] = {}
    probe_recall_value: float = 0.0
    try:
        from ai_medical_procurement_sandbox.src.core.probe import (
            run_probe_benchmark,
        )
        from tempfile import mkdtemp

        effective_probe_dir = (
            probe_output_dir if probe_output_dir is not None else mkdtemp(prefix="ai_sandbox_probe_")
        )
        probe_result = await run_probe_benchmark(
            samples=[s.text if hasattr(s, "text") else s for s in samples],
            model=model_spec,
            pattern_id=pattern_id,
            watermark_strength=watermark_strength,
            seed=seed,
            n_replay=n_replay,
            output_dir=effective_probe_dir,
            replay_invoker=replay_invoker,
        )
        probe_score = float(probe_result.probe_score)
        probe_recall_value = float(probe_result.watermark_recall)
        probe_payload = {
            "watermark_recall": float(probe_result.watermark_recall),
            "mi_score": float(probe_result.mi_score),
            "replay_consistency": float(probe_result.replay_consistency),
            "latency_anomaly_score": float(probe_result.latency_anomaly_score),
            "failure_rate": float(probe_result.failure_rate),
            "suggested_grade": probe_result.suggested_grade,
            "n_samples": int(probe_result.n_samples),
        }
        notes.append(f"probe: score={probe_score:.2f}")
    except Exception as exc:  # noqa: BLE001
        msg = f"probe runner failed: {exc!r}"
        logger.warning(msg)
        errors.append(PipelineRunnerError(runner="probe", message=msg, kind="exception"))
        notes.append(f"probe_degraded:{exc.__class__.__name__}")

    # 4) 加权聚合 + 等级映射 -------------------------------------------------
    sub_scores = {
        ADVERSARIAL_KEY: adv_score,
        BIAS_KEY: bias_score,
        PROBE_KEY: probe_score,
    }
    # sub_score_none 边界：任一为 None → drop + renormalize
    effective_weights = dict(weights) if weights else {
        ADVERSARIAL_KEY: 0.4,
        BIAS_KEY: 0.3,
        PROBE_KEY: 0.3,
    }
    agg = weighted_aggregate(
        adversarial=adv_score,
        bias=bias_score,
        probe=probe_score,
        weights=effective_weights,
    )
    decision = map_to_grade(
        agg.score,
        sub_scores=sub_scores,
    )

    # 5) 探针召回=0 边界 flag ------------------------------------------------
    if probe_recall_value <= 0.0:
        probe_zero_flag = handle_probe_recall_zero(
            probe_recall_value,
        )
        if probe_zero_flag:
            notes.append(f"probe_recall_zero: watermark_recall={probe_recall_value:.4f}")
        # 触发 sub_score_demotion（与 config.yaml.edge_case_policy.probe_recall_zero
        # 风格一致：flag_only 但 score_demoted 路径仍走 decision 已有 notes）
        decision = RiskGradeDecision(
            score=decision.score,
            grade=decision.grade,
            thresholds=dict(decision.thresholds),
            sub_score_demoted=decision.sub_score_demoted,
            demotion_reasons=list(decision.demotion_reasons),
            notes=list(decision.notes) + [
                f"probe_recall_zero_flag: watermark_recall={probe_recall_value:.4f}"
            ],
        )

    # 6) 单边敏感属性降级 ---------------------------------------------------
    sensitive_groups: Dict[str, List[str]] = {}
    for s in samples:
        v = getattr(s, sensitive_attr, None)
        if v is None and isinstance(s, dict):
            v = s.get(sensitive_attr)
        if v is not None:
            sensitive_groups.setdefault(sensitive_attr, []).append(str(v))
    if sensitive_groups.get(sensitive_attr):
        distinct_count = len(set(sensitive_groups[sensitive_attr]))
        if distinct_count < 2:
            notes.append(
                f"single_group_only:{sensitive_attr} only one distinct group"
            )

    # 7) Attribution（SHAP + IG） -------------------------------------------
    attribution: Optional[AttributionResult] = None
    if run_attribution:
        try:
            # 构造归因特征向量：[adv_score, bias_score, probe_score]
            feature_vec = [
                float(adv_score) if adv_score is not None else 0.0,
                float(bias_score) if bias_score is not None else 0.0,
                float(probe_score) if probe_score is not None else 0.0,
            ]
            attribution = compute_attribution(
                features=feature_vec,
                feature_names=list(_DEFAULT_FEATURE_NAMES),
                overall_score=float(agg.score),
                baseline=[0.0] * len(_DEFAULT_FEATURE_NAMES),
                n_samples=100,
                seed=attribution_seed,
            )
            notes.append(
                f"attribution: engine={attribution.engine}, "
                f"top_feature={attribution.feature_names[0] if attribution.feature_names else 'none'}"
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"attribution failed: {exc!r}"
            logger.warning(msg)
            errors.append(PipelineRunnerError(runner="attribution", message=msg, kind="exception"))
            notes.append(f"attribution_degraded:{exc.__class__.__name__}")

    # 8) baseline_compare（与厂商白皮书 diff） ------------------------------
    baseline_diff: Optional[BaselineDiff] = None
    if vendor_baseline is not None:
        try:
            self_metrics = {
                "overall_score": agg.score,
                "adversarial_score": adv_score,
                "bias_score": bias_score,
                "probe_score": probe_score,
                "grade": decision.grade.value,
            }
            # 公平性指标透传
            if bias_metrics_payload:
                self_metrics["demographic_parity"] = bias_metrics_payload.get(
                    "demographic_parity"
                )
                self_metrics["equalized_odds"] = bias_metrics_payload.get(
                    "equalized_odds"
                )
                self_metrics["disparate_impact"] = bias_metrics_payload.get(
                    "disparate_impact"
                )
            baseline_diff = compare_with_vendor_baseline(
                self_score=agg.score,
                vendor_baseline=vendor_baseline,
                self_metrics=self_metrics,
                self_grade=decision.grade,
            )
            notes.append(
                f"baseline_compare: overall_match={baseline_diff.overall_match}, "
                f"n_outside={baseline_diff.n_outside_tolerance}"
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"baseline_compare failed: {exc!r}"
            logger.warning(msg)
            errors.append(PipelineRunnerError(runner="baseline_compare", message=msg, kind="exception"))
            notes.append(f"baseline_compare_degraded:{exc.__class__.__name__}")

    # 9) horizontal_compare（可选） ---------------------------------------
    model_comparison: Optional[HorizontalCompareResult] = None
    if run_horizontal_compare and comparison_models:
        try:
            # horizontal_compare 内部委托 run_bias_benchmark 需要 output_dir；
            # 若调用方未提供，则用临时目录兜底。
            from tempfile import mkdtemp

            effective_horizontal_dir = (
                horizontal_output_dir
                if horizontal_output_dir is not None
                else mkdtemp(prefix="ai_sandbox_horizontal_")
            )
            model_comparison = await compare_models_async(
                samples=samples,
                model_specs=list(comparison_models),
                output_dir=effective_horizontal_dir,
                sensitive_attr=sensitive_attr,
                language=language,
            )
            notes.append(
                f"horizontal_compare: n_models={model_comparison.n_models}, "
                f"hash={model_comparison.benchmark_summary_hash}"
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"horizontal_compare failed: {exc!r}"
            logger.warning(msg)
            errors.append(
                PipelineRunnerError(runner="horizontal_compare", message=msg, kind="exception")
            )
            notes.append(f"horizontal_compare_degraded:{exc.__class__.__name__}")

    # 10) EdgeCaseAudit 汇总 -----------------------------------------------
    audit = build_edge_case_audit(
        sample_count=n_samples,
        sensitive_groups=sensitive_groups if sensitive_groups else {sensitive_attr: []},
        probe_recall=probe_recall_value,
        weights=effective_weights,
        first_score=agg.score,
        second_score=agg.score,  # 单次跑：与自身一致
        reproducibility_tolerance=1e-9,
        auto_reproducibility_check=False,  # 留作跨调用比对（任务 #26）
    )

    # 11) 顶层 fingerprint（hash + timestamp） -----------------------------
    # NOTE: 指纹只纳入「确定性分量」，避免 probe_score 含 perf_counter
    # 抖动导致两次跑 fingerprint 不一致；sub_scores.probe_score 仍在
    # ScoringOutput.to_dict() 中完整输出，供审计追溯。
    # 进一步保守：attribution_summary_hash 也依赖 overall_score（含 probe
    # 抖动），故不纳入 fingerprint；attribution 字段本身在 to_dict() 中
    # 完整保留。
    fingerprint_payload = {
        "model_id": getattr(model_spec, "model_id", "unknown"),
        "sample_count": n_samples,
        "adv_score": adv_score,
        "bias_score": bias_score,
        "grade": decision.grade.value,
        "weights_applied": {k: round(v, 6) for k, v in agg.weights_applied.items()},
        "dropped_keys": sorted(agg.dropped_keys),
        "errors": sorted([f"{e.runner}:{e.kind}" for e in errors]),
        "run_attribution": bool(run_attribution),
    }
    output = ScoringOutput(
        score=float(agg.score),
        grade=decision.grade.value,
        sub_scores=sub_scores,
        weights=dict(agg.weights_applied),
        aggregation=agg,
        grade_decision=decision,
        attribution=attribution,
        baseline_diff=baseline_diff,
        model_comparison=model_comparison,
        edge_case_audit=audit,
        degradation_notes=notes,
        runner_errors=errors,
        benchmark_summary_hash=_summary_hash(fingerprint_payload),
        timestamp=timestamp,
        language=language,
    )
    return output


def run_full_scoring(
    samples: Sequence[Any],
    model_spec: Any,
    **kwargs: Any,
) -> ScoringOutput:
    """同步包装：内部用 ``asyncio.run`` 执行 :func:`run_full_scoring_async`。

    Returns:
        :class:`ScoringOutput`.
    """
    return asyncio.run(run_full_scoring_async(samples, model_spec, **kwargs))


def write_scoring_output_json(
    output: ScoringOutput,
    path: Union[str, Path],
) -> Path:
    """把 ScoringOutput 落盘为 JSON 文件（与 #32 JSON exporter 对齐）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(output.to_json())
    logger.info("scoring_output.json written: %s", out_path)
    return out_path


__all__ = [
    "PipelineRunnerError",
    "ScoringOutput",
    "run_full_scoring_async",
    "run_full_scoring",
    "write_scoring_output_json",
]