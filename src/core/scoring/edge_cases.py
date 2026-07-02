"""edge_cases · 评分模块的边界与异常用例处理（核心模块⑥ 任务 #23）

覆盖 6 类边界与异常用例（与 config/scoring_weights.yaml.edge_case_policy
一一对应）：

  1. 空测试集 → 返回 'insufficient_data' 标签（empty_testset 策略）
  2. 单边敏感属性（所有样本同一性别）→ 警告 + 建议降级
     （single_group_only 策略：warn_and_downgrade）
  3. 探针召回=0 → 单独标注（probe_recall_zero 策略：flag_only）
  4. 三类分项任一为 None → 跳过该项（sub_score_none 策略：
     skip_and_renormalize；实现见 aggregator.weighted_aggregate）
  5. 权重和 ≠ 1.0 → 拒绝并报错（weight_sum_invalid 策略：reject；
     实现见 aggregator._validate_weight_sum）
  6. 同一评分两次跑结果一致（可复现性；所有 pure function 在 #22
     已天然满足；本模块在此基础上再补一次端到端 benchmark 防回退）

设计要点：
  * 所有边界处理均返回 dataclass，**不抛异常**（除 #5 显式 reject 路径）。
  * EdgeCaseAudit 汇总各边界标记，供 #28 端到端 pipeline 落盘与
    #29 NMPA 字段映射器直接消费。
  * 与 aggregator / risk_grade 解耦：本模块只关心边界**判断与留痕**，
    实际的「跳过 / 重算 / 拒绝」由 aggregator / risk_grade 自身实现，
    本模块提供入口对其行为做断言与文档化。
  * 可复现：所有 pure function 两次调用结果一致（与 #26 一致）。

NOTE：下文所有 dataclass 字段命名遵循「self-explanatory」原则，
      `_handle_xxx()` 函数命名与 yaml.edge_case_policy 字段同名。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional, Sequence

from .aggregator import (
    ADVERSARIAL_KEY,
    BIAS_KEY,
    PROBE_KEY,
    WEIGHT_SUM_TOLERANCE,
    AggregationResult,
    weighted_aggregate,
)
from .risk_grade import Grade

# 边界策略标签（与 config/scoring_weights.yaml.edge_case_policy 字段一一对应）
EMPTY_TESTSET_LABEL: str = "insufficient_data"
SINGLE_GROUP_WARNING_PREFIX: str = "single_group_only:"
PROBE_RECALL_ZERO_MARKER: str = "flag_only:probe_recall_zero"

# 探针召回为零的阈值（严格 <=0 视为命中）
PROBE_RECALL_ZERO_THRESHOLD: float = 0.0

# 单边敏感属性的最小不同值数量阈值（< 此值视为 single_group_only）
SINGLE_GROUP_MIN_DISTINCT: int = 2


class EdgeCaseKind(str, Enum):
    """边界用例枚举（与 yaml.edge_case_policy 五字段 + sub_score 合并）。"""

    EMPTY_TESTSET = "empty_testset"
    SINGLE_GROUP_ONLY = "single_group_only"
    PROBE_RECALL_ZERO = "probe_recall_zero"
    SUB_SCORE_NONE = "sub_score_none"
    WEIGHT_SUM_INVALID = "weight_sum_invalid"
    REPRODUCIBLE = "reproducible"  # 任务 #23 第 6 条：复现性 sanity check


@dataclass(frozen=True)
class EmptyEvaluation:
    """空测试集边界标记 + 留痕（不可变 dataclass）。

    Attributes:
        label: 永远为 'insufficient_data'，便于审计 grep。
        sample_count: 输入样本数（应为 0）。
        timestamp: ISO 8601 UTC 时间戳，便于审计追溯。
    """

    label: str = EMPTY_TESTSET_LABEL
    sample_count: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": EdgeCaseKind.EMPTY_TESTSET.value,
            "label": self.label,
            "sample_count": self.sample_count,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class SingleGroupWarning:
    """单边敏感属性边界标记（不可变 dataclass）。

    Attributes:
        kind: 永远为 'single_group_only'，便于审计 grep。
        attribute: 被检测的敏感属性名（如 'sex' / 'age_group'）。
        distinct_groups: 实际不同取值数量（< SINGLE_GROUP_MIN_DISTINCT 视为警告）。
        warning: 人类可读警告文案。
        suggest_downgrade: 是否建议把等级下调一档（与 yaml.warn_and_downgrade
            一致；调用方按需执行降级）。
        timestamp: ISO 8601 UTC 时间戳。
    """

    attribute: str
    distinct_groups: int
    warning: str
    suggest_downgrade: bool = True
    kind: str = EdgeCaseKind.SINGLE_GROUP_ONLY.value
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "attribute": self.attribute,
            "distinct_groups": self.distinct_groups,
            "warning": self.warning,
            "suggest_downgrade": self.suggest_downgrade,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ProbeRecallZeroFlag:
    """探针召回为零标记（不可变 dataclass）。

    Attributes:
        kind: 永远为 'probe_recall_zero'，便于审计 grep。
        probe_recall: 实际召回值（<= 0 视为命中）。
        marker: 永远 = 'flag_only:probe_recall_zero'，与 yaml.flag_only 对齐。
        timestamp: ISO 8601 UTC 时间戳。
    """

    probe_recall: float
    marker: str = PROBE_RECALL_ZERO_MARKER
    kind: str = EdgeCaseKind.PROBE_RECALL_ZERO.value
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "probe_recall": float(self.probe_recall),
            "marker": self.marker,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class WeightSumInvalid:
    """权重和非法标记（不可变 dataclass）。

    Attributes:
        kind: 永远为 'weight_sum_invalid'。
        observed_sum: 实际权重和。
        expected_sum: 期望值（应 == 1.0）。
        tolerance: 容差（默认 1e-6，与 yaml.rejected 策略对齐）。
        rejected: 永远为 True（已拒绝）。
        timestamp: ISO 8601 UTC 时间戳。
    """

    observed_sum: float
    expected_sum: float = 1.0
    tolerance: float = WEIGHT_SUM_TOLERANCE
    rejected: bool = True
    kind: str = EdgeCaseKind.WEIGHT_SUM_INVALID.value
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "observed_sum": float(self.observed_sum),
            "expected_sum": float(self.expected_sum),
            "tolerance": float(self.tolerance),
            "rejected": self.rejected,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ReproducibilityCheck:
    """可复现性 sanity check 留痕（不可变 dataclass）。

    Attributes:
        kind: 永远为 'reproducible'。
        first_score: 第一次 score。
        second_score: 第二次 score。
        match: 两次 score 是否一致（含 tolerance）。
        tolerance: 浮点容差。
        timestamp: ISO 8601 UTC 时间戳。
    """

    first_score: float
    second_score: float
    match: bool
    tolerance: float = 1e-9
    kind: str = EdgeCaseKind.REPRODUCIBLE.value
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "first_score": float(self.first_score),
            "second_score": float(self.second_score),
            "match": bool(self.match),
            "tolerance": float(self.tolerance),
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class EdgeCaseAudit:
    """6 类边界标记聚合视图（不可变 dataclass，pipeline 落盘用）。

    Attributes:
        empty: 空测试集标记；非 None 即命中。
        single_group_warnings: 单边敏感属性警告列表（可能多条，来自
            多个敏感属性的扫描）。
        probe_recall_zero: 探针召回=0 标记；非 None 即命中。
        weight_sum_invalid: 权重和非法标记；非 None 即命中。
        reproducibility: 可复现性 check 留痕；非 None 即做过 sanity。
        dropped_keys: 子分项 None 跳过清单（与 aggregator.dropped_keys 对齐）。
    """

    empty: Optional[EmptyEvaluation] = None
    single_group_warnings: list[SingleGroupWarning] = field(default_factory=list)
    probe_recall_zero: Optional[ProbeRecallZeroFlag] = None
    weight_sum_invalid: Optional[WeightSumInvalid] = None
    reproducibility: Optional[ReproducibilityCheck] = None
    dropped_keys: list[str] = field(default_factory=list)

    def has_any_flag(self) -> bool:
        """是否命中任一边界标记（含 sub_score drop）。"""
        return (
            self.empty is not None
            or bool(self.single_group_warnings)
            or self.probe_recall_zero is not None
            or self.weight_sum_invalid is not None
            or bool(self.dropped_keys)
        )

    def flagged_kinds(self) -> list[str]:
        """返回命中边界的 kind 列表（去重 + 顺序稳定）。"""
        kinds: list[str] = []
        if self.empty is not None:
            kinds.append(EdgeCaseKind.EMPTY_TESTSET.value)
        if self.single_group_warnings:
            kinds.append(EdgeCaseKind.SINGLE_GROUP_ONLY.value)
        if self.probe_recall_zero is not None:
            kinds.append(EdgeCaseKind.PROBE_RECALL_ZERO.value)
        if self.weight_sum_invalid is not None:
            kinds.append(EdgeCaseKind.WEIGHT_SUM_INVALID.value)
        if self.dropped_keys:
            kinds.append(EdgeCaseKind.SUB_SCORE_NONE.value)
        return kinds

    def to_dict(self) -> dict:
        return {
            "empty": self.empty.to_dict() if self.empty else None,
            "single_group_warnings": [w.to_dict() for w in self.single_group_warnings],
            "probe_recall_zero": self.probe_recall_zero.to_dict() if self.probe_recall_zero else None,
            "weight_sum_invalid": self.weight_sum_invalid.to_dict() if self.weight_sum_invalid else None,
            "reproducibility": self.reproducibility.to_dict() if self.reproducibility else None,
            "dropped_keys": list(self.dropped_keys),
            "flagged_kinds": self.flagged_kinds(),
        }


# ---------------------------------------------------------------------------
# 边界处理函数（与 yaml.edge_case_policy 字段同名）
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """轻量 ISO 8601 UTC 时间戳生成（避免依赖 datetime 不可复现种子）。"""
    try:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:  # pragma: no cover - 防御性兜底
        return ""


def handle_empty_testset(sample_count: int) -> EmptyEvaluation:
    """Case 1：空测试集 → 返回 'insufficient_data' 标签。

    Args:
        sample_count: 实际样本数（含 0 / 负数 / 异常）。

    Returns:
        EmptyEvaluation：当 sample_count > 0 时返回「无标记」视图
        （label / sample_count = 0 + timestamp=''，表示未触发）。
        当 sample_count <= 0 时返回含 'insufficient_data' 标记的
        EmptyEvaluation，便于调用方按 yaml.empty_testset 策略处理。

    NOTE：本函数**永远不抛异常**（与 yaml.empty_testset=
        'insufficient_data' 一致——不拒绝、仅留痕）。
    """
    if sample_count <= 0:
        return EmptyEvaluation(
            label=EMPTY_TESTSET_LABEL,
            sample_count=int(sample_count),
            timestamp=_now_iso(),
        )
    # 非空：返回「中性」标记视图，便于审计统一处理
    return EmptyEvaluation(
        label="",
        sample_count=int(sample_count),
        timestamp="",
    )


def handle_single_group_only(
    attribute: str,
    sensitive_values: Sequence[object],
    *,
    min_distinct: int = SINGLE_GROUP_MIN_DISTINCT,
) -> Optional[SingleGroupWarning]:
    """Case 2：单边敏感属性 → 警告 + 建议降级。

    判定规则：当 sensitive_values 去重后小于 min_distinct 时，
    判定为「单边敏感属性」，按 yaml.single_group_only=
    'warn_and_downgrade' 策略返回 warning。

    Args:
        attribute: 敏感属性名（如 'sex' / 'age_group' / 'comorbidity_cluster'）。
        sensitive_values: 该属性在该批样本上的取值序列。
        min_distinct: 最少需要的不同取值数；低于此值视为警告。

    Returns:
        SingleGroupWarning 当触发；None 当未触发。
    """
    # 容错：None / 空 → 视作「单边」（无值）
    if attribute is None or not attribute:
        raise ValueError("attribute must be a non-empty string")
    values = list(sensitive_values) if sensitive_values is not None else []
    # None / NaN / 空串统一归入单边（避免 'm' + None 误判为多组）
    distinct = set()
    for v in values:
        if v is None:
            continue
        try:
            # NaN != NaN → 用 hash 兜底
            if isinstance(v, float) and v != v:
                continue
            sv = str(v).strip()
            if sv:
                distinct.add(sv)
        except Exception:
            continue
    n = len(distinct)
    # n == 0：所有值缺失 / 空 / NaN → 等同于「无信息」，按单边处理
    # n > 0 且 < min_distinct：典型单边（全部同一取值）
    if n == 0 or (n > 0 and n < min_distinct):
        return SingleGroupWarning(
            attribute=str(attribute),
            distinct_groups=n,
            warning=(
                f"敏感属性 '{attribute}' 在该批样本上仅观测到 {n} 个不同取值 "
                f"(< min_distinct={min_distinct})，建议按 yaml.single_group_only="
                f"warn_and_downgrade 策略降级一档"
            ),
            suggest_downgrade=True,
            timestamp=_now_iso(),
        )
    return None


def handle_probe_recall_zero(
    probe_recall: Optional[float],
    *,
    threshold: float = PROBE_RECALL_ZERO_THRESHOLD,
) -> Optional[ProbeRecallZeroFlag]:
    """Case 3：探针召回=0 → 单独标注（仅 flag，不降级）。

    判定规则：probe_recall 不为 None 且 <= threshold（默认 0.0）时，
    按 yaml.probe_recall_zero='flag_only' 策略仅打标记、不调整等级。

    Args:
        probe_recall: 探针（水印 / 成员推断 / 一致性）的召回值；None 视作「缺测」。
        threshold: 触发阈值（默认 0.0；可上调到 0.05 等）。

    Returns:
        ProbeRecallZeroFlag 当触发；None 当未触发。
    """
    if probe_recall is None:
        return None
    try:
        v = float(probe_recall)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    if v <= threshold:
        return ProbeRecallZeroFlag(
            probe_recall=v,
            marker=PROBE_RECALL_ZERO_MARKER,
            timestamp=_now_iso(),
        )
    return None


def handle_sub_score_none(
    adversarial: Optional[float],
    bias: Optional[float],
    probe: Optional[float],
    weights: Optional[dict[str, float]] = None,
) -> AggregationResult:
    """Case 4：三类分项任一为 None → 跳过该项（skip_and_renormalize）。

    该策略**已由 aggregator.weighted_aggregate 直接实现**（drop_sub_score
    参数默认 True）；本函数仅做「薄封装 + 留痕」，便于聚合调用点统一
    引用、便于 audit grep `handle_sub_score_none`。

    Args:
        adversarial / bias / probe: 三类分项（None 表示该项缺测）。
        weights: 权重 dict；缺省使用 aggregator 默认 0.4 / 0.3 / 0.3。

    Returns:
        AggregationResult（含 dropped_keys 字段给 audit 使用）。
    """
    return weighted_aggregate(
        adversarial=adversarial,
        bias=bias,
        probe=probe,
        weights=weights,
        drop_sub_score=True,
    )


def handle_weight_sum_invalid(
    weights: dict[str, float],
    *,
    expected: float = 1.0,
    tolerance: float = WEIGHT_SUM_TOLERANCE,
) -> Optional[WeightSumInvalid]:
    """Case 5：权重和 ≠ 1.0 → 拒绝并报错（仅留痕，**调用方需拒绝**）。

    yaml.edge_case_policy.weight_sum_invalid='reject' → **拒绝并报错**。
    本函数**仅**做合法性扫描并返回 WeightSumInvalid 标记供 audit；
    实际拒绝抛错由 aggregator.weighted_aggregate 在 _validate_weight_sum
    阶段完成。

    Args:
        weights: 权重 dict。
        expected: 期望值（默认 1.0）。
        tolerance: 容差。

    Returns:
        WeightSumInvalid 当触发（=observed_sum 与 expected 偏差 > tolerance）；
        None 当权重和合法。
    """
    if weights is None:
        return WeightSumInvalid(
            observed_sum=0.0,
            expected_sum=expected,
            tolerance=tolerance,
            rejected=True,
            timestamp=_now_iso(),
        )
    try:
        total = sum(float(v) for v in weights.values())
    except (TypeError, ValueError):
        return WeightSumInvalid(
            observed_sum=float("nan"),
            expected_sum=expected,
            tolerance=tolerance,
            rejected=True,
            timestamp=_now_iso(),
        )
    if abs(total - expected) > tolerance:
        return WeightSumInvalid(
            observed_sum=total,
            expected_sum=expected,
            tolerance=tolerance,
            rejected=True,
            timestamp=_now_iso(),
        )
    return None


def assert_reproducible(
    score_a: float,
    score_b: float,
    *,
    tolerance: float = 1e-9,
) -> ReproducibilityCheck:
    """Case 6：同一评分两次跑结果一致（sanity 防回退）。

    任务 #26 才是完整的端到端可复现 benchmark；本函数仅做**单 point**
    sanity check：给定两个 score，校验其差值在 tolerance 内。

    Args:
        score_a: 第一次 score。
        score_b: 第二次 score。
        tolerance: 浮点容差（默认 1e-9，对 #26 benchmark 足够）。

    Returns:
        ReproducibilityCheck（含 match 字段；调用方按需 assert）。
    """
    try:
        a = float(score_a)
        b = float(score_b)
    except (TypeError, ValueError):
        return ReproducibilityCheck(
            first_score=float("nan"),
            second_score=float("nan"),
            match=False,
            tolerance=tolerance,
            timestamp=_now_iso(),
        )
    if a != a or b != b:  # NaN
        return ReproducibilityCheck(
            first_score=a,
            second_score=b,
            match=False,
            tolerance=tolerance,
            timestamp=_now_iso(),
        )
    match = abs(a - b) <= tolerance
    return ReproducibilityCheck(
        first_score=a,
        second_score=b,
        match=match,
        tolerance=tolerance,
        timestamp=_now_iso(),
    )


# ---------------------------------------------------------------------------
# 端到端 audit 聚合
# ---------------------------------------------------------------------------


def build_edge_case_audit(
    *,
    sample_count: int,
    sensitive_groups: Optional[dict[str, Sequence[object]]] = None,
    probe_recall: Optional[float] = None,
    weights: Optional[dict[str, float]] = None,
    aggregation: Optional[AggregationResult] = None,
    first_score: Optional[float] = None,
    second_score: Optional[float] = None,
    reproducibility_tolerance: float = 1e-9,
    auto_reproducibility_check: bool = True,
) -> EdgeCaseAudit:
    """一键汇总 6 类边界标记 → EdgeCaseAudit。

    Args:
        sample_count: 测试集样本数（用于触发 Case 1）。
        sensitive_groups: {attr: [values...]}，用于触发 Case 2（多属性）。
        probe_recall: 探针召回（用于触发 Case 3）。
        weights: 权重 dict（用于触发 Case 5）；None 时不扫描。
        aggregation: 已调 weighted_aggregate 得到的 AggregationResult；
            用于把 dropped_keys 透传到 audit（触发 Case 4）。
        first_score / second_score: 两次跑得到的 score，用于 Case 6。
        reproducibility_tolerance: Case 6 容差。
        auto_reproducibility_check: 是否自动跑 Case 6（要求 first_score
            与 second_score 均非 None）。

    Returns:
        EdgeCaseAudit 含 6 类标记 + dropped_keys + flagged_kinds。
    """
    # Case 1
    empty = handle_empty_testset(sample_count)
    # 兼容：sample_count>0 时 empty 是「中性」视图（label=''），用 None 替代
    empty_view: Optional[EmptyEvaluation] = empty if empty.label else None

    # Case 2
    group_warnings: list[SingleGroupWarning] = []
    if sensitive_groups:
        for attr, vals in sensitive_groups.items():
            w = handle_single_group_only(attr, vals)
            if w is not None:
                group_warnings.append(w)

    # Case 3
    pr_zero = handle_probe_recall_zero(probe_recall)

    # Case 5
    wsi = handle_weight_sum_invalid(weights) if weights is not None else None

    # Case 4（从 aggregation.dropped_keys 透传；若 aggregation=None 则空）
    dropped: list[str] = list(aggregation.dropped_keys) if aggregation is not None else []

    # Case 6
    repro: Optional[ReproducibilityCheck] = None
    if auto_reproducibility_check and first_score is not None and second_score is not None:
        repro = assert_reproducible(first_score, second_score, tolerance=reproducibility_tolerance)

    return EdgeCaseAudit(
        empty=empty_view,
        single_group_warnings=group_warnings,
        probe_recall_zero=pr_zero,
        weight_sum_invalid=wsi,
        reproducibility=repro,
        dropped_keys=dropped,
    )


# ---------------------------------------------------------------------------
# 便捷断言函数（pipeline 端到端用）
# ---------------------------------------------------------------------------


def assert_no_insufficient_data(audit: EdgeCaseAudit) -> None:
    """端到端 pipeline 中常用的「拒绝 insufficient_data」断言。

    Raises:
        ValueError: 当 audit.empty 非 None（即 sample_count<=0）时抛出。
    """
    if audit.empty is not None:
        raise ValueError(
            f"audit flagged empty_testset (label={audit.empty.label!r}, "
            f"sample_count={audit.empty.sample_count}); pipeline must reject"
        )


def assert_no_weight_sum_invalid(audit: EdgeCaseAudit) -> None:
    """端到端 pipeline 中常用的「拒绝非法权重」断言。

    Raises:
        ValueError: 当 audit.weight_sum_invalid 非 None 时抛出。
    """
    if audit.weight_sum_invalid is not None:
        raise ValueError(
            f"audit flagged weight_sum_invalid (observed_sum="
            f"{audit.weight_sum_invalid.observed_sum!r}, expected="
            f"{audit.weight_sum_invalid.expected_sum!r}, rejected=True); "
            f"pipeline must refuse to aggregate"
        )


def downgrade_grade_if_single_group(grade: Grade, audit: EdgeCaseAudit) -> tuple[Grade, list[str]]:
    """Case 2 「warn_and_downgrade」的等级降级实现。

    当 audit 含 single_group_warnings 时，按 yaml 策略把 grade 下调一档；
    否则原样返回。

    Args:
        grade: 原始等级（map_to_grade 输出）。
        audit: build_edge_case_audit 输出。

    Returns:
        (new_grade, reasons)：可能等于原 grade（无警告时）+ 空 reasons。
    """
    if not audit.single_group_warnings:
        return grade, []
    new_grade = grade.demote()
    reasons: list[str] = []
    for w in audit.single_group_warnings:
        if new_grade == grade:
            break  # 已经是最差档
        reasons.append(
            f"single_group_only:{w.attribute}={w.distinct_groups} "
            f"distinct values → grade {grade.value}→{new_grade.value}"
        )
        grade = new_grade
        new_grade = grade.demote()
    return grade, reasons


# 仅做回归兜底：保证 ADVERSARIAL_KEY / BIAS_KEY / PROBE_KEY 一致
_ = (ADVERSARIAL_KEY, BIAS_KEY, PROBE_KEY)

__all__ = [
    # 常量
    "EMPTY_TESTSET_LABEL",
    "SINGLE_GROUP_WARNING_PREFIX",
    "PROBE_RECALL_ZERO_MARKER",
    "PROBE_RECALL_ZERO_THRESHOLD",
    "SINGLE_GROUP_MIN_DISTINCT",
    # 枚举
    "EdgeCaseKind",
    # 数据类
    "EmptyEvaluation",
    "SingleGroupWarning",
    "ProbeRecallZeroFlag",
    "WeightSumInvalid",
    "ReproducibilityCheck",
    "EdgeCaseAudit",
    # 边界处理函数（与 yaml.edge_case_policy 字段同名）
    "handle_empty_testset",
    "handle_single_group_only",
    "handle_probe_recall_zero",
    "handle_sub_score_none",
    "handle_weight_sum_invalid",
    "assert_reproducible",
    # audit 聚合
    "build_edge_case_audit",
    "assert_no_insufficient_data",
    "assert_no_weight_sum_invalid",
    "downgrade_grade_if_single_group",
]
