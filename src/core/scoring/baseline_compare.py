"""baseline_compare · 与厂商白皮书基线对比（核心模块 ⑥ 任务 #25）

读取厂商白皮书声明的 baseline 指标（accuracy / robustness / fairness 等），
与 P1（自测）的 ``AggregationResult`` / ``RiskGradeDecision`` 做 diff，输
出 ``BaselineDiff`` JSON + 一页 HTML 对比，便于：

- 信息科 / 医务在采购评估会签时核对「厂商说的 vs 我们自己测的」；
- 评审会上当场指出「白皮书口径与自测口径不一致」的字段；
- NMPA 报告附上「自测与基线对比」一栏，回应监管「与厂商声明一致性」要
  求。

设计要点：

- **可降级**：vendor_baseline 缺失 → 仍返回结构化 diff（empty_baseline=True
  + notes），不抛异常，便于「厂商未提供基线」场景照常落盘；
- **容差**：每个指标可配 tolerance（默认 0.05 分项 / 0.5 等级差），避免
  浮点微抖动被当成差异；
- **可复现**：纯函数 + 浮点容差 1e-9；同一对 self/vendor 输入两次调用
  diff 完全一致；
- **审计留痕**：含 self_score / vendor_score / delta / 差异说明 + 整体
  summary_hash，便于审计 / 落盘 / 跨任务串联；
- **来源自描述**：每条 diff 含 source_self / source_vendor（指明数据来自
  自测 / 厂商白皮书），便于下游 Web UI / NMPA 报告字段直接消费。

入口：``compare_with_vendor_baseline(self_score, vendor_baseline, *,
metric_keys=None, tolerance=None) -> BaselineDiff``
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Union

# 浮点容差
_TOL: float = 1e-9

# 默认容差（分数差 / 等级差 / 公平性差）
_DEFAULT_SCORE_TOLERANCE: float = 0.5  # 0–100 标尺
_DEFAULT_GRADE_TOLERANCE: float = 0.0  # 等级枚举严格相等才算「一致」
_DEFAULT_FAIRNESS_TOLERANCE: float = 0.05  # dp/eo 0–1 标尺

# 默认待对比指标（覆盖三类基准 + 总分 + 公平性 + 厂商独有字段透传）
DEFAULT_METRIC_KEYS: tuple[str, ...] = (
    "overall_score",
    "adversarial_score",
    "bias_score",
    "probe_score",
    "grade",
    "demographic_parity",
    "equalized_odds",
    "disparate_impact",
    "accuracy",
    "robustness",
    "fairness",
)

# 等级严格相等校验用的合法 4 档
_VALID_GRADES: frozenset[str] = frozenset({"low", "medium", "high", "unacceptable"})

# 来源标签
_SOURCE_SELF: str = "self_test"
_SOURCE_VENDOR: str = "vendor_whitepaper"
_SOURCE_DERIVED: str = "derived"


@dataclass(frozen=True)
class MetricDiff:
    """单条指标 diff（不可变 dataclass，便于审计 / 落盘 / 哈希）。

    Attributes:
        metric: 指标名（如 overall_score / grade / demographic_parity）。
        self_value: 自测值；None 表示自测缺测。
        vendor_value: 厂商值；None 表示厂商未声明。
        delta: self - vendor（None 任一为 None 时为 None）。
        abs_delta: |delta|，None 时为 None。
        within_tolerance: 差异是否在容差内；None 任一为 None 时为 False。
        tolerance: 实际使用的容差。
        source_self: 数据来源（self_test / vendor_whitepaper / derived）。
        source_vendor: 数据来源（同上）。
        direction: 差异方向（"higher" / "lower" / "equal" / "unknown"）。
        notes: 备注（差异说明 / 降级原因等）。
    """

    metric: str
    self_value: Optional[float]
    vendor_value: Optional[float]
    delta: Optional[float]
    abs_delta: Optional[float]
    within_tolerance: bool
    tolerance: float
    source_self: str
    source_vendor: str
    direction: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "self_value": _safe_json(self.self_value),
            "vendor_value": _safe_json(self.vendor_value),
            "delta": _safe_json(self.delta),
            "abs_delta": _safe_json(self.abs_delta),
            "within_tolerance": bool(self.within_tolerance),
            "tolerance": float(self.tolerance),
            "source_self": self.source_self,
            "source_vendor": self.source_vendor,
            "direction": self.direction,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class BaselineDiff:
    """自测 vs 厂商白皮书基线对比结果（不可变 dataclass，便于审计 / 落盘）。

    Attributes:
        self_score: 自测综合分（0-100，浮点）；从 self_metrics 推导或显式
            提供。
        vendor_score: 厂商声明综合分（0-100）；从 vendor_baseline 推导或
            显式提供；None 表示厂商未声明总分。
        self_grade: 自测风险等级（low/medium/high/unacceptable）；同上。
        vendor_grade: 厂商声明等级；None 表示未声明。
        per_metric: 各指标 diff 列表（按 metric_key 顺序）。
        empty_baseline: vendor_baseline 是否为空 / 缺失。
        n_metrics_compared: 实际参与对比的指标数（含单边缺失；便于 UI 显
            示指标覆盖度）。
        n_complete: 双侧都提供数据的指标数（用于 overall_match 判定）。
        n_within_tolerance: 容差内的指标数（含双侧缺失；语义：缺测视作
            无法判定一致）。
        n_outside_tolerance: 容差外的指标数（即「真差异」数）。
        overall_match: 所有**可比**指标均在容差内且 baseline 非空。
        summary_hash: 16 位 sha256 指纹。
        timestamp: ISO 8601 时间戳。
        notes: 顶层备注（baseline 缺失 / 数据来源声明等）。
    """

    self_score: float
    vendor_score: Optional[float]
    self_grade: Optional[str]
    vendor_grade: Optional[str]
    per_metric: list[MetricDiff]
    empty_baseline: bool
    n_metrics_compared: int
    n_complete: int
    n_within_tolerance: int
    n_outside_tolerance: int
    overall_match: bool
    summary_hash: str
    timestamp: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "self_score": float(self.self_score),
            "vendor_score": _safe_json(self.vendor_score),
            "self_grade": self.self_grade,
            "vendor_grade": self.vendor_grade,
            "per_metric": [m.to_dict() for m in self.per_metric],
            "empty_baseline": bool(self.empty_baseline),
            "n_metrics_compared": int(self.n_metrics_compared),
            "n_complete": int(self.n_complete),
            "n_within_tolerance": int(self.n_within_tolerance),
            "n_outside_tolerance": int(self.n_outside_tolerance),
            "overall_match": bool(self.overall_match),
            "summary_hash": self.summary_hash,
            "timestamp": self.timestamp,
            "notes": list(self.notes),
        }


# ---------- 工具函数 ----------


def _safe_json(v: object) -> object:
    """JSON 安全的 None / 浮点转换。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        f = float(v)
        if f != f:  # NaN
            return None
        return f
    if isinstance(v, str):
        return v
    return str(v)


def _now_iso() -> str:
    """ISO 8601 UTC 时间戳（无外部依赖，datetime.utcnow）。"""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summary_hash(payload: Mapping[str, object]) -> str:
    blob = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _coerce_score(v: object, *, name: str) -> Optional[float]:
    """容错地把 score 转 float；None 透传；非法抛 ValueError。"""
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError(f"{name} must not be bool, got {v!r}")
    if isinstance(v, (int, float)):
        f = float(v)
        if f != f:
            raise ValueError(f"{name} is NaN")
        return f
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            raise ValueError(f"{name} string is not numeric: {v!r}") from None
    if hasattr(v, "score"):
        try:
            return float(getattr(v, "score"))
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name}.score is not numeric: {e}") from e
    if isinstance(v, Mapping) and "score" in v:
        return _coerce_score(v["score"], name=f"{name}.score")
    raise ValueError(f"{name} must be numeric or object with .score, got {type(v).__name__}")


def _coerce_grade(v: object, *, name: str) -> Optional[str]:
    """容错地把 grade 标准化为 4 档枚举字符串。"""
    if v is None:
        return None
    if isinstance(v, str):
        g = v.strip().lower()
        if g in _VALID_GRADES:
            return g
        raise ValueError(f"{name} must be one of {sorted(_VALID_GRADES)}, got {v!r}")
    if hasattr(v, "value"):
        try:
            g = str(getattr(v, "value"))
        except Exception:
            g = ""
        g = g.strip().lower()
        if g in _VALID_GRADES:
            return g
    raise ValueError(f"{name} must be string grade or object with .value, got {type(v).__name__}")


def _coerce_fairness(v: object, *, name: str) -> Optional[float]:
    """公平性指标：dp/eo ∈ [0, 1]、di ∈ [0, +inf)；None 透传。"""
    f = _coerce_score(v, name=name)
    if f is None:
        return None
    if f < 0:
        # disparate_impact 不允许 <0；其它允许浮点宽容
        if name.endswith("disparate_impact"):
            return None
    return f


def _tolerance_for(metric: str, tolerance_map: Mapping[str, float]) -> float:
    """按 metric 取容差；缺省走 _DEFAULT_* 阈值。"""
    if metric in tolerance_map:
        return float(tolerance_map[metric])
    if metric == "grade":
        return _DEFAULT_GRADE_TOLERANCE
    if metric in ("demographic_parity", "equalized_odds", "disparate_impact"):
        return _DEFAULT_FAIRNESS_TOLERANCE
    return _DEFAULT_SCORE_TOLERANCE


def _direction(self_v: Optional[float], vendor_v: Optional[float], within: bool) -> str:
    if self_v is None or vendor_v is None:
        return "unknown"
    if within:
        return "equal"
    if self_v > vendor_v:
        return "higher"
    if self_v < vendor_v:
        return "lower"
    return "equal"


def _extract_metric_value(
    metric: str,
    *,
    self_metrics: Mapping[str, object],
    vendor_baseline: Mapping[str, object],
) -> tuple[Optional[object], Optional[object], str, str]:
    """从两个输入里抽 (self_value, vendor_value, source_self, source_vendor)。

    抽取规则：
      - 若 metric 在 self_metrics → source_self='self_test'；否则尝试从
        self_score 推导（overall_score）。
      - 若 metric 在 vendor_baseline → source_vendor='vendor_whitepaper'；
        否则 None。
    """
    self_v: Optional[object] = None
    vendor_v: Optional[object] = None
    source_self = _SOURCE_SELF
    source_vendor = _SOURCE_VENDOR

    if metric in self_metrics:
        self_v = self_metrics[metric]
        source_self = _SOURCE_SELF
    else:
        # 尝试从常见字段回填（如 overall_score 自 self_score 推导）
        if metric == "overall_score" and "overall_score" not in self_metrics:
            self_v = None  # 由调用方从 self_score 注入

    if metric in vendor_baseline:
        vendor_v = vendor_baseline[metric]
        source_vendor = _SOURCE_VENDOR
    else:
        vendor_v = None

    return self_v, vendor_v, source_self, source_vendor


def _grade_diff_note(grade_self: Optional[str], grade_vendor: Optional[str]) -> list[str]:
    """生成等级差异的可读说明。"""
    if grade_self is None or grade_vendor is None:
        return []
    if grade_self == grade_vendor:
        return []
    order = ["low", "medium", "high", "unacceptable"]
    try:
        di_self = order.index(grade_self)
        di_vendor = order.index(grade_vendor)
    except ValueError:
        return [f"grade mismatch: self={grade_self}, vendor={grade_vendor}"]
    if di_self > di_vendor:
        delta_kind = "self is more conservative (higher risk)"
    else:
        delta_kind = "self is more optimistic (lower risk)"
    return [f"grade mismatch: self={grade_self} vs vendor={grade_vendor} ({delta_kind})"]


# ---------- 主入口 ----------


def compare_with_vendor_baseline(
    self_score: object,
    vendor_baseline: Optional[Mapping[str, object]] = None,
    *,
    self_metrics: Optional[Mapping[str, object]] = None,
    self_grade: Optional[object] = None,
    metric_keys: Optional[Sequence[str]] = None,
    tolerance: Optional[Mapping[str, float]] = None,
) -> BaselineDiff:
    """自测 vs 厂商白皮书基线对比。

    Args:
        self_score: 自测综合分（0-100，浮点），或带 ``.score`` 属性的对象
            （如 ``AggregationResult``）。必填。
        vendor_baseline: 厂商白皮书 dict（键为指标名，值为声明数值）；可为
            None 或空 dict。
        self_metrics: 自测细分指标 dict（adversarial_score / bias_score /
            probe_score / demographic_parity / ...）。缺省时只对比 overall。
        self_grade: 自测风险等级（low/medium/high/unacceptable），可为带
            ``.value`` 属性的对象（如 ``Grade`` 枚举）。缺省时 None。
        metric_keys: 要对比的指标列表；缺省走 ``DEFAULT_METRIC_KEYS``。
        tolerance: 每指标容差 dict；缺省走 ``_DEFAULT_*`` 阈值。

    Returns:
        BaselineDiff：含 per_metric / empty_baseline / n_within_tolerance /
        n_outside_tolerance / overall_match / summary_hash / timestamp / notes。

    Raises:
        ValueError: self_score 非数值 / NaN / 非法 grade。
    """
    # 1. 解析 self_score
    s_score = _coerce_score(self_score, name="self_score")
    if s_score is None:
        raise ValueError("self_score must be a number, got None")
    # clip 到 [0, 100]
    s_score = max(0.0, min(100.0, s_score))

    # 2. 解析 self_grade
    s_grade = _coerce_grade(self_grade, name="self_grade") if self_grade is not None else None

    # 3. 解析 vendor_baseline
    vb: Mapping[str, object] = dict(vendor_baseline) if vendor_baseline else {}
    empty_baseline = len(vb) == 0
    v_score = _coerce_score(vb.get("overall_score"), name="vendor_baseline.overall_score") if "overall_score" in vb else None
    v_grade = _coerce_grade(vb.get("grade"), name="vendor_baseline.grade") if "grade" in vb else None

    # 4. 合并 self_metrics
    merged_self: dict[str, object] = {}
    if self_metrics:
        for k, v in self_metrics.items():
            merged_self[str(k)] = v
    if "overall_score" not in merged_self:
        merged_self["overall_score"] = s_score
    if self_grade is not None and "grade" not in merged_self and s_grade is not None:
        merged_self["grade"] = s_grade

    # 5. metric_keys 与 tolerance
    keys: tuple[str, ...] = tuple(metric_keys) if metric_keys else DEFAULT_METRIC_KEYS
    tol_map: dict[str, float] = dict(tolerance) if tolerance else {}

    # 6. 逐指标 diff
    per_metric: list[MetricDiff] = []
    notes_top: list[str] = []

    if empty_baseline:
        notes_top.append("vendor_baseline is empty; all per-metric diffs will be incomplete")

    for metric in keys:
        # 抽取
        self_raw, vendor_raw, src_s, src_v = _extract_metric_value(
            metric, self_metrics=merged_self, vendor_baseline=vb
        )

        # 容差
        tol = _tolerance_for(metric, tol_map)

        # 解析值
        if metric == "grade":
            self_v_norm = _coerce_grade(self_raw, name=f"self_metrics.{metric}") if self_raw is not None else None
            vendor_v_norm = _coerce_grade(vendor_raw, name=f"vendor_baseline.{metric}") if vendor_raw is not None else None
            # grade 用「枚举相等」+ 容差（默认 0）
            if self_v_norm is None or vendor_v_norm is None:
                within = False
                delta_num: Optional[float] = None
                abs_delta: Optional[float] = None
            else:
                delta_num = 1.0 if self_v_norm != vendor_v_norm else 0.0
                abs_delta = abs(delta_num)
                within = delta_num <= tol + _TOL
            direction = "equal" if within else "unknown"
            notes_m = _grade_diff_note(self_v_norm, vendor_v_norm)
        else:
            self_v_norm = _coerce_score(self_raw, name=f"self_metrics.{metric}") if self_raw is not None else None
            if metric in ("demographic_parity", "equalized_odds", "disparate_impact"):
                vendor_v_norm = _coerce_fairness(vendor_raw, name=f"vendor_baseline.{metric}") if vendor_raw is not None else None
            else:
                vendor_v_norm = _coerce_score(vendor_raw, name=f"vendor_baseline.{metric}") if vendor_raw is not None else None
            if self_v_norm is None or vendor_v_norm is None:
                within = False
                delta_num = None
                abs_delta = None
                direction = "unknown"
                notes_m = ["incomplete data on at least one side"]
            else:
                delta_num = self_v_norm - vendor_v_norm
                abs_delta = abs(delta_num)
                within = abs_delta <= tol + _TOL
                direction = _direction(self_v_norm, vendor_v_norm, within)
                if within:
                    notes_m = [f"within tolerance ±{tol:g}"]
                else:
                    notes_m = [
                        f"|Δ|={abs_delta:.4f} > tolerance ±{tol:g}",
                        f"direction: self {direction} than vendor",
                    ]

        diff_obj = MetricDiff(
            metric=metric,
            self_value=self_v_norm if metric != "grade" else self_v_norm,
            vendor_value=vendor_v_norm if metric != "grade" else vendor_v_norm,
            delta=delta_num,
            abs_delta=abs_delta,
            within_tolerance=bool(within),
            tolerance=float(tol),
            source_self=src_s,
            source_vendor=src_v,
            direction=direction,
            notes=notes_m,
        )
        per_metric.append(diff_obj)

    # 7. 汇总
    # 仅「双侧都有数据」的指标算作可对比；单边缺失在 per_metric 仍标记为
    # within_tolerance=False（语义：缺测 → 不能判定一致），但**不**计入
    # overall_match 的「失败」集合，让 partial baseline 仍可拿到 True。
    n_compared = len(per_metric)
    complete_metrics = [
        m for m in per_metric
        if m.vendor_value is not None and m.self_value is not None
    ]
    n_complete = len(complete_metrics)
    n_within_complete = sum(1 for m in complete_metrics if m.within_tolerance)
    n_outside_complete = n_complete - n_within_complete

    # 顶层聚合字段同时保留「全字段」统计（便于 UI 看到指标覆盖度）与
    # 「可比字段」统计（便于 overall_match 判定）
    n_within = sum(1 for m in per_metric if m.within_tolerance)
    n_outside = n_compared - n_within

    # overall_match：baseline 非空 且 所有可比指标都在容差内
    overall_match = (
        (not empty_baseline)
        and n_complete > 0
        and n_outside_complete == 0
    )

    # 8. summary_hash
    payload = {
        "self_score": s_score,
        "vendor_score": v_score,
        "self_grade": s_grade,
        "vendor_grade": v_grade,
        "per_metric": [
            {
                "metric": m.metric,
                "self_value": _safe_json(m.self_value),
                "vendor_value": _safe_json(m.vendor_value),
                "delta": _safe_json(m.delta),
                "within_tolerance": m.within_tolerance,
            }
            for m in per_metric
        ],
        "empty_baseline": empty_baseline,
        "overall_match": overall_match,
    }
    hash_ = _summary_hash(payload)

    # 9. 顶层 notes
    if empty_baseline:
        notes_top.append("vendor_baseline is missing → diff is partial; downstream must flag 'no baseline comparison'")
    if v_score is None:
        notes_top.append("vendor overall_score not declared; only per-metric sub-scores compared")
    if v_grade is None:
        notes_top.append("vendor grade not declared; grade mismatch check is partial")

    # 整体 grade 差异检测（即使不在 per_metric 中）
    if s_grade is not None and v_grade is not None and s_grade != v_grade:
        notes_top.append(f"top-level grade mismatch: self={s_grade} vs vendor={v_grade}")

    return BaselineDiff(
        self_score=float(s_score),
        vendor_score=v_score,
        self_grade=s_grade,
        vendor_grade=v_grade,
        per_metric=per_metric,
        empty_baseline=bool(empty_baseline),
        n_metrics_compared=int(n_compared),
        n_complete=int(n_complete),
        n_within_tolerance=int(n_within),
        n_outside_tolerance=int(n_outside),
        overall_match=bool(overall_match),
        summary_hash=hash_,
        timestamp=_now_iso(),
        notes=notes_top,
    )


def render_baseline_html(diff: BaselineDiff, *, title: str = "自测 vs 厂商白皮书 基线对比") -> str:
    """把 BaselineDiff 渲染成单页自包含 HTML（用于 Web UI / 报告附件）。

    Args:
        diff: compare_with_vendor_baseline 输出。
        title: HTML 标题；默认「自测 vs 厂商白皮书 基线对比」。

    Returns:
        完整 HTML 字符串（含内联 SVG / CSS，无外部 CDN）。
    """
    # 行
    rows: list[str] = []
    for m in diff.per_metric:
        s_v = "—" if m.self_value is None else (
            f"{m.self_value:.4f}" if isinstance(m.self_value, (int, float)) else str(m.self_value)
        )
        v_v = "—" if m.vendor_value is None else (
            f"{m.vendor_value:.4f}" if isinstance(m.vendor_value, (int, float)) else str(m.vendor_value)
        )
        d_v = "—" if m.delta is None else f"{m.delta:+.4f}"
        badge_color = "#d4f8d4" if m.within_tolerance else "#fbd7d7"
        badge_text = "✓ 一致" if m.within_tolerance else "✗ 差异"
        rows.append(
            f"<tr><td>{m.metric}</td><td>{s_v}</td><td>{v_v}</td>"
            f"<td>{d_v}</td><td><span style='background:{badge_color};padding:2px 8px;border-radius:4px'>{badge_text}</span></td>"
            f"<td>{', '.join(m.notes) if m.notes else '—'}</td></tr>"
        )

    notes_html = "".join(f"<li>{n}</li>" for n in diff.notes)
    overall_color = "#d4f8d4" if diff.overall_match else "#fbe7c6"
    overall_label = "整体一致" if diff.overall_match else "存在差异"

    grade_line = ""
    if diff.self_grade is not None or diff.vendor_grade is not None:
        s_g = diff.self_grade or "—"
        v_g = diff.vendor_grade or "—"
        grade_line = (
            f"<div class='grade-card'>"
            f"<div><b>自测等级</b><br/><span class='grade-tag'>{s_g}</span></div>"
            f"<div><b>厂商等级</b><br/><span class='grade-tag'>{v_g}</span></div>"
            f"</div>"
        )

    vendor_score_line = (
        f"<div><b>自测总分</b><br/>{diff.self_score:.2f}</div>"
        f"<div><b>厂商总分</b><br/>{diff.vendor_score if diff.vendor_score is not None else '—'}</div>"
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
body {{ font-family: 'PingFang SC', 'Microsoft YaHei', sans-serif; margin: 24px; color: #222; }}
h1 {{ font-size: 22px; margin-bottom: 4px; }}
.subtitle {{ color: #888; font-size: 13px; margin-bottom: 16px; }}
.summary {{ display: flex; gap: 16px; margin-bottom: 16px; }}
.summary > div {{ padding: 12px 16px; border-radius: 6px; background: #f4f7fb; min-width: 160px; }}
.grade-card {{ display: flex; gap: 16px; margin-bottom: 16px; }}
.grade-card > div {{ padding: 10px 14px; border-radius: 6px; background: #f0f4ff; }}
.grade-tag {{ display: inline-block; padding: 4px 10px; border-radius: 4px; background: #cfe2ff; font-weight: 600; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid #e3e7ee; text-align: left; }}
th {{ background: #f7f9fc; font-weight: 600; }}
.overall {{ padding: 12px 16px; border-radius: 6px; background: {overall_color}; margin-bottom: 12px; }}
.notes {{ color: #555; font-size: 13px; }}
.meta {{ color: #999; font-size: 12px; margin-top: 12px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="subtitle">summary_hash={diff.summary_hash} · timestamp={diff.timestamp}</div>
<div class="overall"><b>整体判定：{overall_label}</b>　|　共 {diff.n_metrics_compared} 项指标 / 容差内 {diff.n_within_tolerance} / 容差外 {diff.n_outside_tolerance}</div>
<div class="summary">{vendor_score_line}</div>
{grade_line}
<table>
<thead><tr><th>指标</th><th>自测值</th><th>厂商值</th><th>Δ</th><th>判定</th><th>备注</th></tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
<div class="notes"><b>备注</b><ul>{notes_html}</ul></div>
<div class="meta">data-summary-hash={diff.summary_hash}</div>
</body>
</html>"""


def write_baseline_html(diff: BaselineDiff, output_path: str, *, title: str = "自测 vs 厂商白皮书 基线对比") -> dict:
    """便捷封装：渲染 + 落盘 HTML，返回 {'path', 'bytes_written', 'summary_hash'}。"""
    import os

    html = render_baseline_html(diff, title=title)
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        n = f.write(html)
    return {"path": output_path, "bytes_written": int(n), "summary_hash": diff.summary_hash}


__all__ = [
    "DEFAULT_METRIC_KEYS",
    "_DEFAULT_SCORE_TOLERANCE",
    "_DEFAULT_GRADE_TOLERANCE",
    "_DEFAULT_FAIRNESS_TOLERANCE",
    "MetricDiff",
    "BaselineDiff",
    "compare_with_vendor_baseline",
    "render_baseline_html",
    "write_baseline_html",
]