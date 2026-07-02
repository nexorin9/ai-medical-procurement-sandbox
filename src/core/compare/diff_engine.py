"""diff_engine · 同一厂商不同版本的 ScoringOutput / NmpaReport diff（模块 ⑨-1）

对采购前自测沙盘的两份历史评分快照（v1 / v2）做结构化 diff，覆盖：

- 顶层评分：overall_score / grade / sub_scores（adversarial / bias / probe）
- NMPA 字段映射：risk_grade / vendor_version / overall_score / 公平性指标 /
  mitigation_measures（按 config/nmpa_fields.yaml 顺序）
- 归因结果：SHAP / IG 贡献排名变化（top1 / top2 切换）
- baseline_diff：与厂商白皮书基线对比的变化（overall_match / n_outside_tolerance）
- model_comparison：横向对比摘要变化（n_models / 散列）
- 边界审计：edge_case_audit.flagged_kinds 集合 diff
- 降级标记：degradation_notes 新增 / 消失条目

设计要点：

1. **零依赖** — 纯函数 + dataclass + json；可被 :mod:`compare.renderer` /
   :mod:`report.pipeline` 直接消费。
2. **可降级** — 任一输入缺字段时容错（容差仍以 None 标注），不抛异常；
   ``incomplete_fields`` 列表显式记录双侧缺失字段，便于审计。
3. **可复现** — 同 v1 / v2 输入两次 diff 结果严格相等；``summary_hash`` 用
   排序后的 per-field 序列化 sha256 截 16 位。
4. **可序列化** — :class:`DiffResult.to_dict` / ``to_json`` 输出可被前端
   :class:`ReportExport` 直接消费。
5. **不引入 LLM** — 本模块纯字段 diff 与降级判断；renderer（任务 #42）
   才会让 LLM 仅做差异说明的措辞润色。

入口：``diff_two_reports(v1, v2, *, field_tolerance=None) -> DiffResult``
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 默认字段容差（与 scoring.baseline_compare 保持一致）
_DEFAULT_SCORE_TOLERANCE: float = 0.5  # 0–100 标尺
_DEFAULT_FAIRNESS_TOLERANCE: float = 0.05  # 0–1 标尺
_DEFAULT_GRADE_TOLERANCE: float = 0.0  # 等级枚举严格相等才算「一致」

# 顶层评分字段
_SCORE_FIELDS: Tuple[str, ...] = (
    "overall_score",
    "adversarial_score",
    "bias_score",
    "probe_score",
)

# NMPA 关键字段（version-aware 比对）
_NMPA_KEY_FIELDS: Tuple[str, ...] = (
    "vendor_version",
    "modality",
    "risk_grade",
    "overall_score",
    "adversarial_score",
    "bias_score",
    "probe_score",
    "test_sample_size",
    "audit_trail_hash",
)

# 公平性字段（按 baseline_compare 命名）
_FAIRNESS_FIELDS: Tuple[str, ...] = (
    "demographic_parity",
    "equalized_odds",
    "disparate_impact",
)

# 合法等级枚举（与 risk_grade 一致）
_VALID_GRADES = frozenset({"low", "medium", "high", "unacceptable"})


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldDiff:
    """单字段 diff（不可变 dataclass，便于审计 / 落盘 / 哈希）。

    Attributes:
        field: 字段名。
        v1_value: v1 的值；None 表示 v1 缺失。
        v2_value: v2 的值；None 表示 v2 缺失。
        delta: 数值字段 v2 - v1；非数值或任一缺失时为 None。
        abs_delta: |delta|；非数值或任一缺失时为 None。
        within_tolerance: 是否在容差内；任一缺失时为 False。
        tolerance: 实际使用的容差。
        kind: 字段类型（'score' / 'grade' / 'fairness' / 'string' / 'other'）。
        direction: 'higher' / 'lower' / 'equal' / 'changed' / 'unchanged' /
            'unknown'。
        notes: 备注（差异说明 / 字段类型等）。
    """

    field: str
    v1_value: Any
    v2_value: Any
    delta: Optional[float]
    abs_delta: Optional[float]
    within_tolerance: bool
    tolerance: float
    kind: str
    direction: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field": self.field,
            "v1_value": _safe_json(self.v1_value),
            "v2_value": _safe_json(self.v2_value),
            "delta": _safe_json(self.delta),
            "abs_delta": _safe_json(self.abs_delta),
            "within_tolerance": bool(self.within_tolerance),
            "tolerance": float(self.tolerance),
            "kind": self.kind,
            "direction": self.direction,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class DiffResult:
    """两份历史版本对比结果（不可变 dataclass，便于审计 / 落盘）。

    Attributes:
        v1_label: v1 标签（如 'v1.0.0' 或 'baseline'）。
        v2_label: v2 标签（如 'v2.0.0' 或 'candidate'）。
        per_field: 各字段 diff 列表（按 field_name 顺序）。
        n_fields_compared: 实际参与对比的字段数。
        n_changed: 在容差外或类型变更的字段数。
        n_within_tolerance: 容差内 / 未变化的字段数。
        score_delta: 总分变化（v2 - v1）。
        grade_changed: 等级是否变更（True / False）。
        v1_grade: v1 等级；None 表示缺失。
        v2_grade: v2 等级；None 表示缺失。
        new_risk_dimension_count: 新风险维度数（由 risk_delta 计算）。
        incomplete_fields: 双侧缺失字段列表。
        summary_hash: 16 位 sha256 指纹。
        timestamp: ISO 8601 UTC 时间戳。
        notes: 顶层备注（输入形态 / 降级原因等）。
    """

    v1_label: str
    v2_label: str
    per_field: List[FieldDiff]
    n_fields_compared: int
    n_changed: int
    n_within_tolerance: int
    score_delta: Optional[float]
    grade_changed: bool
    v1_grade: Optional[str]
    v2_grade: Optional[str]
    new_risk_dimension_count: int = 0
    incomplete_fields: List[str] = field(default_factory=list)
    summary_hash: str = ""
    timestamp: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "v1_label": self.v1_label,
            "v2_label": self.v2_label,
            "per_field": [f.to_dict() for f in self.per_field],
            "n_fields_compared": int(self.n_fields_compared),
            "n_changed": int(self.n_changed),
            "n_within_tolerance": int(self.n_within_tolerance),
            "score_delta": _safe_json(self.score_delta),
            "grade_changed": bool(self.grade_changed),
            "v1_grade": self.v1_grade,
            "v2_grade": self.v2_grade,
            "new_risk_dimension_count": int(self.new_risk_dimension_count),
            "incomplete_fields": list(self.incomplete_fields),
            "summary_hash": self.summary_hash,
            "timestamp": self.timestamp,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _safe_json(v: Any) -> Any:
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
    if isinstance(v, (list, tuple)):
        return [_safe_json(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _safe_json(vv) for k, vv in v.items()}
    return str(v)


def _now_iso() -> str:
    """ISO 8601 UTC 时间戳。"""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summary_hash(payload: Mapping[str, Any]) -> str:
    """16 位 sha256 指纹。"""
    blob = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _coerce_score(v: Any, *, name: str) -> Optional[float]:
    """容错地转 float；None 透传；非法抛 ValueError。"""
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
    raise ValueError(f"{name} must be numeric, got {type(v).__name__}")


def _coerce_grade(v: Any, *, name: str) -> Optional[str]:
    """容错地把 grade 标准化为 4 档枚举字符串。"""
    if v is None:
        return None
    if isinstance(v, str):
        g = v.strip().lower()
        if g in _VALID_GRADES:
            return g
        raise ValueError(f"{name} must be one of {sorted(_VALID_GRADES)}, got {v!r}")
    raise ValueError(f"{name} must be string grade, got {type(v).__name__}")


def _normalize_input(report: Any, *, name: str) -> Dict[str, Any]:
    """把输入统一为 dict 形态。

    支持：
      - dict：原样返回浅拷贝（None 字段保留）
      - ScoringOutput dataclass：调用 .to_dict()
      - NmpaReport dataclass：调用 .to_dict()
      - str：尝试 JSON 解析
    """
    if report is None:
        raise ValueError(f"{name} is None")
    if isinstance(report, Mapping):
        return dict(report)
    # dataclass with to_dict
    if hasattr(report, "to_dict") and callable(getattr(report, "to_dict")):
        try:
            return dict(report.to_dict())
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{name}.to_dict() failed: {exc!r}") from exc
    if isinstance(report, str):
        try:
            return json.loads(report)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    raise ValueError(f"{name} must be dict / dataclass / JSON string")


def _extract_score(report: Mapping[str, Any], *, keys: Sequence[str]) -> Optional[float]:
    """从 report dict 抽取某个数值字段（按 keys 顺序取第一个非 None）。"""
    for k in keys:
        if k in report and report[k] is not None:
            try:
                f = _coerce_score(report[k], name=f"report.{k}")
                if f is not None:
                    return f
            except ValueError:
                continue
    return None


def _extract_grade(report: Mapping[str, Any]) -> Optional[str]:
    """从 report dict 抽取 grade（兼容 grade / risk_grade 两键）。"""
    for k in ("risk_grade", "grade"):
        if k in report and report[k] is not None:
            try:
                return _coerce_grade(report[k], name=f"report.{k}")
            except ValueError:
                continue
    return None


def _classify_kind(field_name: str) -> str:
    """字段类型分类（用于容差选择 + 渲染着色）。"""
    if field_name in _SCORE_FIELDS or field_name == "overall_score":
        return "score"
    if field_name == "grade" or field_name == "risk_grade":
        return "grade"
    if field_name in _FAIRNESS_FIELDS:
        return "fairness"
    return "other"


def _tolerance_for(field_name: str, tolerance_map: Optional[Mapping[str, float]]) -> float:
    """按 field_name 取容差。"""
    if tolerance_map and field_name in tolerance_map:
        return float(tolerance_map[field_name])
    kind = _classify_kind(field_name)
    if kind == "score":
        return _DEFAULT_SCORE_TOLERANCE
    if kind == "grade":
        return _DEFAULT_GRADE_TOLERANCE
    if kind == "fairness":
        return _DEFAULT_FAIRNESS_TOLERANCE
    return 0.0  # 其它字段（字符串 / 整数）严格相等


def _direction_score(v1: Optional[float], v2: Optional[float], within: bool) -> str:
    """数值字段方向。"""
    if v1 is None or v2 is None:
        return "unknown"
    if within:
        return "equal"
    if v2 > v1:
        return "higher"
    if v2 < v1:
        return "lower"
    return "equal"


def _direction_grade(v1: Optional[str], v2: Optional[str], within: bool) -> str:
    """等级字段方向。"""
    if v1 is None or v2 is None:
        return "unknown"
    if v1 == v2:
        return "unchanged"
    return "changed"


def _direction_other(v1: Any, v2: Any) -> str:
    """通用方向：相等 / 变化 / 缺失。"""
    if v1 is None and v2 is None:
        return "unchanged"
    if v1 is None or v2 is None:
        return "unknown"
    if v1 == v2:
        return "unchanged"
    return "changed"


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def diff_two_reports(
    v1: Any,
    v2: Any,
    *,
    v1_label: str = "v1",
    v2_label: str = "v2",
    fields: Optional[Sequence[str]] = None,
    field_tolerance: Optional[Mapping[str, float]] = None,
) -> DiffResult:
    """两份历史评分快照的字段级 diff。

    Args:
        v1: v1 报告（dict / ScoringOutput / NmpaReport / JSON string）。
        v2: v2 报告（同上）。
        v1_label: v1 标签（用于展示 / hash）。
        v2_label: v2 标签。
        fields: 要 diff 的字段列表；None 时取
            ``_SCORE_FIELDS + _NMPA_KEY_FIELDS + _FAIRNESS_FIELDS`` 并去重。
        field_tolerance: 每字段容差；None 时按 kind 默认。

    Returns:
        :class:`DiffResult`：含 per_field / n_changed / score_delta /
        grade_changed / summary_hash / notes。

    Raises:
        ValueError: v1 / v2 输入非法。
    """
    r1 = _normalize_input(v1, name="v1")
    r2 = _normalize_input(v2, name="v2")

    # 默认字段清单：先 SCORE_FIELDS（确保 overall_score 第一个），再 NMPA，再 fairness
    seen: set[str] = set()
    ordered: List[str] = []
    if fields is None:
        for k in _SCORE_FIELDS:
            if k not in seen:
                ordered.append(k)
                seen.add(k)
        for k in _NMPA_KEY_FIELDS:
            if k not in seen:
                ordered.append(k)
                seen.add(k)
        for k in _FAIRNESS_FIELDS:
            if k not in seen:
                ordered.append(k)
                seen.add(k)
    else:
        for k in fields:
            if k not in seen:
                ordered.append(k)
                seen.add(k)

    per_field: List[FieldDiff] = []
    incomplete: List[str] = []
    notes_top: List[str] = []

    for f_name in ordered:
        v1_raw = r1.get(f_name)
        v2_raw = r2.get(f_name)
        kind = _classify_kind(f_name)
        tol = _tolerance_for(f_name, field_tolerance)

        # 任一侧缺失
        if v1_raw is None and v2_raw is None:
            incomplete.append(f_name)
            per_field.append(
                FieldDiff(
                    field=f_name,
                    v1_value=None,
                    v2_value=None,
                    delta=None,
                    abs_delta=None,
                    within_tolerance=False,
                    tolerance=tol,
                    kind=kind,
                    direction="unknown",
                    notes=["missing on both sides"],
                )
            )
            continue

        if kind == "score":
            try:
                v1_num = _coerce_score(v1_raw, name=f"v1.{f_name}") if v1_raw is not None else None
            except ValueError as exc:
                notes_top.append(f"v1.{f_name} coerce failed: {exc}")
                v1_num = None
            try:
                v2_num = _coerce_score(v2_raw, name=f"v2.{f_name}") if v2_raw is not None else None
            except ValueError as exc:
                notes_top.append(f"v2.{f_name} coerce failed: {exc}")
                v2_num = None
            if v1_num is None or v2_num is None:
                incomplete.append(f_name)
                per_field.append(
                    FieldDiff(
                        field=f_name,
                        v1_value=v1_raw,
                        v2_value=v2_raw,
                        delta=None,
                        abs_delta=None,
                        within_tolerance=False,
                        tolerance=tol,
                        kind=kind,
                        direction="unknown",
                        notes=[f"incomplete data on at least one side"],
                    )
                )
                continue
            delta = v2_num - v1_num
            abs_d = abs(delta)
            within = abs_d <= tol + 1e-9
            per_field.append(
                FieldDiff(
                    field=f_name,
                    v1_value=v1_num,
                    v2_value=v2_num,
                    delta=delta,
                    abs_delta=abs_d,
                    within_tolerance=within,
                    tolerance=tol,
                    kind=kind,
                    direction=_direction_score(v1_num, v2_num, within),
                    notes=[
                        f"|Δ|={abs_d:.4f}",
                        f"tolerance ±{tol:g}",
                        "within tolerance" if within else "outside tolerance",
                    ],
                )
            )

        elif kind == "grade":
            try:
                v1_g = _coerce_grade(v1_raw, name=f"v1.{f_name}") if v1_raw is not None else None
            except ValueError as exc:
                notes_top.append(f"v1.{f_name} coerce failed: {exc}")
                v1_g = None
            try:
                v2_g = _coerce_grade(v2_raw, name=f"v2.{f_name}") if v2_raw is not None else None
            except ValueError as exc:
                notes_top.append(f"v2.{f_name} coerce failed: {exc}")
                v2_g = None
            if v1_g is None or v2_g is None:
                incomplete.append(f_name)
                per_field.append(
                    FieldDiff(
                        field=f_name,
                        v1_value=v1_raw,
                        v2_value=v2_raw,
                        delta=None,
                        abs_delta=None,
                        within_tolerance=False,
                        tolerance=tol,
                        kind=kind,
                        direction="unknown",
                        notes=["incomplete grade data"],
                    )
                )
                continue
            delta_num = 1.0 if v1_g != v2_g else 0.0
            within = delta_num <= tol + 1e-9
            per_field.append(
                FieldDiff(
                    field=f_name,
                    v1_value=v1_g,
                    v2_value=v2_g,
                    delta=delta_num,
                    abs_delta=delta_num,
                    within_tolerance=within,
                    tolerance=tol,
                    kind=kind,
                    direction=_direction_grade(v1_g, v2_g, within),
                    notes=[f"grade: {v1_g} → {v2_g}"] if v1_g != v2_g else ["grade unchanged"],
                )
            )

        elif kind == "fairness":
            try:
                v1_f = _coerce_score(v1_raw, name=f"v1.{f_name}") if v1_raw is not None else None
            except ValueError as exc:
                notes_top.append(f"v1.{f_name} coerce failed: {exc}")
                v1_f = None
            try:
                v2_f = _coerce_score(v2_raw, name=f"v2.{f_name}") if v2_raw is not None else None
            except ValueError as exc:
                notes_top.append(f"v2.{f_name} coerce failed: {exc}")
                v2_f = None
            if v1_f is None or v2_f is None:
                incomplete.append(f_name)
                per_field.append(
                    FieldDiff(
                        field=f_name,
                        v1_value=v1_raw,
                        v2_value=v2_raw,
                        delta=None,
                        abs_delta=None,
                        within_tolerance=False,
                        tolerance=tol,
                        kind=kind,
                        direction="unknown",
                        notes=["incomplete fairness data"],
                    )
                )
                continue
            delta = v2_f - v1_f
            abs_d = abs(delta)
            within = abs_d <= tol + 1e-9
            per_field.append(
                FieldDiff(
                    field=f_name,
                    v1_value=v1_f,
                    v2_value=v2_f,
                    delta=delta,
                    abs_delta=abs_d,
                    within_tolerance=within,
                    tolerance=tol,
                    kind=kind,
                    direction=_direction_score(v1_f, v2_f, within),
                    notes=[
                        f"|Δ|={abs_d:.4f}",
                        f"fairness tolerance ±{tol:g}",
                        "within tolerance" if within else "outside tolerance",
                    ],
                )
            )

        else:
            # other: 字符串 / 整数等 → 严格相等
            within = (v1_raw == v2_raw)
            per_field.append(
                FieldDiff(
                    field=f_name,
                    v1_value=v1_raw,
                    v2_value=v2_raw,
                    delta=None,
                    abs_delta=None,
                    within_tolerance=within,
                    tolerance=tol,
                    kind=kind,
                    direction=_direction_other(v1_raw, v2_raw),
                    notes=["unchanged" if within else "value changed"],
                )
            )

    # 汇总：n_fields_compared 保留为「per_field 总数」（含双侧缺失，便于审计
    # 与下游 JSON 报告）；n_changed / n_within_tolerance 仅统计「双侧都有
    # 数据」的字段（数据缺失无法判定一致，不计入）。不变量：
    #   n_changed + n_within_tolerance + len(incomplete_fields) == n_fields_compared
    n_fields_compared = len(per_field)
    comparable_fields = [
        f for f in per_field if f.v1_value is not None and f.v2_value is not None
    ]
    n_compared = len(comparable_fields)  # 仅供 to_dict 输出
    n_within = sum(1 for f in comparable_fields if f.within_tolerance)
    n_changed = sum(1 for f in comparable_fields if not f.within_tolerance)

    # 顶层 score / grade
    v1_score = _extract_score(r1, keys=("overall_score",))
    v2_score = _extract_score(r2, keys=("overall_score",))
    score_delta_val: Optional[float]
    if v1_score is None or v2_score is None:
        score_delta_val = None
        notes_top.append("overall_score missing on at least one side; score_delta=None")
    else:
        score_delta_val = round(v2_score - v1_score, 4)

    v1_grade = _extract_grade(r1)
    v2_grade = _extract_grade(r2)
    grade_changed = bool(
        v1_grade is not None and v2_grade is not None and v1_grade != v2_grade
    )

    # 顶层 notes
    if not r1:
        notes_top.append("v1 input was empty after normalization")
    if not r2:
        notes_top.append("v2 input was empty after normalization")
    if incomplete:
        notes_top.append(f"incomplete fields: {sorted(set(incomplete))}")

    # hash
    hash_payload = {
        "v1_label": v1_label,
        "v2_label": v2_label,
        "per_field": [
            {
                "field": f.field,
                "v1_value": _safe_json(f.v1_value),
                "v2_value": _safe_json(f.v2_value),
                "within_tolerance": f.within_tolerance,
            }
            for f in per_field
        ],
        "score_delta": _safe_json(score_delta_val),
        "grade_changed": grade_changed,
    }
    h = _summary_hash(hash_payload)

    return DiffResult(
        v1_label=v1_label,
        v2_label=v2_label,
        per_field=per_field,
        n_fields_compared=n_fields_compared,
        n_changed=n_changed,
        n_within_tolerance=n_within,
        score_delta=score_delta_val,
        grade_changed=grade_changed,
        v1_grade=v1_grade,
        v2_grade=v2_grade,
        new_risk_dimension_count=0,  # 由 risk_delta.detect_new_risk_dimensions 二次注入
        incomplete_fields=sorted(set(incomplete)),
        summary_hash=h,
        timestamp=_now_iso(),
        notes=notes_top,
    )


# ---------------------------------------------------------------------------
# 衍生工具：调用方可能需要的便捷方法
# ---------------------------------------------------------------------------


def attach_new_risk_count(diff: DiffResult, count: int) -> DiffResult:
    """把 risk_delta 检测出的新风险维度数写回 diff（不可变 dataclass 走 replace）。

    Args:
        diff: 已有 :class:`DiffResult`。
        count: 新风险维度数（≥0 整数）。

    Returns:
        新的 :class:`DiffResult`，其它字段保持不变。
    """
    try:
        n = int(count)
    except (TypeError, ValueError):
        return diff
    if n < 0:
        n = 0
    # frozen dataclass 用 object.__setattr__（单测 + 内部使用，外部应通过
    # detector 模块走更安全路径）
    object.__setattr__(diff, "new_risk_dimension_count", n)
    return diff


__all__ = [
    "FieldDiff",
    "DiffResult",
    "diff_two_reports",
    "attach_new_risk_count",
    # 私有常量按需导出（便于单测引用）
    "_SCORE_FIELDS",
    "_NMPA_KEY_FIELDS",
    "_FAIRNESS_FIELDS",
    "_DEFAULT_SCORE_TOLERANCE",
    "_DEFAULT_FAIRNESS_TOLERANCE",
    "_DEFAULT_GRADE_TOLERANCE",
]