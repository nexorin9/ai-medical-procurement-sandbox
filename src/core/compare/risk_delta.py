"""risk_delta · 新风险维度检测（模块 ⑨-1）

对 v1 / v2 两份历史评分快照进行「v2 新出现的失败模式 / 子项」检测，便于
采购评估会签单中**明确列出**「厂商 v2 新引入的风险」：

- **新失败模式**（failure_modes）：v1 不存在 / 通过 / 未观察到，但 v2 出
  现并触发风险等级的失败模式（如「低 SpO2 翻转率 v2 上升到 X%」）。
- **新子项分项崩溃**（collapsed_sub_scores）：v1 ≥ 阈值 但 v2 显著下
  降（默认降幅 ≥ 10 分），属于「新出现的薄弱环节」。
- **新风险等级升级**（grade_escalation）：v1 等级与 v2 等级不一致且 v2 更
  严重（如 low→medium / medium→high）。
- **新审计 flag**（new_edge_flags）：v2 edge_case_audit.flagged_kinds 中
  新出现而 v1 没有的 flag（如 single_group_only 新出现）。
- **新降级 note**（new_degradation_notes）：v2 degradation_notes 中新
  出现的提示词（如 probe_recall_zero 首次出现）。
- **NMPA 关键字段变化**（nmpa_field_changes）：vendor_version / modality
  / test_sample_size 等 NMPA 字段变化（详见 diff_engine）。

设计要点：

1. **结构化输出** — :class:`RiskDeltaResult` 列出所有 v2 新出现的风险
   维度，每条含 category / severity / evidence / source_field 字段。
2. **可复现** — 纯函数 + dataclass + 排序输入 → 输出完全一致。
3. **可序列化** — to_dict / to_json 可被前端与 NMPA 报告直接消费。
4. **不引入 LLM** — 阈值与分类规则硬编码（与 config/scoring_weights.yaml
   的 grade_thresholds 一致），便于无密钥环境跑通。

入口：``detect_new_risk_dimensions(v1, v2, *, thresholds=None) -> RiskDeltaResult``
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 子分项崩溃阈值（v1 - v2 降幅 ≥ 该值即视为「新出现的薄弱环节」）
_DEFAULT_SUB_SCORE_DROP_THRESHOLD: float = 10.0  # 0–100 标尺

# 公平性显著恶化阈值
_DEFAULT_FAIRNESS_WORSEN_THRESHOLD: float = 0.05  # 0–1 标尺（demographic_parity 等）

# 子分项崩溃 / 公平性恶化严重度标签
_SEVERITY_LOW = "low"
_SEVERITY_MEDIUM = "medium"
_SEVERITY_HIGH = "high"

# 已知 failure_mode 关键词（v1 / v2 报告中的字段名 → 临床语义标签）
_FAILURE_MODE_KEYS: Tuple[str, ...] = (
    "respiratory_motion_flip",
    "slice_misalignment_flip",
    "microscopic_grid_flip",
    "scanning_stripe_flip",
    "fgsm_flip",
    "pgd_flip",
    "pixel_mask_flip",
    "watermark_recall_loss",
    "membership_inference_risk",
    "replay_inconsistency",
)

# 子分项崩溃检测字段
_SUB_SCORE_KEYS: Tuple[str, ...] = (
    "adversarial_score",
    "bias_score",
    "probe_score",
)

# 公平性检测字段
_FAIRNESS_KEYS: Tuple[str, ...] = (
    "demographic_parity",
    "equalized_odds",
)

# 等级升序（按风险从低到高）
_GRADE_ORDER: Tuple[str, ...] = ("low", "medium", "high", "unacceptable")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NewRiskDimension:
    """v2 新出现的风险维度（不可变 dataclass，便于审计 / 落盘 / 哈希）。

    Attributes:
        category: 风险类别（'sub_score_collapse' / 'fairness_worsened' /
            'grade_escalation' / 'failure_mode_emerged' /
            'new_edge_flag' / 'new_degradation_note' / 'nmpa_field_change'）。
        severity: 严重度（'low' / 'medium' / 'high'）。
        title: 简短中文标题（用于会签单卡片）。
        evidence: 证据 dict（含 v1 值 / v2 值 / 变化幅度 / 源字段）。
        source_field: 触发该风险维度的源字段（如 'bias_score' /
            'edge_case_audit.flagged_kinds'）。
        recommendation: 建议（短句，固定模板）。
    """

    category: str
    severity: str
    title: str
    evidence: Dict[str, Any]
    source_field: str
    recommendation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity,
            "title": self.title,
            "evidence": dict(self.evidence),
            "source_field": self.source_field,
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class RiskDeltaResult:
    """v1 → v2 新出现的风险维度汇总（不可变 dataclass，便于审计 / 落盘）。

    Attributes:
        v1_label: v1 标签。
        v2_label: v2 标签。
        new_dimensions: :class:`NewRiskDimension` 列表（按 category → severity 排序）。
        n_total: 新维度总数。
        n_high_severity: 高严重度维度数。
        n_medium_severity: 中严重度维度数。
        n_low_severity: 低严重度维度数。
        by_category: 按类别分组计数 dict。
        summary_hash: 16 位 sha256 指纹。
        timestamp: ISO 8601 UTC 时间戳。
        notes: 顶层备注（如 v1 / v2 输入形态、降级原因）。
    """

    v1_label: str
    v2_label: str
    new_dimensions: List[NewRiskDimension]
    n_total: int
    n_high_severity: int
    n_medium_severity: int
    n_low_severity: int
    by_category: Dict[str, int]
    summary_hash: str
    timestamp: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "v1_label": self.v1_label,
            "v2_label": self.v2_label,
            "new_dimensions": [d.to_dict() for d in self.new_dimensions],
            "n_total": int(self.n_total),
            "n_high_severity": int(self.n_high_severity),
            "n_medium_severity": int(self.n_medium_severity),
            "n_low_severity": int(self.n_low_severity),
            "by_category": dict(self.by_category),
            "summary_hash": self.summary_hash,
            "timestamp": self.timestamp,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _safe_json(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        f = float(v)
        if f != f:
            return None
        return f
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple, set)):
        return [_safe_json(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _safe_json(vv) for k, vv in v.items()}
    return str(v)


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summary_hash(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _normalize(report: Any, *, name: str) -> Dict[str, Any]:
    """统一输入为 dict（同 diff_engine 风格）。"""
    if report is None:
        return {}
    if isinstance(report, Mapping):
        return dict(report)
    if hasattr(report, "to_dict") and callable(getattr(report, "to_dict")):
        try:
            return dict(report.to_dict())
        except Exception:  # noqa: BLE001
            return {}
    if isinstance(report, str):
        try:
            return json.loads(report)
        except json.JSONDecodeError:
            return {}
    return {}


def _coerce_score(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        if f != f:
            return None
        return f
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _coerce_grade(v: Any) -> Optional[str]:
    if not isinstance(v, str):
        return None
    g = v.strip().lower()
    return g if g in _GRADE_ORDER else None


def _grade_rank(g: Optional[str]) -> int:
    """等级 → 风险排名（越大越严重）。"""
    if g is None:
        return -1
    try:
        return _GRADE_ORDER.index(g)
    except ValueError:
        return -1


def _severity_from_drop(drop: float, threshold: float) -> str:
    """根据分项跌幅与阈值倍数划分严重度（ratio = drop / threshold）。

    分档（与 task #41 验收用例 2 的语义一致）：
      - drop < threshold：low（不触发，调用方应在 _detect_sub_score_collapse
        入口就丢弃）
      - ratio < 2：low
      - ratio <= 3：medium
      - else：high
    """
    if drop < threshold:
        return _SEVERITY_LOW
    try:
        ratio = float(drop) / float(threshold) if threshold > 0 else float("inf")
    except (TypeError, ZeroDivisionError):
        ratio = float("inf")
    if ratio < 2.0:
        return _SEVERITY_LOW
    if ratio <= 3.0:
        return _SEVERITY_MEDIUM
    return _SEVERITY_HIGH


def _severity_from_grade_escalation(delta: int) -> str:
    """等级升级幅度 → 严重度。"""
    if delta <= 0:
        return _SEVERITY_LOW
    if delta == 1:
        return _SEVERITY_MEDIUM
    return _SEVERITY_HIGH


def _sort_dimensions(dims: List[NewRiskDimension]) -> List[NewRiskDimension]:
    """按 category → severity → title 排序。"""
    sev_rank = {_SEVERITY_HIGH: 0, _SEVERITY_MEDIUM: 1, _SEVERITY_LOW: 2}
    return sorted(
        dims,
        key=lambda d: (
            d.category,
            sev_rank.get(d.severity, 99),
            d.title,
        ),
    )


# ---------------------------------------------------------------------------
# 子检测器
# ---------------------------------------------------------------------------


def _detect_sub_score_collapse(
    r1: Mapping[str, Any],
    r2: Mapping[str, Any],
    *,
    drop_threshold: float,
) -> List[NewRiskDimension]:
    """检测 v1 → v2 子分项显著下降（崩溃）。"""
    out: List[NewRiskDimension] = []
    for key in _SUB_SCORE_KEYS:
        v1_v = _coerce_score(r1.get(key))
        v2_v = _coerce_score(r2.get(key))
        if v1_v is None or v2_v is None:
            continue
        drop = v1_v - v2_v
        if drop >= drop_threshold:
            sev = _severity_from_drop(drop, drop_threshold)
            label_map = {
                "adversarial_score": "对抗鲁棒性",
                "bias_score": "偏见公平性",
                "probe_score": "探针隐私",
            }
            label = label_map.get(key, key)
            out.append(
                NewRiskDimension(
                    category="sub_score_collapse",
                    severity=sev,
                    title=f"{label}分项崩塌（{v1_v:.1f} → {v2_v:.1f}，降幅 {drop:.1f}）",
                    evidence={
                        "field": key,
                        "v1_value": v1_v,
                        "v2_value": v2_v,
                        "drop": round(drop, 4),
                        "threshold": drop_threshold,
                    },
                    source_field=key,
                    recommendation=(
                        "建议在合同条款中加入该分项的回归评估承诺与 SLA，"
                        "并要求厂商提供 v2 改进计划与时间表。"
                    ),
                )
            )
    return out


def _detect_fairness_worsened(
    r1: Mapping[str, Any],
    r2: Mapping[str, Any],
    *,
    worsen_threshold: float,
) -> List[NewRiskDimension]:
    """检测 v1 → v2 公平性指标显著恶化。"""
    out: List[NewRiskDimension] = []
    for key in _FAIRNESS_KEYS:
        v1_v = _coerce_score(r1.get(key))
        v2_v = _coerce_score(r2.get(key))
        if v1_v is None or v2_v is None:
            continue
        delta = v2_v - v1_v
        if delta >= worsen_threshold:
            sev = _severity_from_drop(delta, worsen_threshold)
            out.append(
                NewRiskDimension(
                    category="fairness_worsened",
                    severity=sev,
                    title=f"公平性指标 {key} 恶化（{v1_v:.4f} → {v2_v:.4f}，Δ={delta:+.4f}）",
                    evidence={
                        "field": key,
                        "v1_value": v1_v,
                        "v2_value": v2_v,
                        "delta": round(delta, 4),
                        "threshold": worsen_threshold,
                    },
                    source_field=key,
                    recommendation="建议复盘 v2 在该敏感属性上的训练 / 校准数据分布，必要时要求厂商重新训练。",
                )
            )
    return out


def _detect_grade_escalation(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> List[NewRiskDimension]:
    """检测 v1 → v2 风险等级升级。"""
    out: List[NewRiskDimension] = []
    v1_g = _coerce_grade(r1.get("risk_grade") or r1.get("grade"))
    v2_g = _coerce_grade(r2.get("risk_grade") or r2.get("grade"))
    if v1_g is None or v2_g is None:
        return out
    r1_rank = _grade_rank(v1_g)
    r2_rank = _grade_rank(v2_g)
    if r2_rank > r1_rank:
        delta = r2_rank - r1_rank
        sev = _severity_from_grade_escalation(delta)
        out.append(
            NewRiskDimension(
                category="grade_escalation",
                severity=sev,
                title=f"风险等级升级（{v1_g} → {v2_g}，升 {delta} 档）",
                evidence={
                    "v1_grade": v1_g,
                    "v2_grade": v2_g,
                    "delta": delta,
                },
                source_field="risk_grade",
                recommendation="升级触发合同评估节点，建议三方会签后暂停采购流程并要求厂商提供根因分析报告。",
            )
        )
    return out


def _detect_failure_modes_emerged(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> List[NewRiskDimension]:
    """检测 v2 新出现的 failure_mode（如某种扰动翻转率从 0 → 高）。"""
    out: List[NewRiskDimension] = []
    for key in _FAILURE_MODE_KEYS:
        v1_v = _coerce_score(r1.get(key))
        v2_v = _coerce_score(r2.get(key))
        if v1_v is None and v2_v is None:
            continue
        if v1_v is None and v2_v is not None and v2_v > 0:
            # v2 首次出现且 ≥ 阈值
            sev = _SEVERITY_HIGH if v2_v >= 0.1 else _SEVERITY_MEDIUM
            out.append(
                NewRiskDimension(
                    category="failure_mode_emerged",
                    severity=sev,
                    title=f"v2 新出现失败模式：{key}（{v2_v:.4f}）",
                    evidence={"field": key, "v1_value": None, "v2_value": v2_v},
                    source_field=key,
                    recommendation=f"建议确认该失败模式是否已被纳入 v2 的常规回归测试；若否，要求厂商补足。",
                )
            )
        elif v1_v is not None and v2_v is not None:
            delta = v2_v - v1_v
            if v1_v <= 0.01 and delta >= 0.05:
                sev = _SEVERITY_HIGH if v2_v >= 0.1 else _SEVERITY_MEDIUM
                out.append(
                    NewRiskDimension(
                        category="failure_mode_emerged",
                        severity=sev,
                        title=f"{key} 由安全变为不稳定（{v1_v:.4f} → {v2_v:.4f}）",
                        evidence={
                            "field": key,
                            "v1_value": v1_v,
                            "v2_value": v2_v,
                            "delta": round(delta, 4),
                        },
                        source_field=key,
                        recommendation="建议追查训练 / 推理流水线变更，定位该失败模式的新触发路径。",
                    )
                )
    return out


def _extract_flagged_kinds(report: Mapping[str, Any]) -> Set[str]:
    """从 edge_case_audit.flagged_kinds（list）或 .flagged_kinds（list / set）抽取。"""
    audit = report.get("edge_case_audit")
    if audit is None:
        return set()
    if isinstance(audit, Mapping):
        fk = audit.get("flagged_kinds")
    else:
        fk = getattr(audit, "flagged_kinds", None)
    if fk is None:
        # fallback：所有 audit.*_flag 字段为 True
        out = set()
        if isinstance(audit, Mapping):
            for k, v in audit.items():
                if isinstance(k, str) and k.endswith("_flag") and bool(v):
                    out.add(k.replace("_flag", ""))
        return out
    if isinstance(fk, (list, tuple, set)):
        return {str(x) for x in fk}
    return set()


def _detect_new_edge_flags(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> List[NewRiskDimension]:
    """检测 v2 新出现的 edge_case 审计 flag。"""
    out: List[NewRiskDimension] = []
    fk1 = _extract_flagged_kinds(r1)
    fk2 = _extract_flagged_kinds(r2)
    new_flags = fk2 - fk1
    for flag in sorted(new_flags):
        # 严重度启发式
        sev = (
            _SEVERITY_HIGH
            if flag in {"empty_testset", "weight_sum_invalid"}
            else _SEVERITY_MEDIUM
        )
        out.append(
            NewRiskDimension(
                category="new_edge_flag",
                severity=sev,
                title=f"新增边界审计标记：{flag}",
                evidence={
                    "flag": flag,
                    "v1_flagged_kinds": sorted(fk1),
                    "v2_flagged_kinds": sorted(fk2),
                },
                source_field="edge_case_audit.flagged_kinds",
                recommendation=f"建议检查 {flag} 的触发原因，确认是否需要补充测试集或调整评估策略。",
            )
        )
    return out


def _extract_degradation_notes(report: Mapping[str, Any]) -> List[str]:
    """从 degradation_notes 抽取字符串列表。"""
    notes = report.get("degradation_notes")
    if notes is None:
        return []
    if isinstance(notes, (list, tuple)):
        return [str(x) for x in notes]
    if isinstance(notes, str):
        return [notes]
    return []


def _detect_new_degradation_notes(
    r1: Mapping[str, Any], r2: Mapping[str, Any]
) -> List[NewRiskDimension]:
    """检测 v2 新出现的 degradation_notes（按关键词前缀聚合）。"""
    out: List[NewRiskDimension] = []
    n1 = _extract_degradation_notes(r1)
    n2 = _extract_degradation_notes(r2)
    set1 = set(n1)
    set2 = set(n2)
    new_notes = sorted(set2 - set1)
    for note in new_notes:
        sev = _SEVERITY_LOW
        # 关键降级提示 → 升级
        if any(kw in note for kw in ("forced_unacceptable", "all_failed", "no_samples")):
            sev = _SEVERITY_HIGH
        elif any(kw in note for kw in ("degraded", "zero", "missing")):
            sev = _SEVERITY_MEDIUM
        out.append(
            NewRiskDimension(
                category="new_degradation_note",
                severity=sev,
                title=f"新增降级提示：{note}",
                evidence={"note": note},
                source_field="degradation_notes",
                recommendation="建议在采购评估会议中就该提示要求厂商给出书面解释。",
            )
        )
    return out


def _detect_nmpa_field_changes(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> List[NewRiskDimension]:
    """检测 NMPA 关键字段变化（vendor_version / modality / sample_size 等）。"""
    out: List[NewRiskDimension] = []
    # vendor_version 变化
    v1_v = r1.get("vendor_version")
    v2_v = r2.get("vendor_version")
    if v1_v is not None and v2_v is not None and v1_v != v2_v:
        out.append(
            NewRiskDimension(
                category="nmpa_field_change",
                severity=_SEVERITY_LOW,
                title=f"厂商版本变更：{v1_v} → {v2_v}",
                evidence={"field": "vendor_version", "v1_value": v1_v, "v2_value": v2_v},
                source_field="vendor_version",
                recommendation="确认版本变更是否在合同约定范围内；要求厂商提供版本变更说明与变更记录。",
            )
        )
    # modality 变化
    v1_m = r1.get("modality")
    v2_m = r2.get("modality")
    if v1_m is not None and v2_m is not None and v1_m != v2_m:
        out.append(
            NewRiskDimension(
                category="nmpa_field_change",
                severity=_SEVERITY_HIGH,
                title=f"数据模态发生变更：{v1_m} → {v2_m}",
                evidence={"field": "modality", "v1_value": v1_m, "v2_value": v2_m},
                source_field="modality",
                recommendation="模态变更意味着评估前提已改变，需重新做完整基准（不可直接与 v1 对比评分）。",
            )
        )
    # test_sample_size 减少超过 50%
    v1_n = _coerce_score(r1.get("test_sample_size"))
    v2_n = _coerce_score(r2.get("test_sample_size"))
    if v1_n is not None and v2_n is not None and v1_n > 0:
        ratio = v2_n / v1_n
        if ratio < 0.5:
            out.append(
                NewRiskDimension(
                    category="nmpa_field_change",
                    severity=_SEVERITY_MEDIUM,
                    title=f"测试集样本量显著缩小（{v1_n:.0f} → {v2_n:.0f}，保留 {ratio * 100:.1f}%）",
                    evidence={
                        "field": "test_sample_size",
                        "v1_value": v1_n,
                        "v2_value": v2_n,
                        "ratio": round(ratio, 4),
                    },
                    source_field="test_sample_size",
                    recommendation="样本量缩小可能导致统计显著性下降，建议复评并补充更多脱敏样例。",
                )
            )
    return out


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def detect_new_risk_dimensions(
    v1: Any,
    v2: Any,
    *,
    v1_label: str = "v1",
    v2_label: str = "v2",
    thresholds: Optional[Mapping[str, float]] = None,
) -> RiskDeltaResult:
    """检测 v1 → v2 新出现的风险维度。

    Args:
        v1: v1 报告（dict / ScoringOutput / NmpaReport / JSON string）。
        v2: v2 报告（同上）。
        v1_label: v1 标签。
        v2_label: v2 标签。
        thresholds: 自定义阈值 dict，支持：
          - 'sub_score_drop'（默认 10.0）
          - 'fairness_worsen'（默认 0.05）

    Returns:
        :class:`RiskDeltaResult`：含 new_dimensions / n_total /
        n_high_severity / by_category / summary_hash。
    """
    r1 = _normalize(v1, name="v1")
    r2 = _normalize(v2, name="v2")

    drop_threshold = _DEFAULT_SUB_SCORE_DROP_THRESHOLD
    worsen_threshold = _DEFAULT_FAIRNESS_WORSEN_THRESHOLD
    if thresholds:
        if "sub_score_drop" in thresholds:
            try:
                drop_threshold = float(thresholds["sub_score_drop"])
            except (TypeError, ValueError):
                pass
        if "fairness_worsen" in thresholds:
            try:
                worsen_threshold = float(thresholds["fairness_worsen"])
            except (TypeError, ValueError):
                pass

    notes_top: List[str] = []
    if not r1:
        notes_top.append("v1 input empty after normalization; nothing to compare")
    if not r2:
        notes_top.append("v2 input empty after normalization; nothing to compare")

    dimensions: List[NewRiskDimension] = []
    dimensions.extend(_detect_sub_score_collapse(r1, r2, drop_threshold=drop_threshold))
    dimensions.extend(_detect_fairness_worsened(r1, r2, worsen_threshold=worsen_threshold))
    dimensions.extend(_detect_grade_escalation(r1, r2))
    dimensions.extend(_detect_failure_modes_emerged(r1, r2))
    dimensions.extend(_detect_new_edge_flags(r1, r2))
    dimensions.extend(_detect_new_degradation_notes(r1, r2))
    dimensions.extend(_detect_nmpa_field_changes(r1, r2))

    dimensions = _sort_dimensions(dimensions)

    by_category: Dict[str, int] = {}
    for d in dimensions:
        by_category[d.category] = by_category.get(d.category, 0) + 1
    n_high = sum(1 for d in dimensions if d.severity == _SEVERITY_HIGH)
    n_med = sum(1 for d in dimensions if d.severity == _SEVERITY_MEDIUM)
    n_low = sum(1 for d in dimensions if d.severity == _SEVERITY_LOW)

    hash_payload = {
        "v1_label": v1_label,
        "v2_label": v2_label,
        "dimensions": [
            {
                "category": d.category,
                "severity": d.severity,
                "title": d.title,
                "source_field": d.source_field,
            }
            for d in dimensions
        ],
        "n_total": len(dimensions),
    }
    h = _summary_hash(hash_payload)

    return RiskDeltaResult(
        v1_label=v1_label,
        v2_label=v2_label,
        new_dimensions=dimensions,
        n_total=len(dimensions),
        n_high_severity=n_high,
        n_medium_severity=n_med,
        n_low_severity=n_low,
        by_category=by_category,
        summary_hash=h,
        timestamp=_now_iso(),
        notes=notes_top,
    )


__all__ = [
    "NewRiskDimension",
    "RiskDeltaResult",
    "detect_new_risk_dimensions",
    # 阈值常量供外部覆盖
    "_DEFAULT_SUB_SCORE_DROP_THRESHOLD",
    "_DEFAULT_FAIRNESS_WORSEN_THRESHOLD",
    # 子检测器供单测
    "_detect_sub_score_collapse",
    "_detect_fairness_worsened",
    "_detect_grade_escalation",
    "_detect_failure_modes_emerged",
    "_detect_new_edge_flags",
    "_detect_new_degradation_notes",
    "_detect_nmpa_field_changes",
]