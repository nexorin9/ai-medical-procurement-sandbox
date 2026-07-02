"""pipeline · NMPA 报告端到端 pipeline（核心模块⑦ 任务 #34）

把 :class:`scoring.pipeline.ScoringOutput` → :class:`NmpaReport` 字段映射
→ PDF / docx / JSON / 修复建议 + 全流程审计 log **一次跑通**。

设计要点：

1. **统一入口** — ``render_full_nmpa_report`` 接收 :class:`ScoringOutput`
   + 候选模型规格 + 测试集样本 + 测试人/机构上下文；按依赖顺序串接
   ``map_to_nmpa_fields`` → ``render_pdf_report`` → ``render_docx_report``
   → ``export_full_nmpa_package`` → :func:`report.fix_suggester`。
2. **时间戳一致性** — PDF / docx / JSON / audit_log / 修复建议摘要统一使
   用单一 ``timestamp``（ISO 8601 UTC+8）；下游审计 / 飞检材料对账时
   可在多个产物之间用同一字段做交叉定位。
3. **签字位留白** — 端到端输出后 PDF / docx 必然含三栏签字位（信息科 /
   医务 / 法务）；三格式都引用同一 ``NmpaReport.audit_trail_hash``。
4. **零 LLM 路径** — 修复建议默认走规则模板（任务 #33 风格）；调用方可
   注入 ``llm_polish_fn`` 启用润色，但**不**参与决策链。
5. **可空场景** — ``scoring_output=None`` 或缺关键字段时仍返回降级
   NmpaReport（unacceptable + insufficient_data），便于「今天没跑出结
   果」的可追溯性。
6. **审计 trail** — :func:`build_pipeline_history` 把 ScoringOutput 关键
   字段拆为 ``(step, input, output)`` 三元组序列；:func:`verify_audit_chain`
   自动校验链式 hash 连续性。

入口：

* :func:`render_full_nmpa_report` — 返回 ``FullNmpaReportPackage``（含 3
  份文件路径 + 修复建议 + 审计摘要 + 字段顺序）
* :func:`render_full_nmpa_report_to_dir` — 同上 + 落盘
* :func:`build_pipeline_history` — 从 :class:`ScoringOutput` 构造 audit log
  pipeline_history 序列
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..bias.runner import ModelSpec as _BiasModelSpec
from .docx_renderer import render_docx_report, write_docx_report
from .fix_suggester import (
    Suggestion,
    finalize_suggestions,
    generate_fix_suggestions,
    write_suggestions_json,
)
from .json_exporter import (
    AuditLogChain,
    AuditLogEntry,
    build_audit_entry,
    build_audit_log,
    export_full_nmpa_package,
    export_nmpa_json,
    verify_audit_chain,
    write_audit_log,
    write_nmpa_report_json,
)
from .nmpa_mapper import (
    NmpaReport,
    map_to_nmpa_fields,
    render_nmpa_dict,
    write_nmpa_json,
)
from .pdf_renderer import render_pdf_report, write_pdf_report

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 默认时区偏移（UTC+8，与 nmpa_mapper / json_exporter 一致）
_DEFAULT_TZ_OFFSET_HOURS = 8


# 端到端输出三件套文件名
_DEFAULT_PDF_NAME = "nmpa_report.pdf"
_DEFAULT_DOCX_NAME = "nmpa_report.docx"
_DEFAULT_JSON_NAME = "nmpa_report.json"
_DEFAULT_AUDIT_NAME = "audit_log.jsonl"
_DEFAULT_SUGGESTIONS_NAME = "fix_suggestions.json"


# 审计 log 步骤白名单（与 json_exporter 共享语义，重复定义便于本地引用）
_PIPELINE_HISTORY_STEPS: Tuple[str, ...] = (
    "config_loaded",
    "datasets_loaded",
    "adversarial_run",
    "bias_run",
    "probe_run",
    "scoring_aggregated",
    "grade_assigned",
    "attribution_computed",
    "baseline_compared",
    "nmpa_mapped",
    "report_exported",
)


# 三栏签字位（与 PDF / docx 渲染端一致；这里仅作字符串常量便于外部引用）
SIGNATURE_COLUMNS: Tuple[str, ...] = ("信息科", "医务科", "法务合规")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class FullNmpaReportPackage:
    """端到端 NMPA 报告包（含 PDF / docx / JSON / 修复建议 / 审计摘要）。

    Attributes:
        nmpa_report: 字段映射后的 :class:`NmpaReport`（单一真源，三格式共享）。
        pdf_bytes / docx_bytes / json_text: 三种格式的二进制 / 文本内容。
        pdf_path / docx_path / json_path / audit_path / suggestions_path: 落盘路径（若已写入）。
        suggestions: 修复建议列表（按优先级排序）。
        audit_chain: 审计 log 链（链式 hash 连续）。
        audit_is_valid: 审计链是否通过 :func:`verify_audit_chain` 校验。
        timestamp: 统一时间戳（与 NmpaReport 共享）。
        pipeline_history: 步骤字典序列（用于 build_audit_log / 外部回溯）。
        output_dir: 落盘目录（仅在调用 :func:`render_full_nmpa_report_to_dir` 时非空）。
    """

    nmpa_report: NmpaReport
    pdf_bytes: bytes
    docx_bytes: bytes
    json_text: str
    pdf_path: Optional[Path] = None
    docx_path: Optional[Path] = None
    json_path: Optional[Path] = None
    audit_path: Optional[Path] = None
    suggestions_path: Optional[Path] = None
    suggestions: List[Suggestion] = field(default_factory=list)
    audit_chain: Optional[AuditLogChain] = None
    audit_is_valid: bool = True
    timestamp: str = ""
    pipeline_history: List[Dict[str, Any]] = field(default_factory=list)
    output_dir: Optional[Path] = None

    def to_dict(self) -> Dict[str, Any]:
        """摘要输出（不展开三份二进制内容；便于 JSON 序列化）。"""
        return {
            "timestamp": self.timestamp,
            "field_order": list(self.nmpa_report.field_order),
            "schema_version": self.nmpa_report.schema_version,
            "language": self.nmpa_report.language,
            "grade": self.nmpa_report.fields.get("risk_grade"),
            "overall_score": self.nmpa_report.fields.get("overall_score"),
            "audit_trail_hash": self.nmpa_report.fields.get("audit_trail_hash"),
            "n_suggestions": len(self.suggestions),
            "n_audit_entries": len(self.audit_chain) if self.audit_chain else 0,
            "audit_is_valid": bool(self.audit_is_valid),
            "pdf_path": str(self.pdf_path) if self.pdf_path else None,
            "docx_path": str(self.docx_path) if self.docx_path else None,
            "json_path": str(self.json_path) if self.json_path else None,
            "audit_path": str(self.audit_path) if self.audit_path else None,
            "suggestions_path": str(self.suggestions_path) if self.suggestions_path else None,
            "output_dir": str(self.output_dir) if self.output_dir else None,
        }


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _now_iso(tz_offset_hours: int = _DEFAULT_TZ_OFFSET_HOURS) -> str:
    """ISO 8601 UTC+8 时间戳（与 nmpa_mapper / json_exporter 默认一致）。"""
    tz = _dt.timezone(_dt.timedelta(hours=tz_offset_hours))
    return _dt.datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S%z")


def _coerce_model_spec(model_spec: Any) -> Any:
    """若 model_spec 为 Mapping / None → 转为 BiasModelSpec；否则透传。

    允许调用方直接传 dict（测试便利）；不修改原始 model_spec。
    """
    if model_spec is None:
        # 兜底：构造一个 minimal ModelSpec，避免 vendor 字段缺失
        return _BiasModelSpec(
            model_id="unknown-model",
            description="unknown | v0.0.0 | no spec provided",
            sensitive_bias=0.0,
        )
    if isinstance(model_spec, Mapping):
        return _BiasModelSpec(
            model_id=str(model_spec.get("model_id", "unknown-model")),
            description=str(
                model_spec.get("description")
                or f"{model_spec.get('model_id', 'unknown')} | v0.0.0"
            ),
            sensitive_bias=float(model_spec.get("sensitive_bias", 0.0) or 0.0),
        )
    return model_spec


def _attribution_to_dict(attribution: Any) -> Optional[Dict[str, Any]]:
    """从 ScoringOutput.attribution 抽出可序列化的 dict（供 PDF / docx 渲染端）。"""
    if attribution is None:
        return None
    if isinstance(attribution, Mapping):
        return dict(attribution)
    to_dict = getattr(attribution, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception as exc:  # noqa: BLE001
            logger.warning("attribution.to_dict() failed: %r", exc)
            return None
    # 兜底：直接 str()
    return {"raw": str(attribution)}


def _risk_explanation_from_attribution(
    attribution: Optional[Mapping[str, Any]],
    sub_scores: Mapping[str, Any],
) -> str:
    """根据 attribution + sub_scores 拼一段「风险来源说明」中文文本。

    用作 PDF / docx 渲染的 risk_explanation 字段；优先归因 top feature 的
    中文标签，否则给出 sub_score 偏低项的兜底说明。
    """
    parts: List[str] = []
    if attribution:
        feats = attribution.get("top_features")
        if isinstance(feats, list) and feats:
            for f in feats[:3]:
                if isinstance(f, Mapping):
                    name = str(f.get("name") or f.get("feature") or "").strip()
                    if name:
                        parts.append(name)
        else:
            feats_dict = attribution.get("features") or attribution.get("attributions")
            if isinstance(feats_dict, Mapping):
                for k in list(feats_dict.keys())[:3]:
                    parts.append(str(k))
    if not parts:
        # 兜底：列出 < 60 的子分项
        for k, v in sub_scores.items():
            if v is None:
                continue
            try:
                vf = float(v)
            except (TypeError, ValueError):
                continue
            if vf < 60.0:
                parts.append(f"{k}={vf:.1f}")
    if not parts:
        return "暂无显著归因特征；建议结合边缘审计记录与 baseline diff 综合判断。"
    return "风险主要来自：" + "、".join(parts) + "。"


# ---------------------------------------------------------------------------
# 内部：构造 pipeline_history（供 audit log 序列化）
# ---------------------------------------------------------------------------


def _scoring_summary_for_audit(scoring_output: Any) -> Dict[str, Any]:
    """把 ScoringOutput 收缩成稳定、可哈希的 audit summary dict。"""
    if scoring_output is None:
        return {"empty": True}
    if isinstance(scoring_output, Mapping):
        return {
            "score": scoring_output.get("score"),
            "grade": scoring_output.get("grade"),
            "sub_scores": dict(scoring_output.get("sub_scores") or {}),
            "benchmark_summary_hash": scoring_output.get("benchmark_summary_hash"),
        }
    return {
        "score": getattr(scoring_output, "score", None),
        "grade": getattr(scoring_output, "grade", None),
        "sub_scores": dict(getattr(scoring_output, "sub_scores", {}) or {}),
        "benchmark_summary_hash": getattr(scoring_output, "benchmark_summary_hash", ""),
    }


def _extract_probe_payload(scoring_output: Any) -> Dict[str, Any]:
    """从 ScoringOutput 抽取 probe_payload（用于 fix_suggester 上下文）。"""
    if scoring_output is None:
        return {}
    degradation = []
    if isinstance(scoring_output, Mapping):
        degradation = list(scoring_output.get("degradation_notes") or [])
    else:
        degradation = list(getattr(scoring_output, "degradation_notes", []) or [])
    return {
        "watermark_recall": 0.0 if any("probe_recall_zero" in n for n in degradation) else None,
        "mi_score": None,
        "replay_consistency": None,
    }


def _extract_bias_metrics(scoring_output: Any) -> Dict[str, Any]:
    """从 ScoringOutput 抽取 fairness 指标。"""
    if scoring_output is None:
        return {}
    if isinstance(scoring_output, Mapping):
        agg = scoring_output.get("aggregation") or {}
    else:
        agg = getattr(scoring_output, "aggregation", None)
    if not isinstance(agg, Mapping):
        return {}
    # scoring pipeline 不直接输出 demographic_parity / equalized_odds 顶层
    # 字段（藏在 bias_metrics_payload → degradation_notes 里）。这里返回
    # 空 dict，由 fix_suggester 走 sub_score_below 路径。
    return {}


def _extract_baseline_diff(scoring_output: Any) -> Dict[str, Any]:
    """从 ScoringOutput 抽取 baseline_diff summary。"""
    if scoring_output is None:
        return {}
    if isinstance(scoring_output, Mapping):
        bd = scoring_output.get("baseline_diff") or {}
    else:
        bd = getattr(scoring_output, "baseline_diff", None)
    if not isinstance(bd, Mapping):
        return {}
    return {
        "n_outside_tolerance": bd.get("n_outside_tolerance", 0),
        "overall_match": bd.get("overall_match"),
    }


def build_pipeline_history(
    scoring_output: Any,
    *,
    model_spec: Any,
    samples: Sequence[Any],
    modality: str,
    extra_inputs: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """从 :class:`ScoringOutput` 构造 audit log 的 ``pipeline_history`` 序列。

    每个 step 含 ``step / input_payload / output_payload / notes``，便于
    :func:`build_audit_log` 直接消费。
    """
    samples_n = len(samples) if samples is not None else 0
    score_summary = _scoring_summary_for_audit(scoring_output)
    model_id = (
        str(getattr(model_spec, "model_id", "unknown"))
        if not isinstance(model_spec, Mapping)
        else str(model_spec.get("model_id", "unknown"))
    )
    base: List[Dict[str, Any]] = [
        {
            "step": "config_loaded",
            "input_payload": {"modality": modality, "n_samples": samples_n},
            "output_payload": {"config_loaded": True, "model_id": model_id},
            "notes": f"加载 mod={modality}, samples={samples_n}, model={model_id}",
        },
        {
            "step": "datasets_loaded",
            "input_payload": {"n_samples": samples_n},
            "output_payload": {"n_samples": samples_n, "modality": modality},
            "notes": f"已加载 {samples_n} 条脱敏样本（modality={modality}）",
        },
        {
            "step": "adversarial_run",
            "input_payload": {"n_samples": samples_n, "modality": modality},
            "output_payload": {
                "adversarial_score": (score_summary.get("sub_scores") or {}).get(
                    "adversarial_score"
                )
            },
            "notes": "对抗扰动 benchmark（4 医疗 + 3 ART 通用扰动）",
        },
        {
            "step": "bias_run",
            "input_payload": {"n_samples": samples_n, "sensitive_attr": "sex"},
            "output_payload": {
                "bias_score": (score_summary.get("sub_scores") or {}).get("bias_score")
            },
            "notes": "偏见切片（age_group / sex / comorbidity_cluster）",
        },
        {
            "step": "probe_run",
            "input_payload": {"n_samples": samples_n, "n_replay": 3},
            "output_payload": {
                "probe_score": (score_summary.get("sub_scores") or {}).get("probe_score")
            },
            "notes": "探针（watermark + MI + replay）",
        },
        {
            "step": "scoring_aggregated",
            "input_payload": {
                "sub_scores": (score_summary.get("sub_scores") or {}),
            },
            "output_payload": {
                "score": score_summary.get("score"),
                "weights": {
                    "adversarial_score": 0.4,
                    "bias_score": 0.3,
                    "probe_score": 0.3,
                },
            },
            "notes": "加权聚合（默认 0.4 / 0.3 / 0.3）",
        },
        {
            "step": "grade_assigned",
            "input_payload": {"score": score_summary.get("score")},
            "output_payload": {"grade": score_summary.get("grade")},
            "notes": "风险等级映射（低 / 中 / 高 / 不可接受）",
        },
        {
            "step": "attribution_computed",
            "input_payload": {"method": "shap+ig"},
            "output_payload": {
                "engine": getattr(
                    getattr(scoring_output, "attribution", None), "engine", "shap"
                )
                if not isinstance(scoring_output, Mapping)
                else "shap"
            },
            "notes": "归因（SHAP KernelExplainer + Integrated Gradients）",
        },
        {
            "step": "baseline_compared",
            "input_payload": {"has_vendor_baseline": False},
            "output_payload": {
                "n_outside_tolerance": (
                    (score_summary.get("baseline_diff") or {}).get("n_outside_tolerance", 0)
                    if isinstance(score_summary.get("baseline_diff"), Mapping)
                    else 0
                )
            },
            "notes": "与厂商白皮书 diff（如有）",
        },
        {
            "step": "nmpa_mapped",
            "input_payload": {
                "scoring_output_hash": score_summary.get("benchmark_summary_hash")
            },
            "output_payload": {"mapped": True, "schema_version": "nmpa-2022-65"},
            "notes": "映射到 NMPA《人工智能医疗器械注册审查指导原则》字段",
        },
        {
            "step": "report_exported",
            "input_payload": {"formats": ("pdf", "docx", "json")},
            "output_payload": {"formats": ("pdf", "docx", "json")},
            "notes": "三格式端到端导出 + 签字位 + 审计 trail",
        },
    ]
    if extra_inputs:
        # 把 extra 追加为附加 step（不破坏上述标准顺序）
        for k, v in extra_inputs.items():
            base.append(
                {
                    "step": "report_validated",
                    "input_payload": {"key": k},
                    "output_payload": {"value": str(v)[:200]},
                    "notes": f"额外上下文：{k}",
                }
            )
    return base


# ---------------------------------------------------------------------------
# 主入口：端到端 pipeline
# ---------------------------------------------------------------------------


def render_full_nmpa_report(
    scoring_output: Any,
    *,
    model_spec: Any,
    samples: Sequence[Any],
    modality: str = "text",
    data_source: Optional[str] = None,
    test_operator: str = "信息科-未指定",
    test_institution: str = "测试医院-未指定",
    vendor_baseline: Optional[Mapping[str, Any]] = None,
    timestamp: Optional[str] = None,
    language: str = "zh",
    title: Optional[str] = None,
    include_suggestions: bool = True,
    llm_polish_fn: Optional[Any] = None,
    use_llm: Optional[bool] = None,
    pipeline_history: Optional[Sequence[Mapping[str, Any]]] = None,
    operator: Optional[str] = None,
) -> FullNmpaReportPackage:
    """端到端生成 NMPA 报告包（PDF + docx + JSON + 修复建议 + 审计 log）。

    Args:
        scoring_output: :class:`scoring.pipeline.ScoringOutput` 或等价 dict。
        model_spec: 候选模型规格（兼容 :class:`bias.runner.ModelSpec` /
            Mapping / dataclass）。
        samples: 测试集样本（用于 ``test_dataset`` 摘要与 ``n_samples``）。
        modality: 数据模态（'imaging' / 'text' / 'timeseries' / 'mixed'）。
        data_source: 测试集来源文本；None 时用 mapper 内置脱敏默认。
        test_operator: 测试人（信息科 / 医务 / 法务）。
        test_institution: 测试机构（医院名称）。
        vendor_baseline: 厂商白皮书基线 dict；None 时跳过。
        timestamp: 自定义 ISO 8601 时间戳；None 时取 now_utc+8。
        language: 报告语言（'zh' / 'en'），默认 'zh'。
        title: 自定义标题（PDF / docx 共享）；None 时走默认。
        include_suggestions: 是否生成修复建议（规则 + 可选 LLM 润色）。
        llm_polish_fn: 注入的润色函数（签名 ``(summary, suggestion_type)
            -> str``）。
        use_llm: 是否启用 LLM 润色（None 时读 .env ``USE_LLM_POLISH``）。
        pipeline_history: 自定义 audit log 历史；None 时从 ``scoring_output``
            自动构建。
        operator: 审计 log 测试人（默认复用 ``test_operator``）。

    Returns:
        :class:`FullNmpaReportPackage`：含三格式字节 / 文本 + 修复建议 +
        审计链 + 摘要。
    """
    # 0) 基础归一化
    ts = timestamp if timestamp else _now_iso()
    op = operator if operator else test_operator
    spec_obj = _coerce_model_spec(model_spec)
    if samples is None:
        samples = []
    if not isinstance(samples, Sequence):
        try:
            samples = list(samples)
        except TypeError:
            samples = []

    # 1) 字段映射（核心）
    report = map_to_nmpa_fields(
        scoring_output=scoring_output,
        model_spec=spec_obj,
        samples=samples,
        modality=modality,
        data_source=data_source,
        test_operator=test_operator,
        test_institution=test_institution,
        vendor_baseline=vendor_baseline,
        timestamp=ts,
        language=language,
    )

    # 2) 准备归因 / 风险说明（PDF / docx 共享）
    attribution = _attribution_to_dict(
        getattr(scoring_output, "attribution", None)
        if not isinstance(scoring_output, Mapping)
        else scoring_output.get("attribution")
    )
    sub_scores_map: Dict[str, Any] = {}
    if isinstance(scoring_output, Mapping):
        sub_scores_map = dict(scoring_output.get("sub_scores") or {})
    else:
        sub_scores_map = dict(getattr(scoring_output, "sub_scores", {}) or {})
    risk_explanation = _risk_explanation_from_attribution(attribution, sub_scores_map)

    # 3) PDF / docx 渲染
    pdf_bytes = render_pdf_report(
        report,
        attribution=attribution,
        risk_explanation=risk_explanation,
        title=title,
    )
    docx_bytes = render_docx_report(
        report,
        attribution=attribution,
        risk_explanation=risk_explanation,
        title=title,
    )

    # 4) JSON 导出（透传 sub_scores / aggregation 摘要作 extra）
    extra: Dict[str, Any] = {}
    if isinstance(scoring_output, Mapping):
        for k in (
            "score",
            "weights",
            "aggregation",
            "grade_decision",
            "edge_case_audit",
            "degradation_notes",
            "runner_errors",
            "benchmark_summary_hash",
        ):
            v = scoring_output.get(k)
            if v is not None:
                extra[k] = v
    else:
        for k in (
            "score",
            "weights",
            "aggregation",
            "grade_decision",
            "edge_case_audit",
            "degradation_notes",
            "runner_errors",
            "benchmark_summary_hash",
        ):
            v = getattr(scoring_output, k, None)
            if v is not None:
                extra[k] = v
    json_text = export_nmpa_json(report, extra=extra)

    # 5) 修复建议（规则 + 可选 LLM 润色）
    suggestions: List[Suggestion] = []
    if include_suggestions:
        suggestions = generate_fix_suggestions(
            scoring_output=scoring_output,
            probe_payload=_extract_probe_payload(scoring_output),
            bias_metrics=_extract_bias_metrics(scoring_output),
            baseline_diff=_extract_baseline_diff(scoring_output),
            use_llm=use_llm,
            llm_polish_fn=llm_polish_fn,
            language=language,
        )
        suggestions = finalize_suggestions(suggestions)

    # 6) 审计 log：构造 history + 链式 hash
    if pipeline_history is None:
        history = build_pipeline_history(
            scoring_output,
            model_spec=spec_obj,
            samples=samples,
            modality=modality,
        )
    else:
        history = [dict(item) for item in pipeline_history]
    chain = build_audit_log(
        history,
        operator=op,
        timestamp=ts,
    )
    is_valid, _errors = verify_audit_chain(chain)

    pkg = FullNmpaReportPackage(
        nmpa_report=report,
        pdf_bytes=pdf_bytes,
        docx_bytes=docx_bytes,
        json_text=json_text,
        suggestions=suggestions,
        audit_chain=chain,
        audit_is_valid=bool(is_valid),
        timestamp=ts,
        pipeline_history=history,
    )
    logger.info(
        "full_nmpa_report_built: grade=%s score=%s n_audit=%d n_sugg=%d valid=%s",
        report.fields.get("risk_grade"),
        report.fields.get("overall_score"),
        len(chain),
        len(suggestions),
        is_valid,
    )
    return pkg


def render_full_nmpa_report_to_dir(
    scoring_output: Any,
    output_dir: Union[str, Path],
    *,
    model_spec: Any,
    samples: Sequence[Any],
    modality: str = "text",
    data_source: Optional[str] = None,
    test_operator: str = "信息科-未指定",
    test_institution: str = "测试医院-未指定",
    vendor_baseline: Optional[Mapping[str, Any]] = None,
    timestamp: Optional[str] = None,
    language: str = "zh",
    title: Optional[str] = None,
    include_suggestions: bool = True,
    llm_polish_fn: Optional[Any] = None,
    use_llm: Optional[bool] = None,
    pipeline_history: Optional[Sequence[Mapping[str, Any]]] = None,
    operator: Optional[str] = None,
    pdf_name: str = _DEFAULT_PDF_NAME,
    docx_name: str = _DEFAULT_DOCX_NAME,
    json_name: str = _DEFAULT_JSON_NAME,
    audit_name: str = _DEFAULT_AUDIT_NAME,
    suggestions_name: str = _DEFAULT_SUGGESTIONS_NAME,
) -> FullNmpaReportPackage:
    """同 :func:`render_full_nmpa_report`，额外把三格式 + 审计 log + 建议
    一次性落盘到 ``output_dir``；返回 :class:`FullNmpaReportPackage`（含路径）。
    """
    pkg = render_full_nmpa_report(
        scoring_output=scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality=modality,
        data_source=data_source,
        test_operator=test_operator,
        test_institution=test_institution,
        vendor_baseline=vendor_baseline,
        timestamp=timestamp,
        language=language,
        title=title,
        include_suggestions=include_suggestions,
        llm_polish_fn=llm_polish_fn,
        use_llm=use_llm,
        pipeline_history=pipeline_history,
        operator=operator,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / pdf_name
    docx_path = out_dir / docx_name
    json_path = out_dir / json_name
    audit_path = out_dir / audit_name
    suggestions_path = out_dir / suggestions_name

    pdf_path.write_bytes(pkg.pdf_bytes)
    docx_path.write_bytes(pkg.docx_bytes)
    json_path.write_text(pkg.json_text, encoding="utf-8")
    if pkg.audit_chain is not None:
        write_audit_log(pkg.audit_chain, audit_path)
    if pkg.suggestions:
        write_suggestions_json(pkg.suggestions, suggestions_path)

    pkg.pdf_path = pdf_path
    pkg.docx_path = docx_path
    pkg.json_path = json_path
    pkg.audit_path = audit_path
    pkg.suggestions_path = suggestions_path
    pkg.output_dir = out_dir
    logger.info(
        "full_nmpa_report_written: dir=%s pdf=%d docx=%d json=%d audit=%s",
        out_dir,
        len(pkg.pdf_bytes),
        len(pkg.docx_bytes),
        len(pkg.json_text.encode("utf-8")),
        audit_path if pkg.audit_chain else "<skipped>",
    )
    return pkg


# ---------------------------------------------------------------------------
# 便捷：从 ScoringOutput 一步落盘（Phase 4 任务 #34 自检/CLI 友好入口）
# ---------------------------------------------------------------------------


def export_nmpa_full_package(
    scoring_output: Any,
    output_dir: Union[str, Path],
    *,
    model_spec: Any,
    samples: Sequence[Any],
    modality: str = "text",
    **kwargs: Any,
) -> Dict[str, Any]:
    """一步到位的便捷入口：跑端到端 + 落盘 + 返回摘要 dict。

    与 :func:`render_full_nmpa_report_to_dir` 等价，但返回 :meth:`FullNmpaReportPackage.to_dict`
    摘要（便于 CLI / FastAPI 路由直接序列化）。
    """
    pkg = render_full_nmpa_report_to_dir(
        scoring_output=scoring_output,
        output_dir=output_dir,
        model_spec=model_spec,
        samples=samples,
        modality=modality,
        **kwargs,
    )
    return pkg.to_dict()


__all__ = [
    "FullNmpaReportPackage",
    "SIGNATURE_COLUMNS",
    "build_pipeline_history",
    "render_full_nmpa_report",
    "render_full_nmpa_report_to_dir",
    "export_nmpa_full_package",
]
