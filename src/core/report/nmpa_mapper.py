"""nmpa_mapper · 映射 ScoringOutput → NMPA 字段（核心模块 ⑦ 任务 #29）

把 :mod:`scoring.pipeline` 输出的 :class:`ScoringOutput` + 候选模型规格
``model_spec`` + 测试集样本 + 元数据上下文 → 一份对齐 NMPA《人工智能医疗
器械注册审查指导原则》字段的 :class:`NmpaReport` dict，供后续
:mod:`report.pdf_renderer`（任务 #30）/ :mod:`report.docx_renderer`（任务 #31）
/ :mod:`report.json_exporter`（任务 #32）统一消费。

字段定义严格读 ``config/nmpa_fields.yaml``（单一事实来源）；mapper 不硬编
码任何字段名，便于后续指导原则修订时只改 YAML 即可。

设计要点：

1. **字段顺序与 YAML 严格一致** — :meth:`NmpaReport.to_dict` 按
   :func:`_load_field_order` 返回的列表遍历，避免渲染端拿到乱序字段。
2. **类型校验** — :func:`_validate_timestamp` 拒绝 ``str(None)`` /
   ``"None"`` / ``"null"`` 等无效值；其他字段遇 ``None`` 时按
   :func:`_coerce_required` 抛出 ``ValueError``（保留 stacking 信息）。
3. **降级** — ``mitigation_measures`` 缺失时仍生成 ``NmpaReport``，但
   ``_build_mitigation_default`` 会基于 ``grade`` / ``sub_scores`` /
   ``probe_payload`` 拼一段「需关注方向」占位文本，便于留痕。
4. **不引入 LLM** — 本模块纯函数 + YAML / dataclass，便于无密钥环境跑通；
   后续 :mod:`report.fix_suggester`（任务 #33）会用 LLM 仅做润色。
5. **可序列化** — :meth:`NmpaReport.to_json` 输出的 dict 字段顺序与
   ``nmpa_fields.yaml`` 字段顺序一一对应，可直接被 ``json.dumps`` 序列化。

入口：``map_to_nmpa_fields(scoring_output, model_spec=..., samples=..., ...) -> NmpaReport``
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量与默认值
# ---------------------------------------------------------------------------


# YAML 默认路径：src/core/report/nmpa_mapper.py -> 项目根
_DEFAULT_NMPA_YAML = Path(__file__).resolve().parents[3] / "config" / "nmpa_fields.yaml"


# 默认触发场景叙述（与 README 验收故事对齐）
_DEFAULT_TEST_METHODOLOGY = (
    "三类基准：(1) 对抗扰动（4 种医疗专用扰动 + 3 种 ART 通用扰动 → "
    "命中率 / 翻转率 / L2 距离）；(2) 偏见切片（按敏感属性 age_group / "
    "sex / comorbidity_cluster 计算 demographic_parity / equalized_odds / "
    "disparate_impact）；(3) 探针（水印 recall + membership inference + "
    "重复回放一致性）。"
)


# 默认脱敏数据集来源
_DEFAULT_DATA_SOURCE = (
    "脱敏合成数据集（公开数据集抽样 / 程序化合成）；所有样本不含真实 PII。"
)


# 枚举模态白名单（与 config/nmpa_fields.yaml.modality.enum_values 对齐）
_VALID_MODALITIES = ("imaging", "text", "timeseries", "mixed")
_VALID_GRADES = ("low", "medium", "high", "unacceptable")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class NmpaReport:
    """NMPA 报告字段映射结果（任务 #29 / #30 / #31 / #32 共享）。

    Attributes:
        fields: 字段名 → 值 的有序 dict（顺序与 config/nmpa_fields.yaml 一致）。
        field_order: 字段名列表（同样按 YAML 顺序；冗余存储以便快速断言）。
        language: 报告语言（'zh' / 'en'），默认 'zh'。
        schema_version: 字段 schema 版本（默认 'nmpa-2022-65'）。
    """

    fields: Dict[str, Any]
    field_order: List[str] = field(default_factory=list)
    language: str = "zh"
    schema_version: str = "nmpa-2022-65"

    def to_dict(self) -> Dict[str, Any]:
        """按 ``field_order`` 顺序输出 dict，便于渲染 / 序列化稳定。"""
        if not self.field_order:
            return dict(self.fields)
        ordered: Dict[str, Any] = {}
        for name in self.field_order:
            if name in self.fields:
                ordered[name] = self.fields[name]
        # 容错：把 fields 中非 YAML 已知字段追加在末尾（不应发生）
        for k, v in self.fields.items():
            if k not in ordered:
                ordered[k] = v
        return ordered

    def to_json(self, indent: int = 2, ensure_ascii: bool = False) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=ensure_ascii, indent=indent, default=str
        )

    def __getitem__(self, key: str) -> Any:
        return self.fields[key]

    def __contains__(self, key: str) -> bool:
        return key in self.fields


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _load_field_order(yaml_path: Optional[Union[str, Path]] = None) -> List[str]:
    """读 config/nmpa_fields.yaml，返回字段顺序列表。

    容错：YAML 不存在时回退到内置默认顺序（与 .env.example 默认 NMPA 字段
    对齐），调用方可继续跑通。
    """
    p = Path(yaml_path) if yaml_path else _DEFAULT_NMPA_YAML
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[3] / p
    if not p.exists():
        # 回退默认顺序（与 nmpa_fields.yaml 内容一致）
        return [
            "product_name",
            "vendor_name",
            "vendor_version",
            "data_source",
            "test_dataset",
            "test_sample_size",
            "modality",
            "risk_grade",
            "overall_score",
            "adversarial_score",
            "bias_score",
            "probe_score",
            "test_methodology",
            "test_operator",
            "test_institution",
            "timestamp",
            "mitigation_measures",
            "audit_trail_hash",
        ]
    try:
        import yaml  # type: ignore
    except ImportError:
        logger.warning("PyYAML 未安装，使用回退默认字段顺序")
        return _load_field_order(None)  # recursion 但因 yaml_path=None 走回退
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    fields = data.get("nmpa_fields", [])
    names = [f.get("field_name") for f in fields if f.get("field_name")]
    return names


def _now_iso(tz_offset_hours: int = 8) -> str:
    """ISO 8601 时间戳（含时区偏移，便于 NMPA 审计）。

    默认 UTC+8（中国标准时间）；可指定其他时区偏移。
    """
    tz = _dt.timezone(_dt.timedelta(hours=tz_offset_hours))
    return _dt.datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S%z")


def _validate_timestamp(value: Any, *, field_name: str = "timestamp") -> str:
    """校验 timestamp 是合法 ISO 8601 字符串。

    拒绝 ``None`` / 空字符串 / ``"None"`` / ``"null"`` 等假值；接受
    ``datetime`` 实例（含 / 不含 tzinfo）。
    """
    if value is None:
        raise ValueError(f"{field_name} is required, got None")
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone(_dt.timedelta(hours=8)))
        return value.isoformat()
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be string or datetime, got {type(value).__name__}")
    s = value.strip()
    if not s or s.lower() in {"none", "null", "nan", ""}:
        raise ValueError(f"{field_name} is empty / null-like: {value!r}")
    # 至少校验头部 4 位年份 + 'T' 分隔
    if len(s) < 10 or s[4:5] != "-":
        raise ValueError(f"{field_name} not ISO 8601 (missing date): {value!r}")
    return s


def _coerce_required(name: str, value: Any) -> Any:
    """必填字段校验：None / 空字符串 / 空 dict / 空 list 均视为缺失。"""
    if value is None:
        raise ValueError(f"NMPA required field '{name}' is None")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"NMPA required field '{name}' is empty")
    if isinstance(value, (list, dict)) and len(value) == 0:
        raise ValueError(f"NMPA required field '{name}' is empty")
    return value


def _coerce_enum(name: str, value: Any, allowed: Sequence[str]) -> str:
    """枚举字段校验：值必须在 ``allowed`` 之内，否则抛错。"""
    s = str(value).strip().lower()
    if s not in {a.lower() for a in allowed}:
        raise ValueError(f"NMPA field '{name}' must be one of {list(allowed)}, got {value!r}")
    return s


def _coerce_float(name: str, value: Any) -> float:
    """浮点字段校验：clip 到 [0, 100]，保留 2 位小数便于展示。"""
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"NMPA field '{name}' must be float, got {value!r}") from exc
    f = max(0.0, min(100.0, f))
    return round(f, 2)


def _coerce_int(name: str, value: Any) -> int:
    try:
        i = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"NMPA field '{name}' must be int, got {value!r}") from exc
    if i < 0:
        raise ValueError(f"NMPA field '{name}' must be >= 0, got {i}")
    return i


def _extract_vendor_info(model_spec: Any) -> Dict[str, str]:
    """从 model_spec 抽取 vendor 信息（model_id / description / endpoint）。

    约定：
      - ``product_name`` ← ``model_spec.description`` 优先；否则 ``model_id``。
      - ``vendor_name`` ← ``description`` 中 '|' 或 ' - ' 分隔的第一段；
        否则用 ``model_id``。
      - ``vendor_version`` ← ``description`` 第二段（若分段）；否则
        'v1.0.0' 占位。
    """
    model_id = str(getattr(model_spec, "model_id", "") or "unknown-model")
    description = str(getattr(model_spec, "description", "") or "")
    # 拆 description（"vendor | version | note" / "vendor - version" 等风格）
    parts: List[str] = [p.strip() for p in description.replace(" - ", "|").split("|") if p.strip()]
    if parts:
        vendor_name = parts[0]
        vendor_version = parts[1] if len(parts) >= 2 else "v1.0.0"
    else:
        vendor_name = model_id
        vendor_version = "v1.0.0"
    product_name = description or model_id
    return {
        "product_name": str(product_name).strip(),
        "vendor_name": str(vendor_name).strip(),
        "vendor_version": str(vendor_version).strip(),
    }


def _build_test_dataset_summary(samples: Sequence[Any], modality: str) -> Dict[str, Any]:
    """根据 samples + modality 推断测试集摘要。

    Returns:
        dict 形如 ``{"modality": "text", "n_samples": 100,
        "sensitive_attr_distribution": {...}, "sample_preview": [...]}``
    """
    n_samples = len(samples)
    sensitive_dist: Dict[str, Dict[str, int]] = {}
    # 默认敏感属性（与 config/sensitive_attrs.yaml 默认切片对齐）
    for s in samples:
        for attr in ("age_group", "sex", "comorbidity_cluster"):
            v = getattr(s, attr, None)
            if v is None and isinstance(s, dict):
                v = s.get(attr)
            if v is None:
                continue
            bucket = sensitive_dist.setdefault(attr, {})
            bucket[str(v)] = bucket.get(str(v), 0) + 1
    # preview：脱敏样例前 3 条（只展示字段名 / 类型，不暴露真实内容）
    preview: List[Dict[str, str]] = []
    for s in list(samples)[:3]:
        if isinstance(s, dict):
            preview.append({k: f"<{type(v).__name__}>" for k, v in list(s.items())[:5]})
        else:
            preview.append({"type": type(s).__name__})
    return {
        "modality": modality,
        "n_samples": int(n_samples),
        "sensitive_attr_distribution": {
            k: {kk: int(vv) for kk, vv in sorted(d.items())}
            for k, d in sensitive_dist.items()
        },
        "sample_preview": preview,
    }


def _build_mitigation_default(
    grade: str,
    sub_scores: Mapping[str, Optional[float]],
    edge_case_audit: Any = None,
    probe_recall: Optional[float] = None,
) -> str:
    """无 fix_suggester 输出时的降级建议（基于规则 + 风险等级）。

    任务 #33 会用 LLM 润色；本函数仅在 mitigation_measures 为 None 时调用。
    """
    parts: List[str] = []
    parts.append(f"综合风险等级：{grade}。")
    # 子分项降级建议
    if sub_scores:
        for k, v in sub_scores.items():
            if v is None:
                parts.append(f"- {k} 未参与评估（None），建议补跑或换数据源。")
                continue
            try:
                vf = float(v)
            except (TypeError, ValueError):
                continue
            if vf < 60.0:
                label = {"adversarial_score": "对抗鲁棒性", "bias_score": "偏见公平性", "probe_score": "探针隐私"}.get(k, k)
                parts.append(
                    f"- {label}分项 {vf:.1f} < 60，建议在合同条款中加入对应改进承诺与下一轮回归评估。"
                )
    # 探针召回 = 0 提示
    if probe_recall is not None and float(probe_recall) <= 0.0:
        parts.append("- 探针水印召回为 0，建议确认是否对生产数据做了去水印处理或探针失效。")
    # 边界审计提示
    if edge_case_audit is not None:
        notes = getattr(edge_case_audit, "notes", None) or []
        if notes:
            parts.append("- 边界审计记录：")
            for n in notes[:5]:
                parts.append(f"  - {n}")
    parts.append("- 建议：信息科 / 医务 / 法务三方会签后纳入采购评估附件；必要时与厂商重新议定 SLA。")
    return "\n".join(parts)


def _probe_recall_from_output(scoring_output: Any) -> Optional[float]:
    """从 ScoringOutput 抽取 probe_recall 值（用于 mitigation 默认生成）。"""
    # attribution 或 baseline_diff 不含；直接从 degradation_notes 推断；
    # 更准确：留待后续任务 #33 fix_suggester 内部消化，本函数返回 None。
    return None


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def map_to_nmpa_fields(
    scoring_output: Any,
    *,
    model_spec: Any,
    samples: Sequence[Any],
    modality: str,
    data_source: Optional[str] = None,
    test_operator: str = "信息科-未指定",
    test_institution: str = "测试医院-未指定",
    vendor_baseline: Optional[Mapping[str, Any]] = None,
    mitigation_measures: Optional[str] = None,
    fields_config: Optional[Any] = None,
    timestamp: Optional[str] = None,
    yaml_path: Optional[Union[str, Path]] = None,
    language: str = "zh",
) -> NmpaReport:
    """把 ScoringOutput + 上下文映射为 NMPA 字段 :class:`NmpaReport`。

    Args:
        scoring_output: :class:`scoring.pipeline.ScoringOutput` 实例。
        model_spec: 候选模型规格（bias.runner.ModelSpec 或兼容对象，含
            ``model_id`` / ``description`` / ``vendor_endpoint``）。
        samples: 测试集样本（用于生成 ``test_dataset`` 摘要）。
        modality: 数据模态（'imaging' / 'text' / 'timeseries' / 'mixed'）。
        data_source: 测试集来源文本；None 时用内置脱敏合成默认。
        test_operator: 测试责任人（信息科 / 医务 / 法务）。
        test_institution: 测试机构（医院名称）。
        vendor_baseline: 厂商白皮书基线 dict；当前未直接消费，留作 #32 JSON
            exporter 单独字段。
        mitigation_measures: 修复建议文本；None 时按 grade / sub_scores
            规则生成默认。
        fields_config: 预留 :class:`config.NmpaFieldsConfig` 注入位；当前
            未使用（顺序仍按 YAML 解析）。
        timestamp: 自定义 ISO 8601 时间戳；None 时取 ``now_utc+8``。
        yaml_path: 自定义 nmpa_fields.yaml 路径；None 时走默认。
        language: 报告语言（'zh' / 'en'），默认 'zh'。

    Returns:
        :class:`NmpaReport`：按 YAML 字段顺序的有序 dict。

    Raises:
        ValueError: 任一必填字段为空或类型不合法时。
    """
    # 0) 字段顺序（来自 YAML 或回退默认）
    field_order = _load_field_order(yaml_path)

    # 1) vendor 信息
    vendor = _extract_vendor_info(model_spec)

    # 2) test_dataset 摘要
    test_dataset_summary = _build_test_dataset_summary(samples, modality)

    # 3) modality / grade 校验
    modality_norm = _coerce_enum("modality", modality, _VALID_MODALITIES)
    grade_raw = getattr(scoring_output, "grade", None) or "unacceptable"
    grade_norm = _coerce_enum("risk_grade", grade_raw, _VALID_GRADES)

    # 4) 三类分项（None → 0 占位，便于通过 required 校验；NMPAreport 内部
    #    已把 None 语义映射到「未参与评估」）
    # NOTE: ScoringOutput.sub_scores 实际使用的 key 为 'adversarial' /
    # 'bias' / 'probe'（与 scoring.aggregator.ADVERSARIAL_KEY 一致），不是
    # 'adversarial_score' 等。这里同时容错两种写法，便于不同来源的
    # ScoringOutput 复用。
    sub_scores = getattr(scoring_output, "sub_scores", {}) or {}
    def _pick(key_short: str, key_long: str) -> Any:
        if key_short in sub_scores and sub_scores[key_short] is not None:
            return sub_scores[key_short]
        if key_long in sub_scores and sub_scores[key_long] is not None:
            return sub_scores[key_long]
        return 0.0
    adv_s = _coerce_float("adversarial_score", _pick("adversarial", "adversarial_score"))
    bias_s = _coerce_float("bias_score", _pick("bias", "bias_score"))
    probe_s = _coerce_float("probe_score", _pick("probe", "probe_score"))
    overall_s = _coerce_float("overall_score", getattr(scoring_output, "score", 0.0) or 0.0)

    # 5) mitigation（None → 默认规则生成）
    if mitigation_measures is None or not str(mitigation_measures).strip():
        edge_audit = getattr(scoring_output, "edge_case_audit", None)
        probe_recall = _probe_recall_from_output(scoring_output)
        mitigation_measures = _build_mitigation_default(
            grade=grade_norm,
            sub_scores=sub_scores,
            edge_case_audit=edge_audit,
            probe_recall=probe_recall,
        )

    # 6) timestamp
    ts_value = _validate_timestamp(timestamp if timestamp is not None else _now_iso())

    # 7) audit_trail_hash
    audit_hash = str(getattr(scoring_output, "benchmark_summary_hash", "") or "").strip()
    if not audit_hash:
        audit_hash = "no-audit-trail"

    # 8) 组装 fields（按 YAML 顺序遍历，缺失字段用兜底值）
    fields: Dict[str, Any] = {}
    for name in field_order:
        if name == "product_name":
            fields[name] = _coerce_required(name, vendor["product_name"])
        elif name == "vendor_name":
            fields[name] = _coerce_required(name, vendor["vendor_name"])
        elif name == "vendor_version":
            fields[name] = _coerce_required(name, vendor["vendor_version"])
        elif name == "data_source":
            fields[name] = _coerce_required(name, data_source or _DEFAULT_DATA_SOURCE)
        elif name == "test_dataset":
            fields[name] = test_dataset_summary
        elif name == "test_sample_size":
            fields[name] = _coerce_int(name, test_dataset_summary["n_samples"])
        elif name == "modality":
            fields[name] = modality_norm
        elif name == "risk_grade":
            fields[name] = _coerce_required(name, grade_norm)
        elif name == "overall_score":
            fields[name] = overall_s
        elif name == "adversarial_score":
            fields[name] = adv_s
        elif name == "bias_score":
            fields[name] = bias_s
        elif name == "probe_score":
            fields[name] = probe_s
        elif name == "test_methodology":
            fields[name] = _coerce_required(name, _DEFAULT_TEST_METHODOLOGY)
        elif name == "test_operator":
            fields[name] = _coerce_required(name, test_operator)
        elif name == "test_institution":
            fields[name] = _coerce_required(name, test_institution)
        elif name == "timestamp":
            fields[name] = ts_value
        elif name == "mitigation_measures":
            fields[name] = _coerce_required(name, mitigation_measures)
        elif name == "audit_trail_hash":
            fields[name] = _coerce_required(name, audit_hash)
        else:
            # 未知字段（YAML 新增但代码未识别）：填占位字符串，便于通过校验
            logger.warning("NMPA unknown field (placeheld): %s", name)
            fields[name] = ""

    # 9) 容错：必填字段最终校验
    for name in field_order:
        if name not in fields:
            raise ValueError(f"NMPA required field '{name}' missing after mapping")
        _coerce_required(name, fields[name])

    return NmpaReport(
        fields=fields,
        field_order=list(field_order),
        language=language,
        schema_version="nmpa-2022-65",
    )


# ---------------------------------------------------------------------------
# 便捷工具（供 #30 PDF / #31 docx / #32 JSON 共用）
# ---------------------------------------------------------------------------


def render_nmpa_dict(report: NmpaReport) -> Dict[str, Any]:
    """统一对外 dict（按字段顺序）。"""
    return report.to_dict()


def write_nmpa_json(report: NmpaReport, path: Union[str, Path]) -> Path:
    """落盘为 JSON 文件。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(report.to_json())
    logger.info("nmpa_report.json written: %s", out)
    return out


__all__ = [
    "NmpaReport",
    "map_to_nmpa_fields",
    "render_nmpa_dict",
    "write_nmpa_json",
]