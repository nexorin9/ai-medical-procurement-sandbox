"""report · NMPA 字段映射与多格式报告生成（核心模块 ⑦）

- ``nmpa_mapper``：映射到 NMPA《人工智能医疗器械注册审查指导原则》字段
- ``pdf_renderer``：reportlab 渲染 PDF
- ``docx_renderer``：python-docx 渲染 docx
- ``json_exporter``：结构化 JSON + 审计 log
- ``fix_suggester``：规则 + LLM 润色的修复建议
- ``pipeline``：端到端报告生成
"""

from __future__ import annotations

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
from .pdf_renderer import (
    render_pdf_report,
    write_pdf_report,
)
from .docx_renderer import (
    render_docx_report,
    write_docx_report,
)
from .fix_suggester import (
    PRIORITY_P0,
    PRIORITY_P1,
    PRIORITY_P2,
    PRIORITY_P3,
    PRIORITY_P4,
    SUGGESTION_TYPE_CONTRACT_CLAUSE,
    SUGGESTION_TYPE_DOCUMENTATION,
    SUGGESTION_TYPE_FAIRNESS_REMEDIATION,
    SUGGESTION_TYPE_INSUFFICIENT_DATA,
    SUGGESTION_TYPE_MONITORING,
    SUGGESTION_TYPE_PROBE_PRIVACY,
    SUGGESTION_TYPE_PROBE_WATERMARK,
    SUGGESTION_TYPE_RE_EVALUATION,
    SUGGESTION_TYPE_REJECT_PURCHASE,
    SUGGESTION_TYPE_RESTRICT_SCOPE,
    SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
    Suggestion,
    finalize_suggestions,
    generate_fix_suggestions,
    summary_hash as suggestions_summary_hash,
    validate_suggestions,
    write_suggestions_json,
)
from .pipeline import (
    FullNmpaReportPackage,
    SIGNATURE_COLUMNS,
    build_pipeline_history,
    export_nmpa_full_package,
    render_full_nmpa_report,
    render_full_nmpa_report_to_dir,
)

__all__ = [
    "NmpaReport",
    "map_to_nmpa_fields",
    "render_nmpa_dict",
    "write_nmpa_json",
    "render_pdf_report",
    "write_pdf_report",
    "render_docx_report",
    "write_docx_report",
    "AuditLogEntry",
    "AuditLogChain",
    "build_audit_entry",
    "build_audit_log",
    "export_nmpa_json",
    "export_full_nmpa_package",
    "verify_audit_chain",
    "write_audit_log",
    "write_nmpa_report_json",
    # fix_suggester（任务 #33）
    "Suggestion",
    "generate_fix_suggestions",
    "finalize_suggestions",
    "write_suggestions_json",
    "validate_suggestions",
    "suggestions_summary_hash",
    "PRIORITY_P0",
    "PRIORITY_P1",
    "PRIORITY_P2",
    "PRIORITY_P3",
    "PRIORITY_P4",
    "SUGGESTION_TYPE_REJECT_PURCHASE",
    "SUGGESTION_TYPE_RESTRICT_SCOPE",
    "SUGGESTION_TYPE_ROBUSTNESS_AUDIT",
    "SUGGESTION_TYPE_FAIRNESS_REMEDIATION",
    "SUGGESTION_TYPE_PROBE_WATERMARK",
    "SUGGESTION_TYPE_PROBE_PRIVACY",
    "SUGGESTION_TYPE_CONTRACT_CLAUSE",
    "SUGGESTION_TYPE_RE_EVALUATION",
    "SUGGESTION_TYPE_MONITORING",
    "SUGGESTION_TYPE_DOCUMENTATION",
    "SUGGESTION_TYPE_INSUFFICIENT_DATA",
    # pipeline（任务 #34）
    "FullNmpaReportPackage",
    "SIGNATURE_COLUMNS",
    "build_pipeline_history",
    "render_full_nmpa_report",
    "render_full_nmpa_report_to_dir",
    "export_nmpa_full_package",
]
