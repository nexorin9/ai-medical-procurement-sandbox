"""compare · 同一厂商历史版本对比（模块 ⑨）

- ``diff_engine``：两份 ScoringOutput / NmpaReport JSON diff
- ``risk_delta``：新风险维度检测
- ``renderer``：差异说明 HTML / docx（任务 #42）

公开 API：

- :func:`diff_two_reports`（:mod:`.diff_engine`）
- :class:`DiffResult` / :class:`FieldDiff`（:mod:`.diff_engine`）
- :func:`detect_new_risk_dimensions`（:mod:`.risk_delta`）
- :class:`RiskDeltaResult` / :class:`NewRiskDimension`（:mod:`.risk_delta`）
- :func:`attach_new_risk_count`（:mod:`.diff_engine`，便于把
  :class:`RiskDeltaResult` 的新维度数写回 :class:`DiffResult`）
"""

from __future__ import annotations

from .diff_engine import (
    DiffResult,
    FieldDiff,
    _DEFAULT_FAIRNESS_TOLERANCE,
    _DEFAULT_GRADE_TOLERANCE,
    _DEFAULT_SCORE_TOLERANCE,
    _FAIRNESS_FIELDS,
    _NMPA_KEY_FIELDS,
    _SCORE_FIELDS,
    attach_new_risk_count,
    diff_two_reports,
)
from .renderer import (
    render_diff_docx,
    render_diff_html,
    write_diff_docx,
    write_diff_html,
)
from .risk_delta import (
    NewRiskDimension,
    RiskDeltaResult,
    _DEFAULT_FAIRNESS_WORSEN_THRESHOLD,
    _DEFAULT_SUB_SCORE_DROP_THRESHOLD,
    detect_new_risk_dimensions,
)

__all__ = [
    # diff_engine
    "DiffResult",
    "FieldDiff",
    "diff_two_reports",
    "attach_new_risk_count",
    # risk_delta
    "NewRiskDimension",
    "RiskDeltaResult",
    "detect_new_risk_dimensions",
    # renderer（任务 #42）
    "render_diff_html",
    "render_diff_docx",
    "write_diff_html",
    "write_diff_docx",
    # 常量（按需）
    "_DEFAULT_SCORE_TOLERANCE",
    "_DEFAULT_FAIRNESS_TOLERANCE",
    "_DEFAULT_GRADE_TOLERANCE",
    "_DEFAULT_SUB_SCORE_DROP_THRESHOLD",
    "_DEFAULT_FAIRNESS_WORSEN_THRESHOLD",
    "_SCORE_FIELDS",
    "_NMPA_KEY_FIELDS",
    "_FAIRNESS_FIELDS",
]