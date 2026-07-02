"""scoring · 风险评分与解释（核心模块 ⑥）

- ``aggregator``：三类基准分项加权聚合（任务 #22）
- ``risk_grade``：分数到风险等级映射（任务 #22）
- ``edge_cases``：6 类边界与异常用例（任务 #23）
- ``explainer``：SHAP / Integrated Gradients 特征归因（任务 #24）
- ``baseline_compare``：与厂商白皮书对比（任务 #25）
- ``horizontal_compare``：多模型横向对比（任务 #27）
- ``pipeline``：端到端评分 pipeline（任务 #28）
"""

from __future__ import annotations

from .aggregator import (
    ADVERSARIAL_KEY,
    BIAS_KEY,
    EXPECTED_KEYS,
    PROBE_KEY,
    WEIGHT_SUM_TOLERANCE,
    AggregationResult,
    weighted_aggregate,
    weighted_aggregate_from_config,
)
from .risk_grade import (
    THRESHOLD_TOLERANCE,
    Grade,
    RiskGradeDecision,
    map_to_grade,
    map_to_grade_label,
)
from .edge_cases import (
    EMPTY_TESTSET_LABEL,
    PROBE_RECALL_ZERO_MARKER,
    PROBE_RECALL_ZERO_THRESHOLD,
    SINGLE_GROUP_MIN_DISTINCT,
    SINGLE_GROUP_WARNING_PREFIX,
    EdgeCaseAudit,
    EdgeCaseKind,
    EmptyEvaluation,
    ProbeRecallZeroFlag,
    ReproducibilityCheck,
    SingleGroupWarning,
    WeightSumInvalid,
    assert_no_insufficient_data,
    assert_no_weight_sum_invalid,
    assert_reproducible,
    build_edge_case_audit,
    downgrade_grade_if_single_group,
    handle_empty_testset,
    handle_probe_recall_zero,
    handle_single_group_only,
    handle_sub_score_none,
    handle_weight_sum_invalid,
)
from .explainer import (
    AttributionResult,
    attribution_to_risk_explanation,
    compute_attribution,
)
from .baseline_compare import (
    DEFAULT_METRIC_KEYS,
    BaselineDiff,
    MetricDiff,
    compare_with_vendor_baseline,
    render_baseline_html,
    write_baseline_html,
)
from .horizontal_compare import (
    HorizontalCompareResult,
    HorizontalModelSpec,
    ModelScoringRow,
    compare_models,
    compare_models_async,
    render_horizontal_html,
    write_horizontal_compare_json,
)
from .pipeline import (
    PipelineRunnerError,
    ScoringOutput,
    run_full_scoring,
    run_full_scoring_async,
    write_scoring_output_json,
)

__all__ = [
    # aggregator
    "ADVERSARIAL_KEY",
    "BIAS_KEY",
    "EXPECTED_KEYS",
    "PROBE_KEY",
    "WEIGHT_SUM_TOLERANCE",
    "AggregationResult",
    "weighted_aggregate",
    "weighted_aggregate_from_config",
    # risk_grade
    "THRESHOLD_TOLERANCE",
    "Grade",
    "RiskGradeDecision",
    "map_to_grade",
    "map_to_grade_label",
    # edge_cases
    "EMPTY_TESTSET_LABEL",
    "SINGLE_GROUP_WARNING_PREFIX",
    "PROBE_RECALL_ZERO_MARKER",
    "PROBE_RECALL_ZERO_THRESHOLD",
    "SINGLE_GROUP_MIN_DISTINCT",
    "EdgeCaseKind",
    "EmptyEvaluation",
    "SingleGroupWarning",
    "ProbeRecallZeroFlag",
    "WeightSumInvalid",
    "ReproducibilityCheck",
    "EdgeCaseAudit",
    "handle_empty_testset",
    "handle_single_group_only",
    "handle_probe_recall_zero",
    "handle_sub_score_none",
    "handle_weight_sum_invalid",
    "assert_reproducible",
    "build_edge_case_audit",
    "assert_no_insufficient_data",
    "assert_no_weight_sum_invalid",
    "downgrade_grade_if_single_group",
    # explainer
    "AttributionResult",
    "compute_attribution",
    "attribution_to_risk_explanation",
    # baseline_compare
    "DEFAULT_METRIC_KEYS",
    "MetricDiff",
    "BaselineDiff",
    "compare_with_vendor_baseline",
    "render_baseline_html",
    "write_baseline_html",
    # horizontal_compare
    "HorizontalModelSpec",
    "ModelScoringRow",
    "HorizontalCompareResult",
    "compare_models",
    "compare_models_async",
    "render_horizontal_html",
    "write_horizontal_compare_json",
    # pipeline
    "PipelineRunnerError",
    "ScoringOutput",
    "run_full_scoring",
    "run_full_scoring_async",
    "write_scoring_output_json",
]
