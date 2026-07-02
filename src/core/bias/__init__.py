"""bias · 偏见切片与公平性指标

- ``slicer``：按敏感属性分组
- ``fairlearn_wrapper``：demographic_parity / equalized_odds / disparate_impact
- ``visualizer``：偏见图谱 HTML
- ``runner``：端到端 benchmark（多模型横向对比）
"""

from .slicer import (
    MISSING_GROUP,
    assert_groups_balanced,
    labels_by_group,
    load_default_attributes,
    load_thresholds,
    slice_by_sensitive_attr,
)
from .fairlearn_wrapper import FairnessMetrics, compute_fairness_metrics
from .visualizer import AtlasResult, render_bias_atlas, metrics_to_atlas_dict
from .runner import (
    BiasBenchmarkResult,
    ModelBiasResult,
    ModelSpec,
    run_bias_benchmark,
    run_bias_benchmark_sync,
)

__all__ = [
    "MISSING_GROUP",
    "slice_by_sensitive_attr",
    "labels_by_group",
    "assert_groups_balanced",
    "load_default_attributes",
    "load_thresholds",
    "FairnessMetrics",
    "compute_fairness_metrics",
    "AtlasResult",
    "render_bias_atlas",
    "metrics_to_atlas_dict",
    "ModelSpec",
    "ModelBiasResult",
    "BiasBenchmarkResult",
    "run_bias_benchmark",
    "run_bias_benchmark_sync",
]
