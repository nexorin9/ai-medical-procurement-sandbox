"""probe · 输入探针基准

- ``watermark``：水印注入与检测
- ``membership_inference``：成员推断（MLPrivacyMeter 封装）
- ``replay``：重复回放一致性
- ``runner``：三类探针汇总为 :class:`ProbeRiskCard`
"""

from .membership_inference import (
    LossMiaConfig,
    MembershipProbeRecord,
    MembershipProbeResult,
    MockAIScorer,
    membership_inference_score,
    run_membership_inference_probe,
)
from .replay import (
    ReplayResult,
    replay_consistency,
    replay_consistency_sync,
)
from .runner import (
    ModelSpec,
    ProbeRiskCard,
    run_probe_benchmark,
    run_probe_benchmark_sync,
)
from .watermark import (
    WatermarkMetadata,
    WatermarkProbeRecord,
    WatermarkProbeResult,
    detect_watermark_recall,
    inject_watermark,
    run_watermark_probe,
)

__all__ = [
    # watermark
    "WatermarkMetadata",
    "WatermarkProbeRecord",
    "WatermarkProbeResult",
    "inject_watermark",
    "detect_watermark_recall",
    "run_watermark_probe",
    # membership inference
    "LossMiaConfig",
    "MockAIScorer",
    "MembershipProbeRecord",
    "MembershipProbeResult",
    "membership_inference_score",
    "run_membership_inference_probe",
    # replay
    "ReplayResult",
    "replay_consistency",
    "replay_consistency_sync",
    # runner
    "ModelSpec",
    "ProbeRiskCard",
    "run_probe_benchmark",
    "run_probe_benchmark_sync",
]
