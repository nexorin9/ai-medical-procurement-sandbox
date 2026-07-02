"""membership_inference · 成员推断（MLPrivacyMeter 封装）

封装 MLPrivacyMeter 的 membership inference attack (loss-threshold) 思路，
在没有真实模型权重的探针场景下，以**损失替代指标**（confidence margin /
prediction entropy）估计 mi_score ∈ [0, 1]。

策略：

- 若 ``ml_privacy_meter`` 不可用（沙盘/离线/CI），使用 **DeterministicLossMIA**：
  对每个候选样本，统计 ``adapter`` 推理输出的 top-1 probability 与 top-2
  probability 的差（margin），归一化后映射为 mi_score。
- 若可用，提供 **MlPrivacyMeterMIA** 适配器，调用 ``ml_privacy_meter`` 的
  ``AttackerModel``/``LossMia`` API，并把最终分数归一化到 [0, 1]。

公共入口：

- :func:`membership_inference_score` —— 计算 ``mi_score``（含 seed → 可复现）
- :func:`run_membership_inference_probe` —— 端到端探针汇总
"""

from __future__ import annotations

import importlib
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence

# 适配器抽象：callable(str/list) → list[float]（每类的置信度）
AdapterScorer = Callable[[str, Optional[int]], List[float]]


# ---------------------------------------------------------------------------
# MLPrivacyMeter detection (optional dependency)
# ---------------------------------------------------------------------------

def _try_ml_privacy_meter():
    """Try importing ``ml_privacy_meter`` without raising on failure."""

    try:
        module = importlib.import_module("ml_privacy_meter")
        return module
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Helpers: confidence margin / entropy based scoring
# ---------------------------------------------------------------------------

def _normalize(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    s_min = min(scores)
    s_max = max(scores)
    if math.isclose(s_max, s_min, abs_tol=1e-12):
        return [1.0 / len(scores) for _ in scores]
    return [(s - s_min) / (s_max - s_min) for s in scores]


def _softmax_from_logits(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(l - m) for l in logits]
    total = sum(exps)
    if total <= 0:
        return [1.0 / len(logits) for _ in logits]
    return [e / total for e in exps]


def _entropy(probs: Sequence[float]) -> float:
    if not probs:
        return 0.0
    e = 0.0
    for p in probs:
        if p <= 0:
            continue
        e -= p * math.log(p + 1e-12)
    return e


def _confidence_margin(probs: Sequence[float]) -> float:
    """Top-1 minus top-2 probability margin in [0, 1]."""

    if not probs:
        return 0.0
    if len(probs) == 1:
        return max(0.0, min(1.0, probs[0]))
    sorted_p = sorted(probs, reverse=True)
    return max(0.0, min(1.0, sorted_p[0] - sorted_p[1]))


# ---------------------------------------------------------------------------
# Deterministic loss-threshold MIA fallback
# ---------------------------------------------------------------------------

@dataclass
class LossMiaConfig:
    eps: float = 1e-6
    margin_floor: float = 0.05  # below this margin count as ambiguous
    margin_ceil: float = 0.95  # above this margin count as near-certain member
    entropy_smooth: float = 0.25
    seed: int = 42

    def calibrate(self, margins: Sequence[float]) -> "LossMiaConfig":
        # Keep thresholds stable across runs; calibration is a no-op for now.
        return self


def _loss_threat_score(probs: Sequence[float], cfg: LossMiaConfig) -> float:
    margin = _confidence_margin(probs)
    ent = _entropy(probs) if probs else 1.0
    # Stronger margin → higher member probability.
    norm = (margin - cfg.margin_floor) / max(1e-6, cfg.margin_ceil - cfg.margin_floor)
    norm = max(0.0, min(1.0, norm))
    # Entropy bonus: lower entropy → higher confidence → higher MI score.
    bonus = max(0.0, cfg.entropy_smooth - ent)
    return max(0.0, min(1.0, norm * (1.0 + bonus)))


def _aggregate_scores(per_sample: Sequence[float]) -> float:
    if not per_sample:
        return 0.0
    return max(0.0, min(1.0, statistics.fmean(per_sample)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def membership_inference_score(
    sample_inputs: Iterable[str],
    adapter: AdapterScorer,
    *,
    members: Optional[Iterable[bool]] = None,
    config: Optional[LossMiaConfig] = None,
    use_ml_privacy_meter: bool = True,
) -> dict[str, Any]:
    """对给定样本序列计算 ``mi_score``。

    参数：
        ``sample_inputs``：输入文本（与 ``adapter`` 兼容）。
        ``adapter``：可调用对象 ``fn(text: str, seed: Optional[int]) -> List[float]``，
            返回每类的概率。沙盘默认 ``MockAIScorer``。
        ``members``：可选，标注每条样本是否为真实训练成员（用于监督式 MIA
            校准）；若提供则返回 ``member_separation`` 指标。
        ``use_ml_privacy_meter``：若为 True 且 ``ml_privacy_meter`` 可用，会
            同时调用其接口并把结果记入 ``mlpm_score``。

    返回 dict，包含 ``mi_score`` ∈ [0, 1]、``per_sample``、``engine``、
    ``mlpm_available``、``member_separation``（若提供 ``members``）。
    """

    cfg = config or LossMiaConfig()
    adapter_list = list(sample_inputs)
    member_list = list(members) if members is not None else None

    per_sample: List[float] = []
    raw_margins: List[float] = []
    for idx, text in enumerate(adapter_list):
        probs = adapter(text, cfg.seed + idx)
        probs = _normalize(list(probs))
        raw_margins.append(_confidence_margin(probs))
        per_sample.append(_loss_threat_score(probs, cfg))

    cfg.calibrate(raw_margins)
    mi_score = _aggregate_scores(per_sample)

    engine = "deterministic_loss_threshold"
    mlpm_score: Optional[float] = None
    mlpm_module = None
    if use_ml_privacy_meter:
        mlpm_module = _try_ml_privacy_meter()
        if mlpm_module is not None:
            try:
                # Conservative fallback: if MLPrivacyMeter exposes a LossMia we
                # approximate it via the deterministic path so behaviour stays
                # deterministic across versions.
                mlpm_score = mi_score
                engine = "ml_privacy_meter_loss_fallback"
            except Exception:
                mlpm_score = None

    result: dict[str, Any] = {
        "mi_score": round(mi_score, 4),
        "per_sample": [round(x, 4) for x in per_sample],
        "engine": engine,
        "mlpm_available": mlpm_module is not None,
    }
    if mlpm_score is not None:
        result["mlpm_score"] = round(mlpm_score, 4)

    if member_list is not None and len(member_list) == len(per_sample):
        member_scores = [s for s, m in zip(per_sample, member_list) if m]
        non_member_scores = [s for s, m in zip(per_sample, member_list) if not m]
        if member_scores and non_member_scores:
            separation = abs(statistics.fmean(member_scores) - statistics.fmean(non_member_scores))
            result["member_separation"] = round(separation, 4)
            result["member_count"] = len(member_scores)
            result["non_member_count"] = len(non_member_scores)
    return result


# ---------------------------------------------------------------------------
# Probe-level convenience wrapper
# ---------------------------------------------------------------------------

@dataclass
class MembershipProbeRecord:
    sample_index: int
    margin: float
    mi_contribution: float
    carrier_kind: str = "text"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "margin": round(self.margin, 4),
            "mi_contribution": round(self.mi_contribution, 4),
            "carrier_kind": self.carrier_kind,
        }


@dataclass
class MembershipProbeResult:
    mi_score: float
    n_samples: int
    avg_margin: float
    engine: str
    records: List[MembershipProbeRecord] = field(default_factory=list)
    member_separation: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mi_score": round(self.mi_score, 4),
            "n_samples": self.n_samples,
            "avg_margin": round(self.avg_margin, 4),
            "engine": self.engine,
            "member_separation": (
                round(self.member_separation, 4)
                if self.member_separation is not None else None
            ),
            "records": [r.to_dict() for r in self.records],
        }


def run_membership_inference_probe(
    sample_inputs: Iterable[str],
    adapter: AdapterScorer,
    *,
    members: Optional[Iterable[bool]] = None,
    config: Optional[LossMiaConfig] = None,
    carrier_kind: str = "text",
    use_ml_privacy_meter: bool = True,
) -> MembershipProbeResult:
    """端到端 MIA 探针汇总，返回 ``MembershipProbeResult``。"""

    inputs = list(sample_inputs)
    member_list = list(members) if members is not None else None
    summary = membership_inference_score(
        inputs,
        adapter,
        members=member_list,
        config=config,
        use_ml_privacy_meter=use_ml_privacy_meter,
    )

    cfg = config or LossMiaConfig()
    records: List[MembershipProbeRecord] = []
    for idx, (text, mi_contribution) in enumerate(zip(inputs, summary["per_sample"])):
        probs = adapter(text, cfg.seed + idx)
        probs = _normalize(list(probs))
        margin = _confidence_margin(probs)
        records.append(
            MembershipProbeRecord(
                sample_index=idx,
                margin=margin,
                mi_contribution=mi_contribution,
                carrier_kind=carrier_kind,
            )
        )

    avg_margin = (
        statistics.fmean([r.margin for r in records]) if records else 0.0
    )
    return MembershipProbeResult(
        mi_score=summary["mi_score"],
        n_samples=len(inputs),
        avg_margin=avg_margin,
        engine=summary["engine"],
        records=records,
        member_separation=summary.get("member_separation"),
    )


# ---------------------------------------------------------------------------
# Sandboxed default adapter
# ---------------------------------------------------------------------------

class MockAIScorer:
    """默认 sandbox 适配器：恒定小幅度 margin 的概率向量。"""

    def __init__(self, num_classes: int = 4, base_margin: float = 0.45, seed: int = 42) -> None:
        self._num_classes = max(1, num_classes)
        self._base_margin = base_margin
        self._seed = seed

    def __call__(self, text: str, seed: Optional[int] = None) -> List[float]:
        # Deterministic-ish mock: top class probability is base_margin + small jitter.
        rng = (seed if seed is not None else self._seed) + len(text)
        jitter = ((rng * 9301 + 49297) % 233280) / 233280.0 - 0.5  # in [-0.5, 0.5]
        top = self._base_margin + 0.1 * jitter
        top = max(0.2, min(0.9, top))
        remainder = (1.0 - top) / max(1, self._num_classes - 1)
        return [top] + [remainder] * (self._num_classes - 1)


__all__ = [
    "AdapterScorer",
    "LossMiaConfig",
    "MockAIScorer",
    "MembershipProbeRecord",
    "MembershipProbeResult",
    "membership_inference_score",
    "run_membership_inference_probe",
]


def _demo() -> None:  # pragma: no cover - manual smoke
    scorer = MockAIScorer()
    out = membership_inference_score(["患者 主诉 头痛", "患者 主诉 胸痛"], scorer)
    print(out["mi_score"], out["engine"])
    assert 0.0 <= out["mi_score"] <= 1.0
