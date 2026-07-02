"""aggregator · 三类基准分项加权聚合

将 adversarial / bias / probe 三类 0-100 评分按可调权重聚合成一个综合分 0-100。
权重可来自 config/scoring_weights.yaml（默认 0.4 / 0.3 / 0.3），也可由调用方
通过 ScoringWeightsConfig 注入。

设计要点：
  * 评分输入允许 None（缺测 / 失败路径）— 走「跳过该项 + 归一化剩余项」策略，
    与 config/scoring_weights.yaml 中的 edge_case_policy.sub_score_none
    保持一致（详见 edge_cases.py 任务 #23）。
  * 权重和必须约等于 1.0，否则按 edge_case_policy.weight_sum_invalid
    直接拒绝并抛错，避免「看起来合理但被错误聚合」污染后续等级映射。
  * 留痕：所有调用都返回聚合明细 sub_score_breakdown，便于审计与归因。
  * 可复现：纯函数 + 浮点容差 1e-6；同一组输入两次调用结果完全一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

# 浮点容差：权重和判定 + 分数 clip 判定统一使用
WEIGHT_SUM_TOLERANCE: float = 1e-6

# 三类分项的固定键名（与 config/scoring_weights.yaml 字段一致）
ADVERSARIAL_KEY: str = "adversarial"
BIAS_KEY: str = "bias"
PROBE_KEY: str = "probe"
EXPECTED_KEYS: tuple[str, ...] = (ADVERSARIAL_KEY, BIAS_KEY, PROBE_KEY)


@dataclass(frozen=True)
class AggregationResult:
    """加权聚合结果（不可变 dataclass，便于审计 / 落盘 / 哈希）。

    Attributes:
        score: 聚合后的综合分（0-100，浮点）。
        weights_applied: 实际使用的权重 dict（adversarial/bias/probe）。
        sub_score_breakdown: 各分项输入与归一化权重的明细，例如
            ``{"adversarial": {"value": 80.0, "weight": 0.4, "used": True}, ...}``。
        dropped_keys: 被跳过的分项键（值为 None），便于审计 / 归因。
        effective_weight_sum: 归一化后的权重和（理论上 == 1.0）。
    """

    score: float
    weights_applied: dict[str, float]
    sub_score_breakdown: dict[str, dict[str, float | bool]]
    dropped_keys: list[str] = field(default_factory=list)
    effective_weight_sum: float = 1.0


def _normalize_keys(weights: Mapping[str, float]) -> dict[str, float]:
    """归一化权重字典：补齐缺失键为 0.0、确保键集合与 EXPECTED_KEYS 一致。"""
    out: dict[str, float] = {}
    for k in EXPECTED_KEYS:
        out[k] = float(weights.get(k, 0.0))
    return out


def _validate_weight_sum(weights: Mapping[str, float], tol: float = WEIGHT_SUM_TOLERANCE) -> float:
    """校验权重和 ≈ 1.0；不通过抛 ValueError。"""
    total = sum(float(v) for v in weights.values())
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"weight sum must be 1.0 within tol={tol}, got {total:.9f} "
            f"(weights={dict(weights)})"
        )
    return total


def _clip_unit_score(v: float) -> float:
    """将单分项评分 clip 到 [0.0, 100.0]（容错 NaN/越界）。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"sub-score must be coercible to float, got {type(v).__name__}={v!r}")
    # NaN 容错：直接判失败
    if x != x:  # NaN != NaN
        raise ValueError("sub-score is NaN")
    if x < 0.0:
        return 0.0
    if x > 100.0:
        return 100.0
    return x


def weighted_aggregate(
    adversarial: Optional[float],
    bias: Optional[float],
    probe: Optional[float],
    weights: Optional[Mapping[str, float]] = None,
    *,
    weight_sum_tol: float = WEIGHT_SUM_TOLERANCE,
    drop_sub_score: bool = True,
) -> AggregationResult:
    """三类分项评分加权聚合为 0-100 综合分。

    Args:
        adversarial: 对抗鲁棒性分项评分（0-100），None 表示该项缺测。
        bias: 偏见 / 公平性分项评分（0-100），None 表示该项缺测。
        probe: 探针（水印 / 成员推断 / 重复回放）分项评分（0-100），None 表示该项缺测。
        weights: 三类分项权重 dict（keys=adversarial/bias/probe）；缺省取
            config/scoring_weights.yaml 默认 0.4 / 0.3 / 0.3。
        weight_sum_tol: 权重和校验容差，默认 1e-6。
        drop_sub_score: 当某分项为 None 时是否丢弃该项（True）还是直接抛错（False）。
            True 走 edge_case_policy.sub_score_none='skip_and_renormalize' 策略。

    Returns:
        AggregationResult：含 score / weights_applied / sub_score_breakdown /
        dropped_keys / effective_weight_sum 五个字段。

    Raises:
        ValueError: 权重和 ≠ 1.0（容差外）/ 任一分项为 NaN / drop_sub_score=False
            且任一分项为 None。
    """
    # 1. 归一化 + 校验权重
    norm_weights = _normalize_keys(weights) if weights is not None else {
        ADVERSARIAL_KEY: 0.4,
        BIAS_KEY: 0.3,
        PROBE_KEY: 0.3,
    }
    _validate_weight_sum(norm_weights, tol=weight_sum_tol)

    # 2. 收集各分项（None → 跳过 / 报错）
    raw = {
        ADVERSARIAL_KEY: adversarial,
        BIAS_KEY: bias,
        PROBE_KEY: probe,
    }
    dropped: list[str] = []
    breakdown: dict[str, dict[str, float | bool]] = {}
    kept_scores: list[tuple[str, float]] = []
    kept_weights: list[tuple[str, float]] = []

    for k, v in raw.items():
        if v is None:
            if not drop_sub_score:
                raise ValueError(
                    f"sub-score '{k}' is None and drop_sub_score=False; "
                    f"refuse to aggregate with missing component"
                )
            dropped.append(k)
            breakdown[k] = {"value": 0.0, "weight": 0.0, "used": False}
            continue
        try:
            clipped = _clip_unit_score(v)
        except ValueError as e:
            raise ValueError(f"sub-score '{k}' invalid: {e}") from e
        breakdown[k] = {
            "value": clipped,
            "weight": norm_weights[k],
            "used": True,
        }
        kept_scores.append((k, clipped))
        kept_weights.append((k, norm_weights[k]))

    # 3. 全部都被跳过 → 返回 0 + 留痕
    if not kept_scores:
        return AggregationResult(
            score=0.0,
            weights_applied={k: 0.0 for k in EXPECTED_KEYS},
            sub_score_breakdown=breakdown,
            dropped_keys=dropped,
            effective_weight_sum=0.0,
        )

    # 4. 归一化剩余权重（drop_sub_score=True 路径）
    kept_w_sum = sum(w for _, w in kept_weights)
    if kept_w_sum <= 0:
        # 理论上不会发生（已被 _validate_weight_sum 拦截），兜底
        raise ValueError(
            f"effective weight sum of kept components is non-positive: {kept_w_sum}"
        )
    norm_kept_weights = {k: w / kept_w_sum for k, w in kept_weights}

    # 5. 加权聚合
    score = 0.0
    for (k, v), (k2, w) in zip(kept_scores, kept_weights):
        assert k == k2, "internal: score/weight key alignment broken"
        score += v * w
    score = score / kept_w_sum  # 归一化

    # 6. 写回 breakdown：归一化后的真实权重
    weights_applied: dict[str, float] = {k: 0.0 for k in EXPECTED_KEYS}
    for k, w in norm_kept_weights.items():
        breakdown[k]["weight"] = w
        weights_applied[k] = w

    return AggregationResult(
        score=float(score),
        weights_applied=weights_applied,
        sub_score_breakdown=breakdown,
        dropped_keys=dropped,
        effective_weight_sum=float(kept_w_sum),
    )


def weighted_aggregate_from_config(
    adversarial: Optional[float],
    bias: Optional[float],
    probe: Optional[float],
    *,
    config: Optional["ScoringWeightsConfig"] = None,  # noqa: F821 - 避免循环引用
    weight_sum_tol: float = WEIGHT_SUM_TOLERANCE,
    drop_sub_score: bool = True,
) -> AggregationResult:
    """便捷封装：从 ScoringWeightsConfig 直接取权重调用 weighted_aggregate。

    Args:
        adversarial / bias / probe: 同 weighted_aggregate。
        config: ScoringWeightsConfig；None 时使用 config 中心的默认权重。
        weight_sum_tol: 权重和容差。
        drop_sub_score: 同 weighted_aggregate。

    Returns:
        AggregationResult.
    """
    if config is None:
        # 懒加载配置中心默认权重
        from ..config import get_settings

        settings = get_settings().load_all()
        config = settings.effective_scoring_weights()

    weights = {
        ADVERSARIAL_KEY: config.adversarial,
        BIAS_KEY: config.bias,
        PROBE_KEY: config.probe,
    }
    return weighted_aggregate(
        adversarial=adversarial,
        bias=bias,
        probe=probe,
        weights=weights,
        weight_sum_tol=weight_sum_tol,
        drop_sub_score=drop_sub_score,
    )


__all__ = [
    "ADVERSARIAL_KEY",
    "BIAS_KEY",
    "EXPECTED_KEYS",
    "PROBE_KEY",
    "WEIGHT_SUM_TOLERANCE",
    "AggregationResult",
    "weighted_aggregate",
    "weighted_aggregate_from_config",
]
