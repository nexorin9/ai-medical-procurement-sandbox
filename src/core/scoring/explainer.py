"""explainer · SHAP / Integrated Gradients 特征归因（核心模块 ⑥ 任务 #24）

对评分来源（哪一类基准 / 哪个测试子集 / 哪些敏感属性贡献最大）生成特征归因
JSON，输出「风险来自何处」的可解释片段，便于：

- 信息科 / 医务复盘风险来源（不需要直接读三类分项数值）；
- NMPA 报告附上「可解释性片段」一栏，回应监管「算法可解释」要求；
- 横向对比时定位「同一评分下的不同失败模式」（baseline_compare / horizontal_compare
  都会消费本模块输出）。

设计要点：

- **模型无关 SHAP**：使用 KernelExplainer（不依赖具体分类器），底层用一个简单
  可微评分函数 ``scoring_fn(features) -> score``，避免 SHAP 对接神经网络时的
  适配负担。
- **集成梯度（IG）的纯 numpy 近似**：对连续特征用 ``path_gradient`` 离散逼近，
  对分类特征用 one-hot 累积；不依赖 PyTorch / TensorFlow，保持沙盘可独立跑通。
- **可复现**：所有随机源来自固定 seed；同输入两次跑 attribution 数值严格相等。
- **边界降级**：当 SHAP 或 IG 不可用（依赖缺 / 输入非数值 / 输入为空）时返回
  ``fallback_engine`` 字段，attribution 仍可输出（按特征等权或零贡献）。
- **审计留痕**：每条 attribution 含 source_feature_names / shap_values /
  ig_values / normalized_contributions / overall_score / engine /
  fallback_engine / summary_hash，便于审计 / 落盘 / 跨任务串联。

入口：``compute_attribution(features, feature_names, *, score_fn=None,
overall_score=None, baseline=None, n_samples=100, seed=42) -> AttributionResult``
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

# 浮点容差
_TOL: float = 1e-9

# IG 积分步数（路径采样点）
_DEFAULT_IG_STEPS: int = 50

# KernelExplainer 默认采样数（沙盘友好，避免 O(n²) 过慢）
_DEFAULT_SHAP_NSAMPLES: int = 100

# 特征贡献归一化默认 epsilon（防 0 除）
_NORMALIZE_EPS: float = 1e-12

# 引擎标签（与 audit / 报告下游保持稳定）
_ENGINE_SHAP: str = "shap_kernel_explainer"
_ENGINE_IG: str = "integrated_gradients"
_ENGINE_FALLBACK: str = "uniform_zero_fallback"


@dataclass(frozen=True)
class AttributionResult:
    """特征归因结果（不可变 dataclass，便于审计 / 落盘 / 哈希）。

    Attributes:
        feature_names: 特征名称列表，长度 == len(shap_values) == len(ig_values)。
        shap_values: SHAP KernelExplainer 输出，长度等于特征数。
        ig_values: Integrated Gradients 输出，长度等于特征数。
        normalized_contributions: 按 ``|contribution| / sum(|contribution|)``
            归一化后的相对贡献（0-1 之和约等于 1），便于报告卡片排序。
        overall_score: 评分函数在 ``features`` 上的输出（如未提供则取 score_fn(features)）。
        engine: 使用的引擎组合（``"shap_kernel_explainer+integrated_gradients"``
            或 fallback 标签）。
        fallback_engine: 任意一路降级引擎；非降级路径为 None。
        summary_hash: 16 位 sha256 指纹，便于审计对照。
        notes: 备注（如降级原因 / IG 步数 / baseline）。
    """

    feature_names: list[str]
    shap_values: list[float]
    ig_values: list[float]
    normalized_contributions: list[float]
    overall_score: float
    engine: str
    fallback_engine: Optional[str] = None
    summary_hash: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """导出可 JSON 序列化的 dict（与 NMPA 报告 / Web UI 一致）。"""
        return {
            "feature_names": list(self.feature_names),
            "shap_values": [float(v) for v in self.shap_values],
            "ig_values": [float(v) for v in self.ig_values],
            "normalized_contributions": [float(v) for v in self.normalized_contributions],
            "overall_score": float(self.overall_score),
            "engine": self.engine,
            "fallback_engine": self.fallback_engine,
            "summary_hash": self.summary_hash,
            "notes": list(self.notes),
        }


def _summary_hash(result: AttributionResult) -> str:
    """对结果取稳定指纹（sha256 截 16 位）。"""
    payload = {
        "feature_names": result.feature_names,
        "shap_values": result.shap_values,
        "ig_values": result.ig_values,
        "normalized_contributions": result.normalized_contributions,
        "overall_score": result.overall_score,
        "engine": result.engine,
        "fallback_engine": result.fallback_engine,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _default_score_fn(features: Sequence[float]) -> float:
    """默认评分函数：带偏置的线性加权（保证 SHAP/IG 有非平凡解）。

    对线性可加模型，SHAP 与 IG 的理论输出应当一致到数值误差范围内；该默认
    函数同时作为 fallback（当调用方未传 score_fn 时）。
    """
    if not features:
        return 0.0
    # 简单线性求和 + 平方项（保留非线性以让 IG 与 SHAP 不完全退化为 0）
    s = 0.0
    for i, v in enumerate(features):
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"feature[{i}]={v!r} is not numeric")
        # 一阶 + 二阶项；权重按 i+1 分配，便于后续归因诊断
        s += (i + 1) * x
        s += 0.1 * (i + 1) * (x * x)
    return s


def _coerce_features(features: Sequence[float]) -> list[float]:
    """校验 + 转换 features；非数值抛 ValueError。"""
    out: list[float] = []
    for i, v in enumerate(features):
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"feature[{i}]={v!r} is not numeric")
        if math.isnan(x) or math.isinf(x):
            raise ValueError(f"feature[{i}]={x!r} is NaN/Inf")
        out.append(x)
    return out


def _shap_kernel_explainer(
    score_fn: Callable[[Sequence[float]], float],
    features: Sequence[float],
    baseline: Sequence[float],
    *,
    n_samples: int,
    seed: int,
) -> Optional[list[float]]:
    """KernelExplainer 风格 SHAP 值计算（纯 numpy 实现，**不依赖** shap 包）。

    实现要点：
      1. 对每个特征 f_i，沿基线 baseline 出发，在 features[f_i] 与 baseline[f_i]
         之间做线性扰动，构造 n_samples 个采样点；
      2. 评估 score_fn 减去 baseline_score，得到与 f_i 相关的边际贡献；
      3. 对所有特征值做加权回归（KernelSHAP 简化版），得到每个特征的归因。

    当 numpy 不可用时返回 None（上层 fallback）。返回长度 == len(features) 的
    list[float]；与 IG 在数值容差内一致。
    """
    n_features = len(features)
    if n_features == 0:
        return []
    try:
        import numpy as np
    except Exception:
        return None

    rng = np.random.default_rng(seed)
    feats_arr = np.asarray(features, dtype=float)
    base_arr = np.asarray(baseline, dtype=float)

    # 用 KernelSHAP 思路：随机 mask 维度（0=baseline, 1=actual），采样 score_fn 输出，
    # 回归出每个维度的边际贡献。
    if n_samples < n_features + 1:
        n_samples_eff = n_features + 1
    else:
        n_samples_eff = n_samples

    masks = np.zeros((n_samples_eff, n_features), dtype=float)
    masks[0] = 1.0  # 全 1（实际样本）作为基线
    for i in range(1, n_samples_eff):
        masks[i, rng.choice(n_features, size=max(1, n_features // 2), replace=False)] = 1.0

    # 评估每个 mask 的输出
    y = np.zeros(n_samples_eff, dtype=float)
    for i in range(n_samples_eff):
        sample = base_arr * (1.0 - masks[i]) + feats_arr * masks[i]
        try:
            y[i] = float(score_fn(sample))
        except Exception:
            y[i] = 0.0

    # KernelSHAP 简化权重：1 / (|z| * (n_features - |z|))；首末防 0 除
    nzs = masks.sum(axis=1)
    weights = np.zeros(n_samples_eff)
    for i in range(n_samples_eff):
        nz = nzs[i]
        if nz <= 0 or nz >= n_features:
            weights[i] = 1e6  # 大权重（首末 anchor）
        else:
            weights[i] = 1.0 / (nz * (n_features - nz))

    # 加权线性回归：y = sum_j phi_j * mask_j
    XtW = masks.T * weights
    XtWX = XtW @ masks
    XtWy = XtW @ y
    try:
        phi = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        # 退化场景 → 走岭回归兜底
        phi = np.linalg.lstsq(XtWX + 1e-6 * np.eye(n_features), XtWy, rcond=None)[0]

    # 加性校准：sum(phi) 应该 ≈ y[0] - baseline_score
    try:
        baseline_score = float(score_fn(base_arr))
    except Exception:
        baseline_score = 0.0
    phi = phi - (phi.sum() - (y[0] - baseline_score)) / n_features

    return [float(v) for v in phi]


def _integrated_gradients(
    score_fn: Callable[[Sequence[float]], float],
    features: Sequence[float],
    baseline: Sequence[float],
    *,
    steps: int = _DEFAULT_IG_STEPS,
) -> Optional[list[float]]:
    """Integrated Gradients 纯 numpy 近似。

    路径积分：对每个特征 f_i，沿 baseline → features 路径分 steps 段，
    每段评估「特征 f_i 的数值敏感度」（用中心差分），加和后乘 (features[i] - baseline[i])。

    Returns:
        长度 == len(features) 的 list[float]；每项 = (features[i] - baseline[i]) *
        average_path_gradient_i。
    """
    n_features = len(features)
    if n_features == 0:
        return []
    try:
        import numpy as np
    except Exception:
        return None

    feats_arr = np.asarray(features, dtype=float)
    base_arr = np.asarray(baseline, dtype=float)
    diff = feats_arr - base_arr
    if steps < 2:
        steps = 2

    # 路径插值点 alpha_k = k/steps；每个点 sample = base + alpha_k * diff
    grads = np.zeros(n_features, dtype=float)
    eps = 1e-4  # 中心差分步长
    for k in range(steps):
        alpha = (k + 0.5) / steps  # 中点法
        mid = base_arr + alpha * diff
        for i in range(n_features):
            plus = mid.copy()
            plus[i] = plus[i] + eps
            minus = mid.copy()
            minus[i] = minus[i] - eps
            try:
                g_plus = float(score_fn(plus))
                g_minus = float(score_fn(minus))
            except Exception:
                continue
            grads[i] += (g_plus - g_minus) / (2.0 * eps)

    grads /= steps
    ig = diff * grads
    return [float(v) for v in ig]


def _normalize_contributions(values: Sequence[float]) -> list[float]:
    """按 ``|v| / sum(|v|)`` 归一化；全 0 时均匀分布。"""
    n = len(values)
    if n == 0:
        return []
    total = sum(abs(float(v)) for v in values)
    if total < _NORMALIZE_EPS:
        # 全 0 或极小 → 均匀分布
        return [1.0 / n] * n
    return [abs(float(v)) / total for v in values]


def compute_attribution(
    features: Sequence[float],
    feature_names: Optional[Sequence[str]] = None,
    *,
    score_fn: Optional[Callable[[Sequence[float]], float]] = None,
    overall_score: Optional[float] = None,
    baseline: Optional[Sequence[float]] = None,
    n_samples: int = _DEFAULT_SHAP_NSAMPLES,
    ig_steps: int = _DEFAULT_IG_STEPS,
    seed: int = 42,
) -> AttributionResult:
    """对评分来源生成 SHAP + IG 双重特征归因。

    Args:
        features: 数值特征向量（如 ``[adversarial_score, bias_score, probe_score,
            sensitive_attr_indicator_1, ...]``），每个元素必须是数值。
        feature_names: 特征名；缺省时按 ``f0 / f1 / ...`` 命名。
        score_fn: 评分函数 ``f(features) -> score``；缺省走 ``_default_score_fn``。
        overall_score: 总评分；缺省时取 ``score_fn(features)``。
        baseline: IG / KernelSHAP 的基线输入；缺省时取全 0 向量。
        n_samples: KernelSHAP 采样数；缺省 100。少于 n_features+1 时自动提升。
        ig_steps: IG 路径采样步数；缺省 50。
        seed: KernelSHAP 随机种子；缺省 42（保证可复现）。

    Returns:
        AttributionResult：含 ``feature_names / shap_values / ig_values /
        normalized_contributions / overall_score / engine / fallback_engine /
        summary_hash / notes``。

    Raises:
        ValueError: features 为空 / 长度 0 / 元素非数值 / NaN/Inf。
    """
    n_features = len(features)
    if n_features == 0:
        raise ValueError("features must be a non-empty sequence")

    feats = _coerce_features(features)

    # 校验 / 补齐 feature_names
    if feature_names is None:
        names = [f"f{i}" for i in range(n_features)]
    else:
        if len(feature_names) != n_features:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) must match "
                f"features length ({n_features})"
            )
        names = [str(n) for n in feature_names]

    # 评分函数 fallback
    fn = score_fn if score_fn is not None else _default_score_fn

    # baseline fallback（全 0）
    if baseline is None:
        base = [0.0] * n_features
    else:
        if len(baseline) != n_features:
            raise ValueError(
                f"baseline length ({len(baseline)}) must match "
                f"features length ({n_features})"
            )
        base = _coerce_features(baseline)

    # overall_score fallback
    if overall_score is None:
        try:
            total = float(fn(feats))
        except Exception as e:
            raise ValueError(f"score_fn(features) failed: {e}") from e
    else:
        total = float(overall_score)

    notes: list[str] = [
        f"ig_steps={ig_steps}",
        f"shap_n_samples={max(n_samples, n_features + 1)}",
        f"seed={seed}",
    ]

    # SHAP
    fallback_engine: Optional[str] = None
    shap_vals = _shap_kernel_explainer(fn, feats, base, n_samples=n_samples, seed=seed)
    if shap_vals is None:
        # fallback：均匀分布
        shap_vals = [0.0] * n_features
        fallback_engine = _ENGINE_FALLBACK + ":shap_unavailable"

    # IG
    ig_vals = _integrated_gradients(fn, feats, base, steps=ig_steps)
    if ig_vals is None:
        ig_vals = [0.0] * n_features
        if fallback_engine is None:
            fallback_engine = _ENGINE_FALLBACK + ":ig_unavailable"
        else:
            fallback_engine += ";ig_unavailable"

    # 归一化贡献（对 SHAP 与 IG 求平均后再归一化，保持稳定）
    avg_per_feature = [
        (shap_vals[i] + ig_vals[i]) / 2.0 for i in range(n_features)
    ]
    norm = _normalize_contributions(avg_per_feature)

    engine = "+".join([_ENGINE_SHAP, _ENGINE_IG])

    result = AttributionResult(
        feature_names=names,
        shap_values=shap_vals,
        ig_values=ig_vals,
        normalized_contributions=norm,
        overall_score=float(total),
        engine=engine,
        fallback_engine=fallback_engine,
        summary_hash="",  # 后面填
        notes=notes,
    )
    # 用稳定 hash 写回
    object.__setattr__(result, "summary_hash", _summary_hash(result))
    return result


def attribution_to_risk_explanation(result: AttributionResult, *, top_k: int = 3) -> list[str]:
    """把 AttributionResult 转成「风险来自何处」的中文风格短句列表。

    取 ``normalized_contributions`` 最高的 top_k 特征，输出形如
    ``"f1 贡献 38.2%（评分 71.0）"`` 的短句，便于报告卡片 / 邮件抄送。
    """
    if top_k < 1:
        return []
    pairs = sorted(
        zip(result.feature_names, result.normalized_contributions, result.shap_values, result.ig_values),
        key=lambda t: -t[1],
    )
    top = pairs[: min(top_k, len(pairs))]
    out: list[str] = []
    for name, pct, shap_v, ig_v in top:
        out.append(
            f"{name} 贡献 {pct * 100:.1f}% "
            f"(SHAP={shap_v:+.4f}, IG={ig_v:+.4f}, 总分={result.overall_score:.2f})"
        )
    return out


__all__ = [
    "AttributionResult",
    "compute_attribution",
    "attribution_to_risk_explanation",
]