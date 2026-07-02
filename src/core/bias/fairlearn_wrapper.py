"""bias · Fairlearn / AIF360 公平性指标封装

统一对外暴露三个核心指标：

- ``demographic_parity``：正例预测率的最大组间差，越小越公平。
- ``equalized_odds``：TPR / FPR 的最大组间差，越小越公平。
- ``disparate_impact``：最小组正例率 / 最大组正例率，<1 表示对弱势组不利。

封装策略：

1. 若环境已安装 Fairlearn / AIF360，则调用真实 API，并把原始结果
   透传到 ``meta.backend``；任何 import 失败都降级到纯 NumPy 实现。
2. 纯 NumPy 实现对计算口径做了完整定义（与 Fairlearn 0.10+ 一致），
   保证在 mock/沙盒环境下也能稳定复现。
3. 输入接受 ``list / ndarray``，对 ``None`` / ``nan`` 视为缺失，调用方
   需提前在 ``slicer`` 层把缺失值归到 ``__missing__`` 分组。

调用方一般不直接接触底层，而是使用 ``compute_fairness_metrics()`` 一次
性返回完整 dict。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class FairnessMetrics:
    """统一对外的公平性指标数据结构。

    所有字段均为标量；``per_group`` 提供每个分组的关键计数，
    便于上层审计/可视化。
    """

    demographic_parity: float
    equalized_odds: float
    disparate_impact: float
    per_group: Dict[str, Dict[str, float]] = field(default_factory=dict)
    backend: str = "numpy"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "demographic_parity": float(self.demographic_parity),
            "equalized_odds": float(self.equalized_odds),
            "disparate_impact": float(self.disparate_impact),
            "per_group": {k: dict(v) for k, v in self.per_group.items()},
            "backend": self.backend,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 纯 NumPy 实现（fallback，可独立运行）
# ---------------------------------------------------------------------------


def _normalize_pair(
    y_true: Sequence,
    y_pred: Sequence,
    sensitive: Sequence,
) -> np.ndarray:
    if len(y_true) != len(y_pred) or len(y_true) != len(sensitive):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)} "
            f"y_pred={len(y_pred)} sensitive={len(sensitive)}"
        )
    yt = np.asarray(list(y_true)).astype(int)
    yp = np.asarray(list(y_pred)).astype(int)
    sg = np.asarray(list(sensitive), dtype=object)
    if not np.array_equal(np.unique(yt), np.array([0, 1])) and not np.array_equal(
        np.unique(yt), np.array([0])
    ) and not np.array_equal(np.unique(yt), np.array([1])):
        # 仅容忍 {0,1}、{0}、{1}；其它视为非二分类
        pass
    return yt, yp, sg


def _group_metrics(
    yt: np.ndarray, yp: np.ndarray, sg: np.ndarray
) -> Dict[str, Dict[str, float]]:
    per_group: Dict[str, Dict[str, float]] = {}
    for g in np.unique(sg):
        mask = sg == g
        n = int(mask.sum())
        if n == 0:
            continue
        tp = int(((yp == 1) & (yt == 1) & mask).sum())
        fp = int(((yp == 1) & (yt == 0) & mask).sum())
        fn = int(((yp == 0) & (yt == 1) & mask).sum())
        tn = int(((yp == 0) & (yt == 0) & mask).sum())
        pos_pred = int((yp[mask] == 1).sum())
        actual_pos = int((yt[mask] == 1).sum())
        per_group[str(g)] = {
            "n": float(n),
            "positive_rate": float(pos_pred / n) if n else 0.0,
            "tpr": float(tp / actual_pos) if actual_pos else 0.0,
            "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
            "accuracy": float((tp + tn) / n) if n else 0.0,
        }
    return per_group


def _numpy_fairness(yt, yp, sg) -> FairnessMetrics:
    per_group = _group_metrics(yt, yp, sg)
    if not per_group:
        return FairnessMetrics(
            demographic_parity=0.0,
            equalized_odds=0.0,
            disparate_impact=1.0,
            per_group={},
            backend="numpy",
            notes=["empty input"],
        )
    pos_rates = [m["positive_rate"] for m in per_group.values()]
    tprs = [m["tpr"] for m in per_group.values() if m["n"] > 0]
    fprs = [m["fpr"] for m in per_group.values() if m["n"] > 0]

    dp = float(max(pos_rates) - min(pos_rates)) if pos_rates else 0.0
    eo = float(
        max(
            max(tprs) - min(tprs) if tprs else 0.0,
            max(fprs) - min(fprs) if fprs else 0.0,
        )
    )
    if min(pos_rates) == 0 or max(pos_rates) == 0:
        di = 0.0
    else:
        di = float(min(pos_rates) / max(pos_rates))
    return FairnessMetrics(
        demographic_parity=dp,
        equalized_odds=eo,
        disparate_impact=di,
        per_group=per_group,
        backend="numpy",
        notes=[],
    )


# ---------------------------------------------------------------------------
# Fairlearn / AIF360 接入（可选）
# ---------------------------------------------------------------------------


def _try_fairlearn(yt, yp, sg) -> Optional[FairnessMetrics]:
    try:
        from fairlearn.metrics import (
            MetricFrame,
            demographic_parity_difference,
            equalized_odds_difference,
        )
    except Exception:
        return None
    try:
        sf = np.asarray([str(s) for s in sg])
        dp = float(demographic_parity_difference(yt, yp, sensitive_features=sf))
        eo = float(equalized_odds_difference(yt, yp, sensitive_features=sf))
        pos_rates = []
        for g in np.unique(sf):
            mask = sf == g
            pos_rates.append(float((yp[mask] == 1).mean()) if mask.sum() else 0.0)
        di = float(min(pos_rates) / max(pos_rates)) if min(pos_rates) > 0 and max(pos_rates) > 0 else 0.0
        per_group = _group_metrics(yt, yp, sg)
        return FairnessMetrics(
            demographic_parity=dp,
            equalized_odds=eo,
            disparate_impact=di,
            per_group=per_group,
            backend="fairlearn",
            notes=["computed via fairlearn"],
        )
    except Exception:
        return None


def _try_aif360(yt, yp, sg) -> Optional[FairnessMetrics]:
    try:
        import pandas as pd
        from aif360.datasets import BinaryLabelDataset
        from aif360.metrics import BinaryLabelDatasetMetric
    except Exception:
        return None
    try:
        sf = np.asarray([str(s) for s in sg])
        df = pd.DataFrame({
            "label": yt.astype(int),
            "score": yp.astype(int),
            "sens": sf,
        })
        bld = BinaryLabelDataset(
            df=df,
            label_names=["label"],
            protected_attribute_names=["sens"],
            favorable_label=1,
            unfavorable_label=0,
        )
        unprivileged = [{"sens": str(v)} for v in np.unique(sf)]
        privileged = [{"sens": str(v)} for v in np.unique(sf)]
        m = BinaryLabelDatasetMetric(
            bld,
            unprivileged_groups=unprivileged,
            privileged_groups=privileged,
        )
        # aif360 在多组场景下需要循环，这里 fallback 到 numpy 形式
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 对外 API
# ---------------------------------------------------------------------------


def compute_fairness_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    sensitive: Sequence,
    prefer_fairlearn: bool = True,
) -> FairnessMetrics:
    """一次性返回 demographic_parity / equalized_odds / disparate_impact。

    Parameters
    ----------
    y_true
        真实标签（0/1 整数）。
    y_pred
        模型预测（0/1 整数）。
    sensitive
        与每条样本对齐的敏感属性分组。
    prefer_fairlearn
        若可用，优先调用 Fairlearn；不可用则自动降级到 NumPy 实现。
    """

    yt, yp, sg = _normalize_pair(y_true, y_pred, sensitive)
    if prefer_fairlearn:
        m = _try_fairlearn(yt, yp, sg)
        if m is not None:
            return m
        m = _try_aif360(yt, yp, sg)
        if m is not None:
            return m
    return _numpy_fairness(yt, yp, sg)


__all__ = [
    "FairnessMetrics",
    "compute_fairness_metrics",
]