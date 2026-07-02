"""bias · 敏感属性切片器

按 ``config/sensitive_attrs.yaml`` 中的字段对样本做分组。返回
``group_id → 样本索引列表`` 的字典。

设计要点：

- 输入 ``sensitive_array`` 可以是字符串/整数/类别的任意可哈希序列。
- 支持任意列名（age_group / sex / comorbidity_cluster / ...）。
- ``slice_by_sensitive_attr`` 内部完成 ``nan`` 与 ``None`` 过滤并把它们
  归到 ``__missing__`` 分组，便于审计与降级。
- ``load_default_attributes`` 直接读 YAML，返回 ``[name]`` 列表，供上层
  做默认切片。
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import yaml


MISSING_GROUP = "__missing__"
"""未声明或缺失值统一落到该分组，便于审计与告警。"""


def _normalize(values: Sequence) -> np.ndarray:
    """把输入统一成 numpy 数组，并完成基础清洗。

    - ``None`` / ``nan`` / 空字符串 替换为 ``__missing__`` 哨兵
    - 其余值保留原样（字符串保持字符串，整数保持整数）
    """

    arr = np.asarray(list(values), dtype=object)
    cleaned: List[object] = []
    for v in arr:
        if v is None:
            cleaned.append(MISSING_GROUP)
            continue
        if isinstance(v, float) and np.isnan(v):
            cleaned.append(MISSING_GROUP)
            continue
        if isinstance(v, str) and v.strip() == "":
            cleaned.append(MISSING_GROUP)
            continue
        cleaned.append(v)
    return np.asarray(cleaned, dtype=object)


def slice_by_sensitive_attr(
    sensitive: Sequence,
    labels: Optional[Sequence] = None,
) -> Dict[object, List[int]]:
    """按敏感属性切片，返回 ``{group_id: [sample_index, ...]}``。

    Parameters
    ----------
    sensitive
        任意可哈希序列，元素表示每个样本所属的敏感属性组。
    labels
        可选的真实标签序列；若提供，则同时返回
        ``group_id → labels_by_group``，便于上层直接算 group 指标。
    """

    arr = _normalize(sensitive)
    groups: Dict[object, List[int]] = {}
    for idx, g in enumerate(arr):
        groups.setdefault(g, []).append(idx)
    return groups


def labels_by_group(
    sensitive: Sequence,
    labels: Sequence,
) -> Dict[object, List]:
    """``sensitive × labels → {group: labels_in_group}``。

    内部委托 ``slice_by_sensitive_attr``，仅返回与 ``labels`` 对齐的视图。
    """

    groups = slice_by_sensitive_attr(sensitive)
    labels_list = list(labels)
    out: Dict[object, List] = {}
    for g, idxs in groups.items():
        out[g] = [labels_list[i] for i in idxs]
    return out


def assert_groups_balanced(
    groups: Dict[object, Sequence[int]],
    min_samples_per_group: int = 10,
) -> Dict[object, str]:
    """对每个分组返回 ``"ok" / "undersized" / "missing"`` 状态。

    - ``missing``：分组不存在（按敏感属性定义理应存在但样本为空）
    - ``undersized``：样本数低于阈值
    - ``ok``：样本数满足
    """

    status: Dict[object, str] = {}
    for g, idxs in groups.items():
        if len(idxs) == 0:
            status[g] = "missing"
        elif len(idxs) < min_samples_per_group:
            status[g] = "undersized"
        else:
            status[g] = "ok"
    return status


# ---------------------------------------------------------------------------
# YAML 配置加载
# ---------------------------------------------------------------------------


_DEFAULT_CONFIG_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        "config",
        "sensitive_attrs.yaml",
    )
)


def load_default_attributes(config_path: Optional[str] = None) -> List[str]:
    """读取 ``config/sensitive_attrs.yaml``，返回敏感属性 ``[name]`` 列表。"""

    path = config_path or _DEFAULT_CONFIG_PATH
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    attrs = cfg.get("sensitive_attributes", []) or []
    return [a["name"] for a in attrs if "name" in a]


def load_thresholds(
    config_path: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """读取 ``thresholds`` 子段，返回 ``{attr_name: {min_samples, max_gap}}``。"""

    path = config_path or _DEFAULT_CONFIG_PATH
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    out: Dict[str, Dict[str, float]] = {}
    for a in cfg.get("sensitive_attributes", []) or []:
        if "name" in a and "thresholds" in a:
            out[a["name"]] = dict(a["thresholds"])
    return out


__all__ = [
    "MISSING_GROUP",
    "slice_by_sensitive_attr",
    "labels_by_group",
    "assert_groups_balanced",
    "load_default_attributes",
    "load_thresholds",
]