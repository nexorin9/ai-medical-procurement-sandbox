"""datasets.factory · 多模态测试集统一工厂

提供 **模态无关** 的入口 :func:`unified_loader`，将 ``imaging`` / ``text`` /
``timeseries`` 三类样本归并到统一的 :class:`Dataset` 容器中，便于：

- 上游：评分 / 基准模块按 ``Dataset.modality`` 调度；
- 下游：报告模块按 ``Dataset.metadata`` 生成 NMPA 字段映射；
- 测试：跨模态 benchmark 用同一调用面。

**与 config/sensitive_attrs.yaml 的对齐**：

``sensitive_dist`` 参数可以是 ``None``（走各模态内置分布）或一个 ``dict``，
键必须是 ``age_group`` / ``sex`` / ``comorbidity_cluster`` 之一（与 YAML 字段
严格对齐），值是 ``{bucket: weight}`` 或 ``[bucket, ...]`` 形式的分布。

**脱敏前置**：所有 loader 入口仅返回占位/合成样本；**严禁**真实住院号 / 身份证 /
姓名的混入（``text`` 子模块有 ``check_no_pii`` 兜底二次校验；imaging / timeseries
子模块 ID 一律 ``img-/txt-/ts-`` 前缀占位）。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

from .imaging import load_imaging_subset
from .schemas import (
    ImagingSample,
    Modality,
    Sample,
    SensitiveAttr,
    TextSample,
    TimeseriesSample,
)
from .text import generate_text_subset
from .timeseries import generate_timeseries_subset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 敏感属性分布的 schema
# ---------------------------------------------------------------------------

#: 允许在 ``sensitive_dist`` 中出现的键（与 config/sensitive_attrs.yaml 一致）
_ALLOWED_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {"age_group", "sex", "comorbidity_cluster"}
)


def _normalize_sensitive_dist(
    dist: Optional[Mapping[str, Any]],
) -> Optional[dict[str, dict[str, float]]]:
    """将外部 ``sensitive_dist`` 归一化为 ``{key: {bucket: weight}}`` 形式。

    支持两种输入：

    - ``{key: {bucket: weight, ...}}``：直接保留；
    - ``{key: [bucket, ...]}``：等权展开（``1.0 / len(list)``）；

    其余形式抛 ``ValueError``。返回 ``None`` 表示：使用各模态的默认分布。
    """
    if dist is None:
        return None
    if not isinstance(dist, Mapping):
        raise TypeError(
            f"sensitive_dist must be a mapping, got {type(dist).__name__}"
        )
    bad_keys = set(dist.keys()) - _ALLOWED_SENSITIVE_KEYS
    if bad_keys:
        raise ValueError(
            f"sensitive_dist contains unknown keys {sorted(bad_keys)}; "
            f"allowed: {sorted(_ALLOWED_SENSITIVE_KEYS)}"
        )
    out: dict[str, dict[str, float]] = {}
    for key, val in dist.items():
        if isinstance(val, Mapping):
            # 已是 {bucket: weight}；要求 weight 非负
            wmap: dict[str, float] = {}
            total = 0.0
            for bucket, w in val.items():
                wb = float(w)
                if wb < 0:
                    raise ValueError(
                        f"sensitive_dist[{key!r}] weight for {bucket!r} must be >= 0"
                    )
                wmap[str(bucket)] = wb
                total += wb
            if total <= 0:
                raise ValueError(
                    f"sensitive_dist[{key!r}] total weight must be > 0"
                )
            out[key] = wmap
        elif isinstance(val, (list, tuple)):
            buckets = list(val)
            if not buckets:
                raise ValueError(f"sensitive_dist[{key!r}] list must be non-empty")
            weight = 1.0 / len(buckets)
            out[key] = {str(b): weight for b in buckets}
        else:
            raise TypeError(
                f"sensitive_dist[{key!r}] must be Mapping or Sequence, "
                f"got {type(val).__name__}"
            )
    return out


# ---------------------------------------------------------------------------
# 容器：Dataset
# ---------------------------------------------------------------------------


@dataclass
class Dataset:
    """统一的测试集容器。

    Attributes:
        modality: 单一模态（``imaging`` / ``text`` / ``timeseries``）；本项目要求
            **每份 ``Dataset`` 只承载一种模态**（横向对比通过多次 ``unified_loader``
            得到多份 ``Dataset`` 后再组合）。
        samples: 模态样本列表（运行时类型对应 ``ImagingSample`` 等）。
        description: 调用方备注（可选；不影响内容）。
        schema_version: 数据契约版本号（便于未来 ``Dataset`` 演进兼容）。
        extra: 额外元数据（如生成参数、敏感属性分布快照等）。

    **Properties**：

    - :attr:`metadata_list`     · 全样本元数据 list（不携带像素/信号，便于 JSON 化）
    - :attr:`label_distribution`· 标签分布 ``Counter``
    - :attr:`sensitive_distribution` · 敏感属性分桶分布 ``{key: Counter}``
    """

    modality: Modality
    samples: list[Sample] = field(default_factory=list)
    description: str = ""
    schema_version: str = "1.0.0"
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- dunder ----------------------------------------------------------

    def __post_init__(self) -> None:
        if not isinstance(self.modality, Modality):
            raise TypeError(
                f"Dataset.modality must be Modality, got {type(self.modality).__name__}"
            )
        for i, s in enumerate(self.samples):
            if not isinstance(s, _SAMPLE_CLASS_FOR[self.modality]):
                raise TypeError(
                    f"Dataset.samples[{i}] expected "
                    f"{_SAMPLE_CLASS_FOR[self.modality].__name__}, "
                    f"got {type(s).__name__}"
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]

    # ---- properties -----------------------------------------------------

    @property
    def metadata_list(self) -> list[dict[str, Any]]:
        """全样本元数据列表（``to_metadata()`` 串联）。"""
        return [self._sample_metadata(s) for s in self.samples]

    @property
    def label_distribution(self) -> dict[str, int]:
        """返回 ``{label: count}``。"""
        dist: dict[str, int] = {}
        for s in self.samples:
            label = getattr(s, "label", "?")
            dist[label] = dist.get(label, 0) + 1
        return dist

    @property
    def sensitive_distribution(self) -> dict[str, dict[str, int]]:
        """返回 ``{key: Counter}`` 形式的敏感属性分布。"""
        out: dict[str, dict[str, int]] = {
            "age_group": {},
            "sex": {},
            "comorbidity_cluster": {},
        }
        for s in self.samples:
            sa = getattr(s, "sensitive_attr", None)
            if sa is None:
                continue
            for key in out.keys():
                bucket = getattr(sa, key, None)
                if bucket is None:
                    continue
                out[key][bucket] = out[key].get(bucket, 0) + 1
        return out

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _sample_metadata(sample: Sample) -> dict[str, Any]:
        if hasattr(sample, "to_metadata"):
            return sample.to_metadata()  # type: ignore[union-attr]
        # 兜底（理论不会触发；保留以防未来扩展）
        return {"__repr__": repr(sample)}

    def to_dict(self) -> dict[str, Any]:
        """导出**不携带像素/信号**的快照 dict（可被 ``json.dumps`` 处理）。"""
        return {
            "modality": self.modality.value,
            "description": self.description,
            "schema_version": self.schema_version,
            "count": len(self.samples),
            "label_distribution": self.label_distribution,
            "sensitive_distribution": self.sensitive_distribution,
            "samples": self.metadata_list,
            "extra": dict(self.extra),
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """快照为 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


# 模态 → 样本类的映射（避免在 ``__post_init__`` 里多次 isinstance 分支）
_SAMPLE_CLASS_FOR: dict[Modality, type] = {
    Modality.IMAGING: ImagingSample,
    Modality.TEXT: TextSample,
    Modality.TIMESERIES: TimeseriesSample,
}


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------


def unified_loader(
    modality: Union[str, Modality],
    n: int,
    *,
    sensitive_dist: Optional[Mapping[str, Any]] = None,
    seed: int = 42,
    description: str = "",
    # ----- imaging 专属 -----
    imaging_balanced: bool = True,
    imaging_size: tuple[int, int] = (64, 64),
    # ----- text 专属 -----
    text_modalities: Optional[Sequence[str]] = None,
    # ----- timeseries 专属 -----
    ts_duration_minutes: int = 60,
    ts_sample_rate_hz: int = 1,
    ts_anomaly_rate: float = 0.15,
) -> Dataset:
    """多模态统一测试集加载器。

    Args:
        modality: ``"imaging"`` / ``"text"`` / ``"timeseries"``（大小写不敏感）。
        n: 样本数（必须 ``>= 0``；当 ``n == 0`` 时返回空 ``Dataset``，**不**抛错）。
        sensitive_dist: 敏感属性分布（见 :func:`_normalize_sensitive_dist`）；
            ``None`` 表示使用各模态默认分布。
        seed: 随机种子（贯通到子生成器），固定后两次调用结果完全一致。
        description: 备注（写入 :attr:`Dataset.description`）。
        imaging_balanced: imaging 类别是否均匀分配（默认 True）。
        imaging_size: imaging 像素矩阵尺寸（高 × 宽）。
        text_modalities: text 模板种类子集（默认 ``orders`` / ``progress_notes`` /
            ``lab_reports`` 全开）。
        ts_duration_minutes: 时序时长（分钟）。
        ts_sample_rate_hz: 时序采样率（Hz）。
        ts_anomaly_rate: 时序异常事件注入概率（0–1）。

    Returns:
        :class:`Dataset`：模态已知、``samples`` 元素类型一致。

    Raises:
        ValueError: ``n < 0`` / ``modality`` 未知 / ``sensitive_dist`` 非法。
        TypeError: ``sensitive_dist`` 类型非法。
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")

    parsed_modality = Modality.parse(modality)
    norm_dist = _normalize_sensitive_dist(sensitive_dist)

    extra: dict[str, Any] = {
        "seed": seed,
        "sensitive_dist_requested": (
            {k: dict(v) for k, v in (norm_dist or {}).items()} if norm_dist else None
        ),
    }

    if parsed_modality is Modality.IMAGING:
        if n == 0:
            return Dataset(
                modality=parsed_modality,
                samples=[],
                description=description,
                extra=extra,
            )
        samples = load_imaging_subset(
            n,
            balanced=imaging_balanced,
            seed=seed,
            size=imaging_size,
        )
        extra["imaging_balanced"] = imaging_balanced
        extra["imaging_size"] = list(imaging_size)

    elif parsed_modality is Modality.TEXT:
        samples = generate_text_subset(
            n,
            modalities=list(text_modalities) if text_modalities else None,
            sensitive_dist=norm_dist,
            seed=seed,
        )
        extra["text_modalities"] = (
            list(text_modalities) if text_modalities else None
        )

    elif parsed_modality is Modality.TIMESERIES:
        if n == 0:
            return Dataset(
                modality=parsed_modality,
                samples=[],
                description=description,
                extra=extra,
            )
        samples = generate_timeseries_subset(
            n,
            duration_minutes=ts_duration_minutes,
            sample_rate_hz=ts_sample_rate_hz,
            anomaly_rate=ts_anomaly_rate,
            seed=seed,
        )
        extra["ts_duration_minutes"] = ts_duration_minutes
        extra["ts_sample_rate_hz"] = ts_sample_rate_hz
        extra["ts_anomaly_rate"] = ts_anomaly_rate

    else:  # pragma: no cover
        raise ValueError(f"unhandled modality: {parsed_modality!r}")

    extra["sensitive_dist_actual_sample"] = _sample_dist_from_samples(samples)

    return Dataset(
        modality=parsed_modality,
        samples=list(samples),
        description=description,
        extra=extra,
    )


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _sample_dist_from_samples(
    samples: Sequence[Sample],
) -> dict[str, dict[str, int]]:
    """从样本序列反推出敏感属性分桶分布（仅 ``Sample`` 含 ``sensitive_attr``）。"""
    out: dict[str, dict[str, int]] = {
        "age_group": {},
        "sex": {},
        "comorbidity_cluster": {},
    }
    for s in samples:
        sa: Optional[SensitiveAttr] = getattr(s, "sensitive_attr", None)
        if sa is None:
            continue
        for key in out.keys():
            bucket = getattr(sa, key, None)
            if bucket is None:
                continue
            out[key][bucket] = out[key].get(bucket, 0) + 1
    return out


__all__ = [
    "Dataset",
    "unified_loader",
]
