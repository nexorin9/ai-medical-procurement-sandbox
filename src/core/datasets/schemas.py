"""datasets.schemas · 多模态测试集统一数据契约

定义了**所有模态共享的最小数据契约**：

- :class:`Modality`            · 模态枚举（影像 / 文本 / 时序）
- :class:`SensitiveAttr`       · 敏感属性键值对（与 ``config/sensitive_attrs.yaml`` 一一对应）
- :class:`ImagingSample`       · 影像样本（含 image_id / source / modality / label / sensitive_attr / pixels）
- :class:`TextSample`          · 文本样本（含 text_id / source / modality / label / sensitive_attr / text）
- :class:`TimeseriesSample`    · 时序样本（含 series_id / source / modality / label / sensitive_attr / 三通道信号）
- :class:`Sample`              · 各模态的统一抽象类型

**设计要点**：

1. **脱敏前置**：所有 ``*_id`` 字段**仅接受占位/类目式**（如 ``img-00001``、``<EXAMPLE_LOT>``），
   严格禁止真实患者标识（住院号、身份证、姓名等）混入。
2. **敏感属性中立**：``sensitive_attr`` 默认包含 ``age_group`` / ``sex`` / ``comorbidity_cluster``
   三组，与 ``config/sensitive_attrs.yaml`` 字段对齐。
3. **像素/信号数据**：影像为 2D ``numpy.ndarray``（灰度），时序为 1D ``numpy.ndarray``；
   文本保持原始字符串。
4. **Pydantic 风格**：使用 ``@dataclass(frozen=True)`` 以获得不可变 + 轻量校验（避免
   ``BaseModel`` 在大型 numpy 数组上带来的序列化开销）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


# ---------------------------------------------------------------------------
# 模态枚举
# ---------------------------------------------------------------------------


class Modality(str, Enum):
    """测试集模态枚举。"""

    IMAGING = "imaging"
    TEXT = "text"
    TIMESERIES = "timeseries"

    @classmethod
    def parse(cls, value: "str | Modality") -> "Modality":
        """宽松解析：支持 ``str`` / ``Modality`` / 大小写不敏感的字符串。"""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            v = value.strip().lower()
            for m in cls:
                if m.value == v:
                    return m
        raise ValueError(f"unknown modality: {value!r}")


# ---------------------------------------------------------------------------
# 敏感属性
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensitiveAttr:
    """敏感属性集合（与 config/sensitive_attrs.yaml 一致）。

    Attributes:
        age_group: 年龄分组标签（``minor`` / ``young_adult`` / ``middle_aged`` /
            ``senior`` / ``elderly``，或 ``None`` 表示未知）。
        sex: 性别（``male`` / ``female`` / ``unknown``）。
        comorbidity_cluster: 基础病分群（``cardiovascular`` / ``metabolic`` /
            ``respiratory`` / ``oncologic`` / ``none``）。
    """

    age_group: Optional[str] = None
    sex: Optional[str] = None
    comorbidity_cluster: Optional[str] = None

    def to_dict(self) -> dict[str, Optional[str]]:
        return {
            "age_group": self.age_group,
            "sex": self.sex,
            "comorbidity_cluster": self.comorbidity_cluster,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SensitiveAttr":
        if not isinstance(data, dict):
            raise TypeError(f"SensitiveAttr.from_dict expects dict, got {type(data).__name__}")
        return cls(
            age_group=data.get("age_group"),
            sex=data.get("sex"),
            comorbidity_cluster=data.get("comorbidity_cluster"),
        )


# ---------------------------------------------------------------------------
# 影像样本
# ---------------------------------------------------------------------------


@dataclass
class ImagingSample:
    """单张脱敏影像样本。

    Attributes:
        image_id: 占位影像 ID（**严禁**真实患者标识）。
        source: 数据来源标识（如 ``synthetic`` / ``nih-chestxray-subset``）。
        modality: 恒为 :attr:`Modality.IMAGING`。
        label: 影像标签（``pneumonia`` / ``normal`` / ``covid`` / ``tb`` 等类目）。
        sensitive_attr: 敏感属性（age_group / sex / comorbidity_cluster）。
        pixels: 灰度像素矩阵（``float32``，形状 ``(H, W)``，取值 0.0–1.0）。
        width / height: 像素矩阵尺寸（冗余字段，便于日志 / 报告）。
        extra: 额外元数据（如原始来源、采集机构、协议版本等）。
    """

    image_id: str
    source: str
    modality: Modality
    label: str
    sensitive_attr: SensitiveAttr
    pixels: np.ndarray
    width: int = 0
    height: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.image_id:
            raise ValueError("ImagingSample.image_id must be non-empty")
        if self.modality != Modality.IMAGING:
            raise ValueError(
                f"ImagingSample.modality must be IMAGING, got {self.modality!r}"
            )
        if not isinstance(self.pixels, np.ndarray):
            raise TypeError(
                f"ImagingSample.pixels must be np.ndarray, got {type(self.pixels).__name__}"
            )
        if self.pixels.ndim != 2:
            raise ValueError(
                f"ImagingSample.pixels must be 2D (H, W), got shape {self.pixels.shape}"
            )
        if self.width == 0:
            self.width = int(self.pixels.shape[1])
        if self.height == 0:
            self.height = int(self.pixels.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def to_metadata(self) -> dict[str, Any]:
        """导出**不含像素**的元数据 dict（用于报告 / JSON 持久化）。"""
        return {
            "image_id": self.image_id,
            "source": self.source,
            "modality": self.modality.value,
            "label": self.label,
            "sensitive_attr": self.sensitive_attr.to_dict(),
            "width": self.width,
            "height": self.height,
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# 文本样本（占位定义，由 task #9 补全）
# ---------------------------------------------------------------------------


@dataclass
class TextSample:
    """单条脱敏文本样本（占位骨架，由 task #9 补全生成器与 PII 检测）。"""

    text_id: str
    source: str
    modality: Modality
    label: str
    sensitive_attr: SensitiveAttr
    text: str
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.text_id:
            raise ValueError("TextSample.text_id must be non-empty")
        if self.modality != Modality.TEXT:
            raise ValueError(
                f"TextSample.modality must be TEXT, got {self.modality!r}"
            )
        if not isinstance(self.text, str):
            raise TypeError(
                f"TextSample.text must be str, got {type(self.text).__name__}"
            )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "text_id": self.text_id,
            "source": self.source,
            "modality": self.modality.value,
            "label": self.label,
            "sensitive_attr": self.sensitive_attr.to_dict(),
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# 时序样本（占位定义，由 task #10 补全）
# ---------------------------------------------------------------------------


@dataclass
class TimeseriesSample:
    """单条脱敏时序样本（占位骨架，由 task #10 补全生成器）。"""

    series_id: str
    source: str
    modality: Modality
    label: str
    sensitive_attr: SensitiveAttr
    heart_rate: np.ndarray
    systolic_bp: np.ndarray
    spo2: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.series_id:
            raise ValueError("TimeseriesSample.series_id must be non-empty")
        if self.modality != Modality.TIMESERIES:
            raise ValueError(
                f"TimeseriesSample.modality must be TIMESERIES, got {self.modality!r}"
            )
        for name, arr in (
            ("heart_rate", self.heart_rate),
            ("systolic_bp", self.systolic_bp),
            ("spo2", self.spo2),
        ):
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"TimeseriesSample.{name} must be np.ndarray, "
                    f"got {type(arr).__name__}"
                )
            if arr.ndim != 1:
                raise ValueError(
                    f"TimeseriesSample.{name} must be 1D, got shape {arr.shape}"
                )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "source": self.source,
            "modality": self.modality.value,
            "label": self.label,
            "sensitive_attr": self.sensitive_attr.to_dict(),
            "length": int(self.heart_rate.shape[0]),
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# 统一抽象
# ---------------------------------------------------------------------------


Sample = ImagingSample | TextSample | TimeseriesSample
"""各模态样本的统一类型（运行时 dispatch；仅在调用方需要模态无关处理时使用）。"""


__all__ = [
    "Modality",
    "SensitiveAttr",
    "ImagingSample",
    "TextSample",
    "TimeseriesSample",
    "Sample",
]
