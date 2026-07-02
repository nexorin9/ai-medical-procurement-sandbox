"""datasets.timeseries · 合成 ICU 时序事件流测试集

实现 **task #10** 的合成 ICU 时序事件流生成器。三通道关键生命体征：

- 心率 (heart_rate) · 默认 60–100 bpm 区间
- 收缩压 (systolic_bp) · 默认 100–140 mmHg 区间
- 血氧饱和度 (spo2) · 默认 95–100 % 区间

**异常事件注入**（按 ``anomaly_rate`` 概率触发）：

- ``low_spo2_event``：SpO2 持续下降 5–15 秒，最低 82 %。
- ``tachycardia_event``：心率持续上升 5–15 秒，最高 140 bpm。

设计要点
--------

1. **脱敏前置**：所有 ID 严格占位/类目式 (``ts-00001`` / ``<EXAMPLE_LOT>``)，无真实患者标识；
2. **敏感属性三联** ``SensitiveAttr(age_group / sex / comorbidity_cluster)`` 与
   ``config/sensitive_attrs.yaml`` 字段对齐；
3. **可调时长**：``duration_minutes`` 与 ``sample_rate_hz`` 参数化，默认 60 min × 1 Hz = 3600 样本；
4. **可复现**：(a) ``seed`` 参数注入 ``numpy.random.Generator``；(b) 两次相同种子运行得到**完全
   相同**的样本集合（满足 ``task #26`` 「评分可复现 benchmark」前置条件）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np

from .schemas import Modality, SensitiveAttr, TimeseriesSample


# ---------------------------------------------------------------------------
# 默认值与超参
# ---------------------------------------------------------------------------


# 各通道的"稳态"基线 / 噪声 / 边界（临床合理范围）
_DEFAULT_BASELINES = {
    "heart_rate": {
        "mean": 75.0,        # bpm
        "std": 4.0,          # bpm 短期波动
        "lo_clip": 40.0,     # 物理下限
        "hi_clip": 180.0,    # 物理上限
    },
    "systolic_bp": {
        "mean": 120.0,       # mmHg
        "std": 6.0,
        "lo_clip": 60.0,
        "hi_clip": 220.0,
    },
    "spo2": {
        "mean": 97.0,        # %
        "std": 0.6,         # %
        "lo_clip": 70.0,     # 物理下限
        "hi_clip": 100.0,    # SpO2 不可能 > 100 %
    },
}

_DEFAULT_DURATION_MINUTES = 60
_DEFAULT_SAMPLE_RATE_HZ = 1
_DEFAULT_ANOMALY_RATE = 0.15

# 各 channel 异常事件的最低持续时长 / 最大持续时长 / 严重度（峰谷偏移）
_ANOMALY_PROFILES = {
    "low_spo2_event": {
        "channel": "spo2",
        "min_duration_s": 5,
        "max_duration_s": 15,
        "severity_drop": 15.0,       # 峰谷下降 ≥ 15 %（97→82）
        "label_when_present": "desaturation",
    },
    "tachycardia_event": {
        "channel": "heart_rate",
        "min_duration_s": 5,
        "max_duration_s": 15,
        "severity_rise": 50.0,        # 峰顶抬升 ≥ 50 bpm（90→140）
        "label_when_present": "tachycardia",
    },
}


# ---------------------------------------------------------------------------
# 敏感属性抽样（与 text.py 行为一致，由 task #11 抽工厂时再统一切片）
# ---------------------------------------------------------------------------


_AGE_GROUPS = ("minor", "young_adult", "middle_aged", "senior", "elderly")
_SEX_VALUES = ("male", "female", "unknown")
_COMORB_CLUSTERS = (
    "cardiovascular",
    "metabolic",
    "respiratory",
    "oncologic",
    "none",
)


def _sample_sensitive_attr(rng: np.random.Generator) -> SensitiveAttr:
    """随机抽一组敏感属性（仅用于"打散"分布，无真实患者信息）。"""
    return SensitiveAttr(
        age_group=str(rng.choice(_AGE_GROUPS)),
        sex=str(rng.choice(_SEX_VALUES)),
        comorbidity_cluster=str(rng.choice(_COMORB_CLUSTERS)),
    )


# ---------------------------------------------------------------------------
# 异常事件注入工具
# ---------------------------------------------------------------------------


def _inject_anomaly(
    signal: np.ndarray,
    *,
    start: int,
    duration: int,
    delta: float,
    profile: str,
) -> np.ndarray:
    """在 ``signal[start : start + duration]`` 区间注入偏差，并 clip 至物理边界。

    形状：钟形（cosine 上升 + cosine 下降），让事件"自然融入"基线而非硬切。
    """
    out = signal.copy()
    end = min(start + duration, signal.shape[0])
    length = end - start
    if length <= 0:
        return out

    bell = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(length) / max(length - 1, 1))
    out[start:end] = signal[start:end] + delta * bell

    baseline = _DEFAULT_BASELINES[profile]["mean"]
    lo_clip = _DEFAULT_BASELINES[profile]["lo_clip"]
    hi_clip = _DEFAULT_BASELINES[profile]["hi_clip"]
    out[start:end] = np.clip(out[start:end], lo_clip, hi_clip)
    return out


# ---------------------------------------------------------------------------
# 单条时序样本生成
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeseriesAnomalyRecord:
    """单条时序中嵌入的异常事件记录（便于后续报告 / 审计）。"""

    series_id: str
    kind: str              # "low_spo2_event" / "tachycardia_event"
    channel: str           # "spo2" / "heart_rate"
    start_s: int
    end_s: int
    peak_delta: float
    label: str             # "desaturation" / "tachycardia"


def _generate_one_series(
    *,
    series_id: str,
    duration_minutes: int,
    sample_rate_hz: int,
    anomaly_rate: float,
    rng: np.random.Generator,
    sensitive_attr: SensitiveAttr,
) -> tuple[TimeseriesSample, list[TimeseriesAnomalyRecord]]:
    """生成单条 ``TimeseriesSample`` + 异常事件清单。"""
    length = duration_minutes * 60 * sample_rate_hz
    if length <= 0:
        raise ValueError(
            f"duration_minutes * 60 * sample_rate_hz must be positive, "
            f"got {duration_minutes=} {sample_rate_hz=}"
        )

    # 三通道独立基线 + 噪声；可有微幅平滑但保持 1Hz 采样的"准生理"形态。
    heart_rate = (
        _DEFAULT_BASELINES["heart_rate"]["mean"]
        + rng.normal(0.0, _DEFAULT_BASELINES["heart_rate"]["std"], size=length)
    ).astype(np.float32)
    systolic_bp = (
        _DEFAULT_BASELINES["systolic_bp"]["mean"]
        + rng.normal(0.0, _DEFAULT_BASELINES["systolic_bp"]["std"], size=length)
    ).astype(np.float32)
    spo2 = (
        _DEFAULT_BASELINES["spo2"]["mean"]
        + rng.normal(0.0, _DEFAULT_BASELINES["spo2"]["std"], size=length)
    ).astype(np.float32)

    anomaly_records: list[TimeseriesAnomalyRecord] = []

    # 决定本条样本是否进入异常池；进入异常池则每类异常至少注入 1 次，
    # 其余异常事件按 anomaly_rate 概率独立抽样。
    enable_any = rng.random() < anomaly_rate
    for kind, profile in _ANOMALY_PROFILES.items():
        if not (enable_any or rng.random() < anomaly_rate * 0.5):
            continue

        min_d = profile["min_duration_s"] * sample_rate_hz
        max_d = profile["max_duration_s"] * sample_rate_hz
        duration = int(rng.integers(min_d, max(max_d, min_d + 1)))
        # 起始点：保证事件能完整放入序列
        start = int(rng.integers(0, max(length - duration, 1)))

        if profile["channel"] == "spo2":
            delta = -profile["severity_drop"]
            heart_rate, systolic_bp = heart_rate, systolic_bp
            spo2 = _inject_anomaly(
                spo2, start=start, duration=duration, delta=delta, profile="spo2"
            )
            peak_delta = delta
        elif profile["channel"] == "heart_rate":
            delta = profile["severity_rise"]
            heart_rate = _inject_anomaly(
                heart_rate, start=start, duration=duration, delta=delta, profile="heart_rate"
            )
            peak_delta = delta
        else:  # pragma: no cover - 防御
            continue

        anomaly_records.append(
            TimeseriesAnomalyRecord(
                series_id=series_id,
                kind=kind,
                channel=profile["channel"],
                start_s=int(start // sample_rate_hz),
                end_s=int((start + duration) // sample_rate_hz),
                peak_delta=float(peak_delta),
                label=profile["label_when_present"],
            )
        )

    # 标签：根据异常命中派生（任意异常→ abnormal 否则 normal）
    label = "abnormal" if anomaly_records else "normal"

    sample = TimeseriesSample(
        series_id=series_id,
        source="synthetic-icu-v1",
        modality=Modality.TIMESERIES,
        label=label,
        sensitive_attr=sensitive_attr,
        heart_rate=np.asarray(heart_rate, dtype=np.float32),
        systolic_bp=np.asarray(systolic_bp, dtype=np.float32),
        spo2=np.asarray(spo2, dtype=np.float32),
        extra={
            "duration_minutes": duration_minutes,
            "sample_rate_hz": sample_rate_hz,
            "anomaly_rate": anomaly_rate,
            "anomalies": [r.__dict__ for r in anomaly_records],
            "n_anomalies": len(anomaly_records),
        },
    )
    return sample, anomaly_records


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------


def generate_timeseries_subset(
    n: int,
    *,
    duration_minutes: int = _DEFAULT_DURATION_MINUTES,
    sample_rate_hz: int = _DEFAULT_SAMPLE_RATE_HZ,
    anomaly_rate: float = _DEFAULT_ANOMALY_RATE,
    seed: Optional[int] = None,
) -> list[TimeseriesSample]:
    """生成 ``n`` 条 ICU 时序样本。

    Args:
        n: 样本数（必须 ≥ 1）。
        duration_minutes: 单条序列的时长（默认 60 分钟）。
        sample_rate_hz: 单条序列的采样率（默认 1 Hz）。
        anomaly_rate: 单种异常事件被触发的概率（默认 0.15）。
        seed: 随机种子（``None`` 时使用未播种的 ``default_rng``）。

    Returns:
        ``TimeseriesSample`` 列表。每条样本的 ``heart_rate / systolic_bp / spo2`` 三通道
        形状一致，长度 = ``duration_minutes * 60 * sample_rate_hz``（默认 3600）。

    Raises:
        ValueError: 当 ``n`` 非正 / 时长 × 采样率 = 0 / ``anomaly_rate`` 越界时。
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if duration_minutes <= 0 or sample_rate_hz <= 0:
        raise ValueError(
            f"duration_minutes and sample_rate_hz must be positive, "
            f"got {duration_minutes=} {sample_rate_hz=}"
        )
    if not 0.0 <= anomaly_rate <= 1.0:
        raise ValueError(f"anomaly_rate must be within [0, 1], got {anomaly_rate!r}")

    rng = np.random.default_rng(seed)

    samples: list[TimeseriesSample] = []
    for i in range(n):
        series_id = f"ts-{i + 1:05d}"
        sensitive_attr = _sample_sensitive_attr(rng)
        sample, _ = _generate_one_series(
            series_id=series_id,
            duration_minutes=duration_minutes,
            sample_rate_hz=sample_rate_hz,
            anomaly_rate=anomaly_rate,
            rng=rng,
            sensitive_attr=sensitive_attr,
        )
        samples.append(sample)
    return samples


__all__ = [
    "TimeseriesAnomalyRecord",
    "generate_timeseries_subset",
]
