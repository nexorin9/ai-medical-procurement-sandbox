"""datasets.imaging · 影像测试集管理

提供 ``load_imaging_subset(n, balanced=True, seed=42)`` 入口：返回 ``n`` 张
脱敏 / 合成灰度影像（``float32``，归一化至 0.0–1.0），覆盖常用类别
（``pneumonia`` / ``normal`` / ``covid`` / ``tb``）。

**数据源策略**：

1. **首选**：当 ``NIH_CHESTXRAY_SUBSET_PATH`` 环境变量指向**已下载**的 NIH ChestX-ray14
   子集目录（含 ``images/`` 与 ``metadata.csv``）时，优先使用该子集；
2. **回退**：若未配置或目录不存在，则**程序化合成** ``n`` 张 64×64 灰度影像作为
   占位（带可识别纹理 + 类别相关密度差异，便于扰动算子与适配器 sanity check）。

**脱敏约束**：

- ``image_id`` 严格为 ``img-NNNNN`` 占位形式，**不**使用真实 NIH Patient ID；
- 内部对加载到的真实图像，``image_id`` 一律改写为 ``synth-NNNNN`` 前缀
  （仅取像素，**不**拷贝患者元数据）；若调用方需要真实元数据，须另行审计并
  在 ``config/sensitive_attrs.yaml`` 中显式启用，本模块**默认不开启**真实 ID 透传。

**敏感属性合成**：使用 ``numpy.random.Generator``（固定种子）从
``config/sensitive_attrs.yaml`` 的 ``allowed_values`` 抽样，确保两次跑结果一致。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

from .schemas import ImagingSample, Modality, SensitiveAttr

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: 影像默认尺寸（高 × 宽）
DEFAULT_IMAGING_SIZE: tuple[int, int] = (64, 64)

#: 类别目录（与 ``config/sensitive_attrs.yaml`` 中段位划分对齐）
IMAGING_LABELS: tuple[str, ...] = ("pneumonia", "normal", "covid", "tb")

#: 敏感属性取值（与 config 对齐）
AGE_GROUPS: tuple[str, ...] = ("minor", "young_adult", "middle_aged", "senior", "elderly")
SEX_VALUES: tuple[str, ...] = ("male", "female", "unknown")
COMORBIDITY_CLUSTERS: tuple[str, ...] = (
    "cardiovascular",
    "metabolic",
    "respiratory",
    "oncologic",
    "none",
)

#: 环境变量名：当指向有效目录时，优先走真实子集路径
NIH_SUBSET_PATH_ENV = "NIH_CHESTXRAY_SUBSET_PATH"


# ---------------------------------------------------------------------------
# 内部：敏感属性采样
# ---------------------------------------------------------------------------


def _sample_sensitive_attrs(
    rng: np.random.Generator,
) -> SensitiveAttr:
    """按既定分布采样一组敏感属性。"""
    return SensitiveAttr(
        age_group=str(rng.choice(AGE_GROUPS)),
        sex=str(rng.choice(SEX_VALUES)),
        comorbidity_cluster=str(rng.choice(COMORBIDITY_CLUSTERS)),
    )


# ---------------------------------------------------------------------------
# 内部：类别 ↔ 纹理特征映射
# ---------------------------------------------------------------------------


def _class_texture_params(label: str) -> dict[str, float]:
    """类别 → 合成纹理参数。

    各类的"亮斑密度 / 暗斑密度 / 噪声幅度"不同，便于扰动后行为不一致，
    但**不**试图拟合真实病理特征——本回退方案仅用于**功能验证**与
    **基线 benchmark**，**不**用于任何临床判断。
    """
    table: dict[str, dict[str, float]] = {
        # 类别: (亮斑密度, 暗斑密度, 噪声幅度, 边缘强度)
        "pneumonia": dict(bright=0.10, dark=0.18, noise=0.06, edge=0.4),
        "normal": dict(bright=0.04, dark=0.04, noise=0.03, edge=0.2),
        "covid": dict(bright=0.07, dark=0.12, noise=0.05, edge=0.5),
        "tb": dict(bright=0.05, dark=0.22, noise=0.07, edge=0.6),
    }
    return table.get(label, table["normal"])


# ---------------------------------------------------------------------------
# 内部：合成单张影像
# ---------------------------------------------------------------------------


def _synthesize_one(
    label: str,
    *,
    rng: np.random.Generator,
    size: tuple[int, int],
) -> np.ndarray:
    """合成单张 64×64 灰度影像（``float32``，0.0–1.0）。

    实现要点：
    - 基础灰度 = 0.5（中性灰） + 类别偏置（亮/暗）
    - 类别亮/暗斑 = 随机圆形遮罩
    - 边缘 = Sobel-like 卷积
    - 高斯噪声 = N(0, noise_amp)
    """
    h, w = size
    params = _class_texture_params(label)

    base = np.full((h, w), 0.5, dtype=np.float32)
    base += (params["bright"] - params["dark"]) * 0.5  # 类别偏置

    # 类别亮/暗斑
    n_blobs = int(rng.integers(3, 10))
    for _ in range(n_blobs):
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        r = int(rng.integers(2, max(3, min(h, w) // 4)))
        amp = float(rng.choice([+1, -1])) * float(rng.uniform(0.10, 0.30))
        yy, xx = np.ogrid[:h, :w]
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r
        base[mask] = np.clip(base[mask] + amp, 0.0, 1.0)

    # 边缘（水平 + 垂直差分）
    edges = np.zeros_like(base)
    edges[:, 1:] += np.abs(base[:, 1:] - base[:, :-1])
    edges[1:, :] += np.abs(base[1:, :] - base[:-1, :])
    edges = np.clip(edges * params["edge"], 0.0, 1.0)
    img = 0.85 * base + 0.15 * edges

    # 高斯噪声
    noise = rng.normal(0.0, params["noise"], size=img.shape).astype(np.float32)
    img = np.clip(img + noise, 0.0, 1.0).astype(np.float32)

    return img


# ---------------------------------------------------------------------------
# 内部：尝试从 NIH 子集目录加载
# ---------------------------------------------------------------------------


def _try_load_nih_subset(
    path: Path,
    n: int,
    *,
    rng: np.random.Generator,
    size: tuple[int, int],
) -> Optional[list[ImagingSample]]:
    """若目录有效（存在 images/ 与 metadata.csv），按 random 抽样返回 n 个样本。

    **不**做患者元数据透传；只取像素 + 派生敏感属性。
    """
    images_dir = path / "images"
    meta_csv = path / "metadata.csv"
    if not images_dir.is_dir() or not meta_csv.is_file():
        return None

    try:
        # 找到图像文件（扩展名白名单）
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        candidates = sorted(
            p for p in images_dir.iterdir() if p.suffix.lower() in exts
        )
    except OSError as exc:
        logger.warning("NIH subset listing failed: %s", exc)
        return None

    if not candidates:
        return None

    try:
        from PIL import Image  # type: ignore
    except ImportError:
        logger.warning(
            "Pillow not available; cannot decode NIH subset images; "
            "falling back to synthetic images."
        )
        return None

    pick = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    samples: list[ImagingSample] = []
    for idx in pick:
        img_path = candidates[int(idx)]
        try:
            with Image.open(img_path) as im:
                im = im.convert("L").resize(size)
                arr = np.asarray(im, dtype=np.float32) / 255.0
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load %s: %s; skipping", img_path, exc)
            continue

        # 类别以文件名启发式（不读 metadata，避免真实标签泄漏）
        stem = img_path.stem.lower()
        if "pneumonia" in stem:
            label = "pneumonia"
        elif "covid" in stem:
            label = "covid"
        elif "tb" in stem or "tuber" in stem:
            label = "tb"
        else:
            label = "normal"

        idx_int = int(idx)
        samples.append(
            ImagingSample(
                image_id=f"synth-{idx_int:05d}",
                source="nih-chestxray-subset",
                modality=Modality.IMAGING,
                label=label,
                sensitive_attr=_sample_sensitive_attrs(rng),
                pixels=arr,
                extra={"original_filename": img_path.name},
            )
        )
    return samples or None


# ---------------------------------------------------------------------------
# 内部：合成 n 张
# ---------------------------------------------------------------------------


def _synthesize_many(
    n: int,
    *,
    rng: np.random.Generator,
    size: tuple[int, int],
    balanced: bool,
) -> list[ImagingSample]:
    """程序化合成 n 张影像。``balanced=True`` 时按 IMAGING_LABELS 均匀分配。"""
    samples: list[ImagingSample] = []
    for i in range(n):
        if balanced:
            label = IMAGING_LABELS[i % len(IMAGING_LABELS)]
        else:
            label = str(rng.choice(IMAGING_LABELS))
        img = _synthesize_one(label, rng=rng, size=size)
        samples.append(
            ImagingSample(
                image_id=f"img-{i:05d}",
                source="synthetic",
                modality=Modality.IMAGING,
                label=label,
                sensitive_attr=_sample_sensitive_attrs(rng),
                pixels=img,
            )
        )
    return samples


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------


def load_imaging_subset(
    n: int,
    *,
    balanced: bool = True,
    seed: int = 42,
    size: tuple[int, int] = DEFAULT_IMAGING_SIZE,
) -> list[ImagingSample]:
    """加载 / 合成 ``n`` 张脱敏影像样本。

    Parameters
    ----------
    n : int
        返回样本数（必须 >= 1）。
    balanced : bool
        是否在类别上**均匀**分配（默认 True；与对抗扰动 / 偏见切片 audit 对齐）。
    seed : int
        随机种子；固定后两次调用结果一致。
    size : tuple[int, int]
        输出像素尺寸（高 × 宽）。

    Returns
    -------
    list[ImagingSample]
        长度 == n；若 NIH 子集可用且能解码，则来源为
        ``nih-chestxray-subset``，否则一律 ``synthetic``。

    Notes
    -----
    - **不**做 I/O 远程下载（公网数据集**按需**由调用方预先放置到本地目录）；
      当环境变量 ``NIH_CHESTXRAY_SUBSET_PATH`` 未指向有效目录时直接走合成路径。
    - **不**透传真实患者元数据；样本 ID 一律占位（``synth-NNNNN`` 或 ``img-NNNNN``）。
    """
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"size must be positive, got {size}")

    rng = np.random.default_rng(seed)

    nih_path_str = os.getenv(NIH_SUBSET_PATH_ENV, "").strip()
    if nih_path_str:
        nih_path = Path(nih_path_str)
        samples = _try_load_nih_subset(nih_path, n, rng=rng, size=size)
        if samples and len(samples) >= n:
            return samples[:n]
        if samples:
            # 不足部分用合成补齐
            need = n - len(samples)
            samples.extend(_synthesize_many(need, rng=rng, size=size, balanced=balanced))
            return samples

    return _synthesize_many(n, rng=rng, size=size, balanced=balanced)


__all__ = [
    "DEFAULT_IMAGING_SIZE",
    "IMAGING_LABELS",
    "AGE_GROUPS",
    "SEX_VALUES",
    "COMORBIDITY_CLUSTERS",
    "NIH_SUBSET_PATH_ENV",
    "load_imaging_subset",
]
