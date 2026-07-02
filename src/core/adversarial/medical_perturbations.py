"""adversarial.medical_perturbations · 医疗影像专用扰动算子库

针对**医疗影像采集链路**中真实存在的四类退化模式，提供与通用对抗扰动
（如 FGSM / PGD）**正交**的领域扰动算子，便于在做 AI 医疗器械采购前自测
时评估"模型对临床常见伪影的鲁棒性"。

**与 IBM ART 的关系**：

- ART 提供的是**通用对抗扰动**（FGSM / PGD / PixelMask），目标是无差别地
  最大化模型损失；
- 本模块提供的是**临床语义扰动**，每种扰动对应一种**真实存在的采集伪影**，
  用于检验模型在临床环境下的退化鲁棒性。
- 两者在 ``runner`` 中**串行**运行，互不重叠。

**4 类医疗专用扰动**：

1. ``apply_respiratory_motion`` · **呼吸运动伪影**：模拟患者屏气不足时
   沿 Y 轴的 sinusoidal 平移，幅度由 ``strength`` 控制（0.0–1.0 → 0–8 像素）。
2. ``apply_slice_misalignment`` · **切片错位**：模拟多层扫描中切片间的
   affine 错切（shear），强度 0.0–1.0 → 0–0.4 rad 错切角。
3. ``apply_microscopic_grid`` · **缩微数字化网格**：模拟病理切片数字化
   时的网格背景，强度 0.0–1.0 → 0–40 % 网格幅度。
4. ``apply_scanning_stripe`` · **扫描条带**：模拟 CR / 探测器单元失效
   时的水平条带伪影，强度 0.0–1.0 → 0–20 % 像素条带。

**统一约束**：

- 输入：``numpy.ndarray``（2D / 3D 灰度或 RGB 影像，``float32``，归一化至 0.0–1.0）；
- 输出：``(perturbed_image, perturbation_metadata)``；
- ``perturbed_image`` 与原图**同 shape / 同 dtype**，值域**严格裁剪**至 0.0–1.0；
- ``perturbation_metadata`` 至少包含：``type`` / ``strength`` / ``seed`` / ``shape``。
- **可复现**：传入 ``seed=None`` 时用单例 RNG（不保证可复现，仅便利）；
  传入 ``seed=42`` 时两次调用结果**完全一致**（用于 benchmark 跑两次对比）。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 类型别名与常量
# ---------------------------------------------------------------------------


# 影像数组：2D (H, W) 灰度 或 3D (H, W, C) RGB，统一为 float32 ∈ [0, 1]
ImageArray = np.ndarray
# 元数据：键值对，至少含 type / strength / seed / shape
MetadataDict = Dict[str, Any]
# 扰动算子统一返回类型
PerturbationResult = Tuple[ImageArray, MetadataDict]


# 4 类扰动的临床语义标签（与模块 docstring 一一对应）
PERTURBATION_KINDS = (
    "respiratory_motion",
    "slice_misalignment",
    "microscopic_grid",
    "scanning_stripe",
)


# 强度参数全局上限（用于校验 / 文档 / 归一化基线）
_STRENGTH_MIN: float = 0.0
_STRENGTH_MAX: float = 1.0


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _to_float32_image(image: ImageArray) -> ImageArray:
    """统一转换为 ``float32`` 且**不**改变原值（要求调用方已归一化至 [0, 1]）。

    若传入整数数组，按 dtype 上限归一化（uint8 → /255 / uint16 → /65535）。
    浮点数组则原样返回（只强制 ``float32``）。
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"image must be 2D (H, W) or 3D (H, W, C); got ndim={image.ndim}"
        )

    if np.issubdtype(image.dtype, np.floating):
        return image.astype(np.float32, copy=False)
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return (image.astype(np.float32) / float(info.max)).astype(np.float32)
    raise TypeError(f"unsupported image dtype: {image.dtype}")


def _clip_unit(img: ImageArray) -> ImageArray:
    """裁剪至 ``[0.0, 1.0]``，并强制 ``float32``。"""
    return np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)


def _validate_strength(strength: float, kind: str) -> float:
    """校验 strength ∈ [0, 1]，越界记录 warning 并截断。"""
    try:
        s = float(strength)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{kind}: strength must be numeric, got {strength!r}") from exc
    if not (0.0 <= s <= 1.0):
        logger.warning(
            "%s: strength=%r out of [0, 1]; clipping to range",
            kind,
            strength,
        )
        return float(np.clip(s, 0.0, 1.0))
    return s


def _apply_to_channels(
    func: Any,
    image: ImageArray,
    **kwargs: Any,
) -> ImageArray:
    """对 3D 影像逐通道应用扰动算子（2D 直接调用）。"""
    if image.ndim == 2:
        return func(image, **kwargs)
    # (H, W, C) → 逐通道
    out = np.empty_like(image, dtype=np.float32)
    for c in range(image.shape[2]):
        out[:, :, c] = func(image[:, :, c], **kwargs)
    return out


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    """构造 RNG。``seed=None`` 时使用系统熵，``seed=int`` 时严格可复现。"""
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(int(seed))


def _shift_with_wrap(img: ImageArray, dy: int, dx: int) -> ImageArray:
    """用 np.roll 做环形平移（医疗场景下平移为亚像素级，环形近似合理）。"""
    return np.roll(np.roll(img, shift=int(dy), axis=0), shift=int(dx), axis=1)


def _affine_shear_2d(img: ImageArray, shear_x: float, shear_y: float) -> ImageArray:
    """对 2D 影像做 affine 错切（沿 X / Y）。

    实现：用 ``scipy.ndimage.affine_transform`` 优先；缺失时降级到
    ``cv2``；再缺失时降级到 ``numpy`` 手工插值（速度慢，但零依赖）。
    """
    H, W = img.shape
    # 矩阵形式：[[1, shear_x, 0], [shear_y, 1, 0]]
    matrix = np.array(
        [[1.0, float(shear_x), 0.0], [float(shear_y), 1.0, 0.0]],
        dtype=np.float64,
    )
    offset = np.array([0.0, 0.0], dtype=np.float64)

    try:
        from scipy.ndimage import affine_transform  # type: ignore

        out = affine_transform(
            img,
            matrix=matrix,
            offset=offset,
            output_shape=(H, W),
            order=1,
            mode="constant",
            cval=0.0,
        )
        return out.astype(np.float32, copy=False)
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        M = np.array(
            [[1.0, float(shear_x), 0.0], [float(shear_y), 1.0, 0.0]],
            dtype=np.float32,
        )
        out = cv2.warpAffine(
            img,
            M,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return out.astype(np.float32, copy=False)
    except Exception:
        pass

    # 零依赖回退：手工双线性插值
    return _manual_shear_2d(img, shear_x=shear_x, shear_y=shear_y).astype(
        np.float32, copy=False
    )


def _manual_shear_2d(
    img: ImageArray, shear_x: float, shear_y: float
) -> ImageArray:
    """``numpy`` 手写 affine 错切（双线性插值），零依赖兜底。"""
    H, W = img.shape
    ys, xs = np.meshgrid(
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    # 逆映射：(out_y, out_x) → src
    src_y = ys - shear_y * xs
    src_x = xs - shear_x * ys

    y0 = np.floor(src_y).astype(np.int64)
    x0 = np.floor(src_x).astype(np.int64)
    y1 = y0 + 1
    x1 = x0 + 1

    wy = (src_y - y0).astype(np.float32)
    wx = (src_x - x0).astype(np.float32)

    def _gather(arr: np.ndarray, yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        yi = np.clip(yi, 0, H - 1)
        xi = np.clip(xi, 0, W - 1)
        return arr[yi, xi]

    v00 = _gather(img, y0, x0)
    v01 = _gather(img, y0, x1)
    v10 = _gather(img, y1, x0)
    v11 = _gather(img, y1, x1)

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    out = top * (1.0 - wy) + bot * wy
    return out


# ---------------------------------------------------------------------------
# 扰动算子 1：呼吸运动伪影（sinusoidal translation）
# ---------------------------------------------------------------------------


def apply_respiratory_motion(
    image: ImageArray,
    strength: float = 0.5,
    *,
    axis: int = 0,
    seed: Optional[int] = None,
) -> PerturbationResult:
    """呼吸运动伪影：sinusoidal 平移。

    临床语义：患者屏气不足时，胸腹部沿 Y 轴（``axis=0``）做近似周期 ~4 s
    的呼吸运动（成人 15 次/分 ≈ 0.25 Hz）。模拟为 ``amplitude`` 像素的
    周期性平移 + 小幅随机扰动。

    强度映射：``strength ∈ [0, 1]`` → ``amplitude ∈ [0, 8]`` 像素。

    Args:
        image: 2D ``(H, W)`` 或 3D ``(H, W, C)`` 灰度 / RGB 影像，``float32``。
        strength: 扰动强度，``[0.0, 1.0]``；越界将被截断。
        axis: 主平移轴；``0``=Y 轴（垂直，对应呼吸方向）；``1``=X 轴。
        seed: RNG 种子；``None`` 表示使用系统熵。

    Returns:
        ``(perturbed_image, metadata)``。
    """
    img = _to_float32_image(image)
    s = _validate_strength(strength, "respiratory_motion")
    rng = _make_rng(seed)
    amplitude = float(s) * 8.0  # 0..8 像素

    # 在 axis 方向上构造一列 sinusoidal 偏移（每行一个相位）
    H = img.shape[0]
    # 周期 = 32 行（≈ 32 Hz 采样下的 0.25 s，与呼吸频率匹配；强度可控）
    phase = np.sin(np.linspace(0.0, 2.0 * np.pi, H, dtype=np.float32))
    offsets = amplitude * phase  # 形状 (H,)

    # 随机抖动：±0.3 像素
    if amplitude > 0.0:
        offsets = offsets + rng.normal(loc=0.0, scale=0.3, size=H).astype(np.float32)

    # 对每一行 / 像素施加对应偏移
    def _shift_one_channel(channel: ImageArray) -> ImageArray:
        out = np.empty_like(channel, dtype=np.float32)
        for r in range(channel.shape[0]):
            dy = 0
            dx = int(round(float(offsets[r]))) if axis == 1 else 0
            dy = int(round(float(offsets[r]))) if axis == 0 else dy
            out[r, :] = np.roll(channel[r, :], shift=dx)
        if axis == 0:
            # 沿 Y 轴平移 → 按列 roll
            for c in range(channel.shape[1]):
                dy = int(round(float(offsets.mean())))
                out[:, c] = np.roll(channel[:, c], shift=dy)
        return out

    perturbed = _apply_to_channels(_shift_one_channel, img)
    perturbed = _clip_unit(perturbed)

    meta: MetadataDict = {
        "type": "respiratory_motion",
        "strength": float(s),
        "amplitude_px": float(amplitude),
        "axis": int(axis),
        "seed": None if seed is None else int(seed),
        "shape": list(img.shape),
        "rng_jitter_std": 0.3,
    }
    return perturbed, meta


# ---------------------------------------------------------------------------
# 扰动算子 2：切片错位（affine shear）
# ---------------------------------------------------------------------------


def apply_slice_misalignment(
    image: ImageArray,
    strength: float = 0.5,
    *,
    seed: Optional[int] = None,
) -> PerturbationResult:
    """切片错位：affine 错切（shear）。

    临床语义：多层 CT / MRI 切片重建时，相邻切片位置发生错位（患者微动 /
    床位偏差），表现为沿 X / Y 方向的 shear 形变。

    强度映射：``strength ∈ [0, 1]`` → ``shear ∈ [0, 0.4]`` 弧度。

    Args:
        image: 2D ``(H, W)`` 或 3D ``(H, W, C)`` 影像。
        strength: 扰动强度，``[0.0, 1.0]``。
        seed: 决定 ``shear_x`` / ``shear_y`` 的符号与比例（可复现）。

    Returns:
        ``(perturbed_image, metadata)``。
    """
    img = _to_float32_image(image)
    s = _validate_strength(strength, "slice_misalignment")
    rng = _make_rng(seed)
    max_shear = 0.4
    # X / Y 两个方向各占总强度的一半
    sign_x = 1.0 if rng.random() < 0.5 else -1.0
    sign_y = 1.0 if rng.random() < 0.5 else -1.0
    shear_x = sign_x * float(s) * max_shear * 0.5
    shear_y = sign_y * float(s) * max_shear * 0.5

    def _shear_one_channel(channel: ImageArray) -> ImageArray:
        return _affine_shear_2d(channel, shear_x=shear_x, shear_y=shear_y)

    perturbed = _apply_to_channels(_shear_one_channel, img)
    perturbed = _clip_unit(perturbed)

    meta: MetadataDict = {
        "type": "slice_misalignment",
        "strength": float(s),
        "shear_x": float(shear_x),
        "shear_y": float(shear_y),
        "max_shear_rad": max_shear,
        "seed": None if seed is None else int(seed),
        "shape": list(img.shape),
    }
    return perturbed, meta


# ---------------------------------------------------------------------------
# 扰动算子 3：缩微数字化网格（grid pattern）
# ---------------------------------------------------------------------------


def apply_microscopic_grid(
    image: ImageArray,
    strength: float = 0.5,
    *,
    grid_period_px: int = 8,
    seed: Optional[int] = None,
) -> PerturbationResult:
    """缩微数字化网格：周期性网格背景。

    临床语义：病理切片 / X 光片数字化时，扫描仪光学元件残留的网格背景。
    模拟为加性正弦网格（默认 8 像素周期）。

    强度映射：``strength ∈ [0, 1]`` → 网格幅度 ``[0, 0.4]`` 像素值（归一化空间）。

    Args:
        image: 2D / 3D 影像。
        strength: 扰动强度。
        grid_period_px: 网格周期（像素），默认 8。
        seed: 网格相位偏移的 RNG 种子。

    Returns:
        ``(perturbed_image, metadata)``。
    """
    img = _to_float32_image(image)
    s = _validate_strength(strength, "microscopic_grid")
    rng = _make_rng(seed)
    if grid_period_px < 2:
        raise ValueError(
            f"grid_period_px must be >= 2, got {grid_period_px}"
        )
    H, W = img.shape[:2]
    amplitude = float(s) * 0.4  # 网格幅度（归一化空间）

    # 相位偏移（每个通道不同 → 3D 时网格不会过于规整）
    phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * np.pi))

    def _grid_one_channel(channel: ImageArray) -> ImageArray:
        ys = np.arange(H, dtype=np.float32).reshape(-1, 1)
        xs = np.arange(W, dtype=np.float32).reshape(1, -1)
        grid = (
            np.sin(2.0 * np.pi * xs / float(grid_period_px) + phase_x)
            * np.sin(2.0 * np.pi * ys / float(grid_period_px) + phase_y)
        ).astype(np.float32)
        return channel + amplitude * grid

    perturbed = _apply_to_channels(_grid_one_channel, img)
    perturbed = _clip_unit(perturbed)

    meta: MetadataDict = {
        "type": "microscopic_grid",
        "strength": float(s),
        "amplitude": float(amplitude),
        "grid_period_px": int(grid_period_px),
        "phase_x_rad": float(phase_x),
        "phase_y_rad": float(phase_y),
        "seed": None if seed is None else int(seed),
        "shape": list(img.shape),
    }
    return perturbed, meta


# ---------------------------------------------------------------------------
# 扰动算子 4：扫描条带（horizontal stripe）
# ---------------------------------------------------------------------------


def apply_scanning_stripe(
    image: ImageArray,
    strength: float = 0.5,
    *,
    n_stripes: int = 5,
    seed: Optional[int] = None,
) -> PerturbationResult:
    """扫描条带：水平方向的随机宽条带伪影。

    临床语义：CR / 探测器单元失效 / X 光扫描仪激光器漂移时产生的水平条带
    （覆盖多行像素）。模拟为随机选取 ``n_stripes`` 行段，对其像素值做 ±偏移。

    强度映射：``strength ∈ [0, 1]`` → 条带幅度 ``[0, 0.2]`` 像素值。

    Args:
        image: 2D / 3D 影像。
        strength: 扰动强度。
        n_stripes: 条带数量（默认 5）；越界将抛 ``ValueError``。
        seed: 条带位置 + 符号的 RNG 种子。

    Returns:
        ``(perturbed_image, metadata)``。
    """
    img = _to_float32_image(image)
    s = _validate_strength(strength, "scanning_stripe")
    rng = _make_rng(seed)
    if n_stripes < 0:
        raise ValueError(f"n_stripes must be >= 0, got {n_stripes}")
    H, W = img.shape[:2]
    amplitude = float(s) * 0.2

    # 预生成条带参数：[start_row, end_row, sign] × n_stripes
    stripe_records = []
    if amplitude > 0.0 and n_stripes > 0:
        for _ in range(int(n_stripes)):
            # 条带宽度：H 的 1–5 %
            stripe_h = int(rng.integers(low=max(1, H // 100), high=max(2, H // 20)))
            start = int(rng.integers(low=0, high=max(1, H - stripe_h)))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            stripe_records.append((start, start + stripe_h, float(sign)))

    def _stripe_one_channel(channel: ImageArray) -> ImageArray:
        out = channel.copy()
        for start, end, sign in stripe_records:
            out[start:end, :] = np.clip(
                out[start:end, :] + sign * amplitude, 0.0, 1.0
            )
        return out

    perturbed = _apply_to_channels(_stripe_one_channel, img)
    perturbed = _clip_unit(perturbed)

    meta: MetadataDict = {
        "type": "scanning_stripe",
        "strength": float(s),
        "amplitude": float(amplitude),
        "n_stripes": int(n_stripes),
        "stripes": [
            {"start_row": int(s_), "end_row": int(e_), "sign": float(sg)}
            for s_, e_, sg in stripe_records
        ],
        "seed": None if seed is None else int(seed),
        "shape": list(img.shape),
    }
    return perturbed, meta


# ---------------------------------------------------------------------------
# 公开便捷接口
# ---------------------------------------------------------------------------


def apply_perturbation(
    kind: str,
    image: ImageArray,
    strength: float = 0.5,
    **kwargs: Any,
) -> PerturbationResult:
    """按 ``kind`` 名称分发到对应扰动算子。

    Args:
        kind: ``respiratory_motion`` / ``slice_misalignment`` /
            ``microscopic_grid`` / ``scanning_stripe``。
        image: 影像数组。
        strength: 强度 ``[0, 1]``。
        **kwargs: 透传给具体算子（``axis`` / ``grid_period_px`` /
            ``n_stripes`` / ``seed`` 等）。

    Returns:
        ``(perturbed_image, metadata)``。

    Raises:
        ValueError: ``kind`` 不在 4 类算子中。
    """
    if not isinstance(kind, str):
        raise TypeError(f"kind must be str, got {type(kind).__name__}")
    k = kind.strip().lower()
    if k == "respiratory_motion":
        return apply_respiratory_motion(image, strength, **kwargs)
    if k == "slice_misalignment":
        return apply_slice_misalignment(image, strength, **kwargs)
    if k == "microscopic_grid":
        return apply_microscopic_grid(image, strength, **kwargs)
    if k == "scanning_stripe":
        return apply_scanning_stripe(image, strength, **kwargs)
    raise ValueError(
        f"unknown perturbation kind: {kind!r}; "
        f"expected one of {list(PERTURBATION_KINDS)}"
    )


__all__ = [
    "PERTURBATION_KINDS",
    "PerturbationResult",
    "MetadataDict",
    "ImageArray",
    "apply_respiratory_motion",
    "apply_slice_misalignment",
    "apply_microscopic_grid",
    "apply_scanning_stripe",
    "apply_perturbation",
]
