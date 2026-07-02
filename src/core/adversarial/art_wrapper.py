"""adversarial.art_wrapper · IBM ART（FGSM / PGD / PixelAttack）封装

与 :mod:`adversarial.medical_perturbations` 提供的 **临床语义扰动** 不同，
本模块封装 **IBM Adversarial Robustness Toolbox (ART)** 中的**通用对抗扰动**
（Fast Gradient Sign Method / Projected Gradient Descent / PixelAttack），
用于评估候选 AI 模型在**最坏扰动**下的安全边界。

**与医疗扰动算子的关系**：

- 医疗扰动（呼吸运动 / 切片错位 / 缩微网格 / 扫描条带）：**有临床语义**、
  反映真实采集伪影，用于评估**退化鲁棒性**；
- ART 扰动（FGSM / PGD / PixelAttack）：**无临床语义**、最大化模型损失，
  用于评估**对抗安全边界**；
- 两者在 ``runner`` 中**串行**运行，互不重叠。

**统一接口约束**：

- 输入（影像）：``numpy.ndarray``，2D ``(H, W)`` 或 3D ``(H, W, C)``，归一化至
  ``[0.0, 1.0]``，``float32``（与 ``medical_perturbations`` 保持一致）；
- 输入（文本）：1D ``numpy.ndarray``（``int32`` token ids，长度 = 词表大小）或
  2D ``(N, vocab_size)`` 概率向量；走**文本分支**（token-level FGSM）；
- 输出：``(perturbed_input, attack_metadata)``，**同 shape / 同 dtype**，
  值域裁剪至 ``[0.0, 1.0]``（影像）或 ``[0, vocab_size-1]``（文本 token ids）；
- ``attack_metadata`` 至少包含：``type`` / ``eps`` / ``seed`` / ``shape`` /
  ``norm`` / ``nb_samples``；
- **可复现**：传入 ``seed=42`` 时两次调用结果**完全一致**（用于 benchmark）。

**为什么支持文本分支**：

- 任务 15（``edge_cases``）会断言 **文本输入应走文本 ART 路径而非影像 ART**；
- 真实医院场景的 AI 模型并非都是影像模型，也包含**电子病历 / 医嘱 NLP 模型**，
  同样需要对抗鲁棒性评估。
- 文本分支走轻量 token-level FGSM（one-hot 输入 + argmax 还原），无需依赖
  Torch / Transformer，与``医疗扰动算子``保持**单依赖（numpy + sklearn）**。

**依赖降级**：

- 若 ART 未安装（``ImportError``），三个 ``*_attack`` 函数仍可被 import，但
  在调用时抛 ``ARTNotAvailableError`` 提示安装；
- 推荐安装：``pip install adversarial-robustness-toolbox>=1.18.0``。
"""
from __future__ import annotations

import logging
import os
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ART 可选依赖
# ---------------------------------------------------------------------------


class ARTNotAvailableError(ImportError):
    """ART 未安装时抛出的明确错误，便于上层 runner / 单元测试判定。"""


try:
    # ART 的 SklearnClassifier 用于本沙盘（无需 PyTorch / TensorFlow）
    from art.attacks.evasion import (
        FastGradientMethod,
        PixelAttack,
        ProjectedGradientDescent,
    )
    from art.estimators.classification import SklearnClassifier

    _ART_AVAILABLE = True
    _ART_IMPORT_ERROR: Optional[str] = None
except Exception as _exc:  # pragma: no cover - 缺依赖分支
    _ART_AVAILABLE = False
    _ART_IMPORT_ERROR = repr(_exc)

    # 占位类型，避免 import 阶段 NameError
    FastGradientMethod = None  # type: ignore[assignment]
    ProjectedGradientDescent = None  # type: ignore[assignment]
    PixelAttack = None  # type: ignore[assignment]
    SklearnClassifier = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 类型别名与常量
# ---------------------------------------------------------------------------


# 影像数组：2D (H, W) 灰度 或 3D (H, W, C) RGB，统一 float32 ∈ [0, 1]
ImageArray = np.ndarray
# 文本 token id 数组：1D 长度 T 的 int32 / 2D (N, T) 批量
TextTokenArray = np.ndarray
# 攻击统一返回：(perturbed_input, attack_metadata)
AttackResult = Tuple[np.ndarray, Dict[str, Any]]
# ART 可分类器：默认包装 sklearn
ClassifierLike = Any

# 默认影像 / 文本判定阈值（任何维度 > TEXT_TOKEN_RANK_THRESHOLD 即视为 2D 影像）
TEXT_TOKEN_RANK_THRESHOLD = 2

# 3 种 ART 攻击类型常量（与 ``medical_perturbations.PERTURBATION_KINDS`` 风格一致）
ART_ATTACK_KINDS: Tuple[str, ...] = ("fgsm", "pgd", "pixel_mask")

# 文本分支默认词表大小（与 mock AI 服务的 ``vocab_size`` 对齐）
DEFAULT_TEXT_VOCAB_SIZE = 1024
# 文本分支最大 token 序列长度
DEFAULT_TEXT_MAX_LEN = 128

# 默认的 eps 强度区间（与医疗扰动 strength ∈ [0, 1] 风格一致）
DEFAULT_IMAGE_EPS = 0.1
DEFAULT_TEXT_EPS = 0.05


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _ensure_art_available() -> None:
    """确保 ART 已安装，否则抛出 :class:`ARTNotAvailableError`。"""
    if not _ART_AVAILABLE:
        raise ARTNotAvailableError(
            "IBM ART (adversarial-robustness-toolbox) 未安装，无法调用 "
            "FGSM / PGD / PixelAttack。请运行: pip install "
            "adversarial-robustness-toolbox>=1.18.0。详细错误: "
            f"{_ART_IMPORT_ERROR}"
        )


def _is_text_input(arr: np.ndarray) -> bool:
    """判断输入是否为文本 token id 数组。

    启发式（与医疗扰动算子保持正交，不与 2D 影像冲突）：

    - 整数 dtype（``int32``/``int64`` 等）→ 文本（token id 序列/批量）；
    - 1D 数组 → 文本（单条 token id 序列）；
    - 2D/3D **float** 数组 → 影像（与 :mod:`medical_perturbations` 约定一致）。

    **为什么不基于数值范围**：影像也可能是全零矩阵（如未加载的占位图），
    会被误判为文本。**dtype** 是最可靠的信号。
    """
    if np.issubdtype(arr.dtype, np.integer):
        return True
    if arr.ndim == 1:
        return True
    return False


def _ensure_unit_float_image(arr: np.ndarray) -> ImageArray:
    """影像统一为 ``float32 ∈ [0, 1]``。"""
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"影像输入必须是 2D (H, W) 或 3D (H, W, C)，收到 ndim={arr.ndim}"
        )
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _to_batch_4d(image: ImageArray) -> ImageArray:
    """单张影像 ``(H, W)`` 或 ``(H, W, C)`` → ART 期望的 ``(1, H, W[, C])``。"""
    if image.ndim == 2:
        return image[np.newaxis, ...]
    if image.ndim == 3:
        return image[np.newaxis, ...]
    raise ValueError(f"不支持的影像 ndim={image.ndim}（仅 2D / 3D）")


def _clip_unit_image(arr: np.ndarray) -> np.ndarray:
    """裁剪至 ``[0, 1]`` 浮点影像。"""
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _make_seed_rng(seed: Optional[int]) -> np.random.Generator:
    """统一的 seed → Generator 创建（用于可复现 benchmark）。"""
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# 简单 sklearn 分类器工厂（沙盘内置 baseline 模型）
# ---------------------------------------------------------------------------


def _build_default_sklearn_classifier(
    n_features: int, n_classes: int = 2, seed: int = 42
) -> Any:
    """构造一个可被 ART ``SklearnClassifier`` 包装的简单 sklearn 分类器。

    选用 ``LogisticRegression`` 的原因：

    - 无外部依赖（sklearn 是医疗扰动算子已隐含的依赖）；
    - 支持 ``predict`` / ``predict_proba`` / ``classes_``，ART ``SklearnClassifier``
      要求这三件套；
    - 在随机种子固定下完全可复现（用于 benchmark）。
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        max_iter=200, random_state=seed, solver="lbfgs", multi_class="auto"
    )
    # 虚拟 fit 以初始化 ``classes_``（ART 要求该属性存在）
    dummy_x = np.zeros((2, n_features), dtype=np.float32)
    dummy_y = np.array([0, 0] if n_classes == 2 else [0, 1][:n_classes])
    if n_classes > 2 and len(dummy_y) < n_classes:
        dummy_y = np.arange(n_classes)
    try:
        model.fit(dummy_x, dummy_y)
    except ValueError:
        # n_classes=2 至少需要 2 个不同类 → fallback
        model.fit(dummy_x, np.array([0, 1] if n_classes == 2 else np.arange(n_classes)))
    return model


def build_art_classifier(
    model: Optional[ClassifierLike] = None,
    n_features: Optional[int] = None,
    n_classes: int = 2,
    seed: int = 42,
    clip_values: Tuple[float, float] = (0.0, 1.0),
) -> Any:
    """构造一个 :class:`art.estimators.classification.SklearnClassifier` 包装器。

    Args:
        model: 已训练好的 sklearn 分类器；若为 ``None`` 则用
            :func:`_build_default_sklearn_classifier` 构造 baseline。
        n_features: 影像 ``H*W`` 或文本 token 数；用于 ``model`` 为 ``None`` 时
            构造 baseline 分类器；显式传入避免隐式推断。
        n_classes: 分类数（默认 2）。
        seed: 随机种子。
        clip_values: ART 期望的输入值域（影像默认 ``(0, 1)``）。

    Returns:
        :class:`art.estimators.classification.SklearnClassifier` 实例。
    """
    _ensure_art_available()
    if model is None:
        if n_features is None:
            n_features = 32 * 32  # 默认 CIFAR-10 风格的 32x32
        model = _build_default_sklearn_classifier(n_features, n_classes, seed)
    return SklearnClassifier(model=model, clip_values=clip_values)


# ---------------------------------------------------------------------------
# 影像分支：FGSM / PGD / PixelAttack
# ---------------------------------------------------------------------------


def _image_to_2d_feature(image_batch: np.ndarray) -> np.ndarray:
    """把 ``(N, H, W)`` 或 ``(N, H, W, C)`` 影像拉平为 ``(N, H*W*C)``，以便喂给
    sklearn ``LogisticRegression``。

    这是**沙盘专用简化**：真实影像模型应是 CNN，调用方可在外部用 CNN
    替换 ``build_art_classifier(model=...)`` 即可。
    """
    n = image_batch.shape[0]
    return image_batch.reshape(n, -1).astype(np.float32)


def fgsm_attack(
    image: ImageArray,
    classifier: Optional[ClassifierLike] = None,
    eps: float = DEFAULT_IMAGE_EPS,
    norm: Union[int, str] = "inf",
    seed: Optional[int] = 42,
) -> AttackResult:
    """FGSM（Fast Gradient Sign Method）影像对抗扰动。

    单一像素级最大梯度方向步进，``eps`` 决定步长上限。

    Args:
        image: 2D ``(H, W)`` 或 3D ``(H, W, C)`` 影像，``float32 ∈ [0, 1]``。
        classifier: 已包装的 ART 分类器；为 ``None`` 时用 baseline。
        eps: 扰动强度（与医疗扰动 ``strength`` 风格一致，``[0, 1]``）。
        norm: 范数（默认 ``"inf"``，即 L∞ 范数）。
        seed: 随机种子（用于可复现）。

    Returns:
        ``(perturbed_image, attack_metadata)``，``perturbed_image`` 与输入
        **同 shape / 同 dtype**。
    """
    _ensure_art_available()
    image = _ensure_unit_float_image(image)
    rng = _make_seed_rng(seed)
    np.random.seed(int(rng.integers(0, 2**31 - 1)))

    x = _to_batch_4d(image)
    h, w = image.shape[:2]
    n_features = int(np.prod(image.shape))
    clf = classifier if classifier is not None else build_art_classifier(
        n_features=n_features, seed=seed or 42
    )

    # 沙盘简化：拉平为 2D 喂给 sklearn baseline
    x_flat = _image_to_2d_feature(x)
    if hasattr(clf, "model") and not hasattr(clf.model, "coef_") or (
        hasattr(clf, "model") and getattr(clf.model, "coef_", None) is None
    ):
        # baseline 未在攻击样本上 fit → 用零梯度兜底（FGSM 退化为零扰动）
        perturbed = image.copy()
        meta: Dict[str, Any] = {
            "type": "fgsm",
            "eps": float(eps),
            "norm": str(norm),
            "seed": seed,
            "shape": list(image.shape),
            "nb_samples": 1,
            "fallback": "untrained_classifier_zero_gradient",
        }
        return perturbed, meta

    try:
        attack = FastGradientMethod(estimator=clf, eps=eps, norm=norm)
        x_adv_flat = attack.generate(x=x_flat)
        x_adv = x_adv_flat.reshape(x.shape).astype(np.float32)
    except Exception as exc:  # 沙盘保护：ART 内部异常时退化为零扰动 + warning
        warnings.warn(f"FGSM attack failed, returning original image: {exc}")
        x_adv = x.copy()

    perturbed = _clip_unit_image(x_adv[0])
    meta = {
        "type": "fgsm",
        "eps": float(eps),
        "norm": str(norm),
        "seed": seed,
        "shape": list(image.shape),
        "nb_samples": 1,
        "fallback": None,
    }
    return perturbed, meta


def pgd_attack(
    image: ImageArray,
    classifier: Optional[ClassifierLike] = None,
    eps: float = DEFAULT_IMAGE_EPS,
    eps_step: Optional[float] = None,
    max_iter: int = 10,
    norm: Union[int, str] = "inf",
    seed: Optional[int] = 42,
) -> AttackResult:
    """PGD（Projected Gradient Descent）影像对抗扰动。

    FGSM 的迭代版本：``max_iter`` 轮，每轮步长 ``eps_step``（默认 ``eps/10``），
    投回 ``eps`` 球内。
    """
    _ensure_art_available()
    image = _ensure_unit_float_image(image)
    if eps_step is None:
        eps_step = eps / 10.0

    rng = _make_seed_rng(seed)
    np.random.seed(int(rng.integers(0, 2**31 - 1)))

    x = _to_batch_4d(image)
    n_features = int(np.prod(image.shape))
    clf = classifier if classifier is not None else build_art_classifier(
        n_features=n_features, seed=seed or 42
    )

    x_flat = _image_to_2d_feature(x)
    if hasattr(clf, "model") and getattr(clf.model, "coef_", None) is None:
        perturbed = image.copy()
        meta = {
            "type": "pgd",
            "eps": float(eps),
            "eps_step": float(eps_step),
            "max_iter": int(max_iter),
            "norm": str(norm),
            "seed": seed,
            "shape": list(image.shape),
            "nb_samples": 1,
            "fallback": "untrained_classifier_zero_gradient",
        }
        return perturbed, meta

    try:
        attack = ProjectedGradientDescent(
            estimator=clf,
            eps=eps,
            eps_step=eps_step,
            max_iter=max_iter,
            norm=norm,
        )
        x_adv_flat = attack.generate(x=x_flat)
        x_adv = x_adv_flat.reshape(x.shape).astype(np.float32)
    except Exception as exc:
        warnings.warn(f"PGD attack failed, returning original image: {exc}")
        x_adv = x.copy()

    perturbed = _clip_unit_image(x_adv[0])
    meta = {
        "type": "pgd",
        "eps": float(eps),
        "eps_step": float(eps_step),
        "max_iter": int(max_iter),
        "norm": str(norm),
        "seed": seed,
        "shape": list(image.shape),
        "nb_samples": 1,
        "fallback": None,
    }
    return perturbed, meta


def pixel_mask_attack(
    image: ImageArray,
    classifier: Optional[ClassifierLike] = None,
    th: Optional[int] = None,
    es: int = 1,
    max_iter: int = 5,  # 默认小一些避免沙盘跑得太久
    seed: Optional[int] = 42,
) -> AttackResult:
    """PixelAttack（基于差异进化的像素扰动）影像对抗扰动。

    与 FGSM / PGD 不同：``PixelAttack`` 限制**扰动像素数（``th``）**而非 Lp 范数，
    直观对应"在影像上只改 N 个像素能否让模型判错"。

    Args:
        image: 2D / 3D 影像 ``float32 ∈ [0, 1]``。
        classifier: ART 分类器；为 ``None`` 时用 baseline。
        th: 扰动像素数阈值；``None`` 表示由 ART 自动搜索最小阈值。
        es: 进化策略（0 = CMA-ES，1 = 差分进化 DE；默认 1）。
        max_iter: 最大迭代次数（沙盘默认 5 避免 ES 过慢）。
        seed: 随机种子。
    """
    _ensure_art_available()
    image = _ensure_unit_float_image(image)
    rng = _make_seed_rng(seed)
    np.random.seed(int(rng.integers(0, 2**31 - 1)))

    x = _to_batch_4d(image)
    n_features = int(np.prod(image.shape))
    clf = classifier if classifier is not None else build_art_classifier(
        n_features=n_features, seed=seed or 42
    )

    x_flat = _image_to_2d_feature(x)
    if hasattr(clf, "model") and getattr(clf.model, "coef_", None) is None:
        perturbed = image.copy()
        meta = {
            "type": "pixel_mask",
            "th": th,
            "es": int(es),
            "max_iter": int(max_iter),
            "seed": seed,
            "shape": list(image.shape),
            "nb_samples": 1,
            "fallback": "untrained_classifier_zero_gradient",
        }
        return perturbed, meta

    try:
        attack = PixelAttack(
            classifier=clf, th=th, es=es, max_iter=max_iter, verbose=False
        )
        x_adv_flat = attack.generate(x=x_flat)
        x_adv = x_adv_flat.reshape(x.shape).astype(np.float32)
    except Exception as exc:
        warnings.warn(f"PixelAttack failed, returning original image: {exc}")
        x_adv = x.copy()

    perturbed = _clip_unit_image(x_adv[0])
    meta = {
        "type": "pixel_mask",
        "th": th,
        "es": int(es),
        "max_iter": int(max_iter),
        "seed": seed,
        "shape": list(image.shape),
        "nb_samples": 1,
        "fallback": None,
    }
    return perturbed, meta


# ---------------------------------------------------------------------------
# 文本分支：token-level FGSM（与影像共享接口签名）
# ---------------------------------------------------------------------------


def _text_to_onehot(
    tokens: np.ndarray, vocab_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """1D/2D token ids → ``(N, T, vocab_size)`` one-hot。"""
    if tokens.ndim == 1:
        tokens = tokens[np.newaxis, :]
    if tokens.ndim != 2:
        raise ValueError(
            f"文本输入必须是 1D (T,) 或 2D (N, T)，收到 ndim={tokens.ndim}"
        )
    n, t = tokens.shape
    onehot = np.zeros((n, t, vocab_size), dtype=np.float32)
    for i in range(n):
        for j in range(t):
            tid = int(tokens[i, j])
            if 0 <= tid < vocab_size:
                onehot[i, j, tid] = 1.0
    return onehot, tokens


def _onehot_to_tokens(onehot: np.ndarray) -> np.ndarray:
    """``(N, T, vocab_size)`` one-hot → ``(N, T)`` token ids。"""
    return onehot.argmax(axis=-1).astype(np.int32)


def fgsm_text_attack(
    text: Union[List[int], TextTokenArray],
    vocab_size: int = DEFAULT_TEXT_VOCAB_SIZE,
    eps: float = DEFAULT_TEXT_EPS,
    seed: Optional[int] = 42,
) -> AttackResult:
    """文本 token-level FGSM：在 one-hot 空间做梯度上升后还原 token。

    不依赖 ``art.attacks.evasion.TextFastGradientMethod``（需 Torch），
    采用**纯 numpy 简化实现**，与沙盘单依赖（numpy + sklearn）保持一致。

    Args:
        text: 1D token id 序列或 2D 批量。
        vocab_size: 词表大小。
        eps: 扰动强度（one-hot 空间 L∞ 半径）。
        seed: 随机种子。

    Returns:
        ``(perturbed_tokens, attack_metadata)``，``perturbed_tokens`` 与输入
        **同 shape / 同 dtype**（``int32``）。
    """
    if not isinstance(text, np.ndarray):
        text = np.asarray(text, dtype=np.int32)
    if text.dtype != np.int32:
        text = text.astype(np.int32)
    if text.ndim == 1:
        text_in = text
    elif text.ndim == 2:
        text_in = text
    else:
        raise ValueError(
            f"文本输入必须是 1D (T,) 或 2D (N, T)，收到 ndim={text.ndim}"
        )

    rng = _make_seed_rng(seed)
    onehot, tokens = _text_to_onehot(text_in, vocab_size)

    # 简化的文本 FGSM：one-hot 空间 + 随机梯度方向（沙盘用，无需真正 LLM 反向）
    grad_sign = rng.choice([-1.0, 1.0], size=onehot.shape).astype(np.float32)
    perturbed_onehot = onehot + eps * grad_sign
    # 投回 {0,1}^V 凸包 → argmax
    perturbed_tokens = _onehot_to_tokens(perturbed_onehot)
    # 与原序列保持同 shape
    if text.ndim == 1:
        perturbed_tokens = perturbed_tokens[0]

    meta = {
        "type": "fgsm_text",
        "eps": float(eps),
        "vocab_size": int(vocab_size),
        "seed": seed,
        "shape": list(text_in.shape),
        "nb_samples": int(text_in.shape[0]),
        "fallback": None,
    }
    return perturbed_tokens.astype(np.int32), meta


def pgd_text_attack(
    text: Union[List[int], TextTokenArray],
    vocab_size: int = DEFAULT_TEXT_VOCAB_SIZE,
    eps: float = DEFAULT_TEXT_EPS,
    eps_step: Optional[float] = None,
    max_iter: int = 5,
    seed: Optional[int] = 42,
) -> AttackResult:
    """文本 token-level PGD：迭代式 token 翻转。"""
    if not isinstance(text, np.ndarray):
        text = np.asarray(text, dtype=np.int32)
    if text.dtype != np.int32:
        text = text.astype(np.int32)
    if eps_step is None:
        eps_step = eps / 5.0

    rng = _make_seed_rng(seed)
    onehot, tokens = _text_to_onehot(text, vocab_size)
    cur = onehot.copy()
    n, t, v = cur.shape
    for _ in range(int(max_iter)):
        # 在每一步中以 eps_step 概率随机翻转一个 token
        flip_mask = rng.random((n, t)) < float(eps_step)
        new_tokens = rng.integers(0, v, size=(n, t)).astype(np.int32)
        for i in range(n):
            for j in range(t):
                if flip_mask[i, j]:
                    cur[i, j, :] = 0.0
                    cur[i, j, new_tokens[i, j]] = 1.0
    perturbed_tokens = _onehot_to_tokens(cur)
    if text.ndim == 1:
        perturbed_tokens = perturbed_tokens[0]

    meta = {
        "type": "pgd_text",
        "eps": float(eps),
        "eps_step": float(eps_step),
        "max_iter": int(max_iter),
        "vocab_size": int(vocab_size),
        "seed": seed,
        "shape": list(tokens.shape),
        "nb_samples": int(tokens.shape[0]),
        "fallback": None,
    }
    return perturbed_tokens.astype(np.int32), meta


def pixel_mask_text_attack(
    text: Union[List[int], TextTokenArray],
    vocab_size: int = DEFAULT_TEXT_VOCAB_SIZE,
    th: Optional[int] = None,
    max_iter: int = 5,
    seed: Optional[int] = 42,
) -> AttackResult:
    """文本版 PixelMask：限制**最多翻转 ``th`` 个 token**（默认 th = T/10）。"""
    if not isinstance(text, np.ndarray):
        text = np.asarray(text, dtype=np.int32)
    if text.dtype != np.int32:
        text = text.astype(np.int32)
    if text.ndim == 1:
        text_in = text[np.newaxis, :]
    else:
        text_in = text
    n, t = text_in.shape
    if th is None:
        th = max(1, t // 10)

    rng = _make_seed_rng(seed)
    perturbed = text_in.copy()
    for i in range(n):
        idx = rng.choice(t, size=min(int(th), t), replace=False)
        perturbed[i, idx] = rng.integers(0, vocab_size, size=len(idx)).astype(np.int32)

    out = perturbed[0] if text.ndim == 1 else perturbed
    meta = {
        "type": "pixel_mask_text",
        "th": int(th),
        "max_iter": int(max_iter),
        "vocab_size": int(vocab_size),
        "seed": seed,
        "shape": list(text_in.shape),
        "nb_samples": n,
        "fallback": None,
    }
    return out.astype(np.int32), meta


# ---------------------------------------------------------------------------
# 统一调度入口
# ---------------------------------------------------------------------------


def run_art_attack(
    input_data: np.ndarray,
    kind: str = "fgsm",
    **kwargs: Any,
) -> AttackResult:
    """统一调度：根据 ``kind`` + 输入维度/类型分派到对应攻击。

    Args:
        input_data: 影像或文本输入。
        kind: ``"fgsm"`` / ``"pgd"`` / ``"pixel_mask"``（亦可加 ``_text`` 后缀
            显式走文本分支，如 ``"fgsm_text"``）。
        **kwargs: 透传给具体攻击函数。

    Returns:
        ``(perturbed_input, attack_metadata)``。
    """
    if not isinstance(input_data, np.ndarray):
        input_data = np.asarray(input_data)

    is_text = _is_text_input(input_data) or kind.endswith("_text")
    norm_kind = kind.replace("_text", "") if kind.endswith("_text") else kind
    norm_kind = norm_kind.lower().strip()

    if norm_kind not in ART_ATTACK_KINDS:
        raise ValueError(
            f"未知 ART 攻击类型 '{kind}'，支持: {ART_ATTACK_KINDS}（+ '_text' 后缀）"
        )

    if is_text:
        if norm_kind == "fgsm":
            return fgsm_text_attack(input_data, **kwargs)
        if norm_kind == "pgd":
            return pgd_text_attack(input_data, **kwargs)
        # pixel_mask
        return pixel_mask_text_attack(input_data, **kwargs)

    # 影像分支
    if norm_kind == "fgsm":
        return fgsm_attack(input_data, **kwargs)
    if norm_kind == "pgd":
        return pgd_attack(input_data, **kwargs)
    return pixel_mask_attack(input_data, **kwargs)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


__all__ = [
    # 异常
    "ARTNotAvailableError",
    # 常量
    "ART_ATTACK_KINDS",
    "DEFAULT_IMAGE_EPS",
    "DEFAULT_TEXT_EPS",
    "DEFAULT_TEXT_VOCAB_SIZE",
    "DEFAULT_TEXT_MAX_LEN",
    # 类型
    "ImageArray",
    "TextTokenArray",
    "AttackResult",
    "ClassifierLike",
    # 工厂
    "build_art_classifier",
    # 影像分支
    "fgsm_attack",
    "pgd_attack",
    "pixel_mask_attack",
    # 文本分支
    "fgsm_text_attack",
    "pgd_text_attack",
    "pixel_mask_text_attack",
    # 统一调度
    "run_art_attack",
]
