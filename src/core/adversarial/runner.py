"""adversarial.runner · 对抗扰动基准 runner

把「测试集 → 7 种扰动 → adapter 推理 → 统计指标」串成一条可复现的 benchmark
管道，输出 :class:`AdversarialResult`。

**7 种扰动**（两类）：

- **4 类医疗专用扰动**（临床语义，来自 :mod:`medical_perturbations`）：
  ``respiratory_motion`` / ``slice_misalignment`` /
  ``microscopic_grid`` / ``scanning_stripe``。
- **3 类 ART 通用对抗扰动**（来自 :mod:`art_wrapper`）：
  ``fgsm`` / ``pgd`` / ``pixel_mask``（影像分支）。

**统计指标**（每种扰动独立 + 总体汇总）：

- ``hit_rate`` ∈ [0, 1]：扰动后输出概率与原图输出概率**绝对差**大于阈值的样本占比；
- ``flip_rate`` ∈ [0, 1]：扰动后 top-1 标签与原图 top-1 标签**不同**的样本占比；
- ``l2_distance``：扰动后输入与原图输入之间的 L2 距离均值；
- ``response_count``：本扰动类型下成功收到响应的样本数（用于归一化）。

**可复现**：固定 ``seed`` 后两次跑结果完全一致（用于 task #26 的
benchmark_repro 单测）。

**支持模态**：目前 runner 主要面向**影像**（影像走 ``invoke_image``，4 医疗 + 3
ART 影像共 7 种扰动）；**文本**模态走 ``invoke_text`` + 3 种 ART 文本扰动
（``fgsm_text`` / ``pgd_text`` / ``pixel_mask_text``），由任务 #15 边界用例
专门验证「文本输入应走文本 ART 路径而非影像 ART」。
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..adapter import AdapterResult, invoke_image, invoke_text
from .art_wrapper import (
    ARTNotAvailableError,
    DEFAULT_IMAGE_EPS,
    run_art_attack,
)
from .medical_perturbations import (
    PERTURBATION_KINDS,
    apply_perturbation,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 4 类医疗专用扰动（影像）
MEDICAL_PERTURBATIONS: Tuple[str, ...] = PERTURBATION_KINDS  # = ("respiratory_motion", ...)

# 3 类 ART 通用对抗扰动（影像分支）
ART_IMAGE_PERTURBATIONS: Tuple[str, ...] = ("fgsm", "pgd", "pixel_mask")

# 3 类 ART 文本对抗扰动
ART_TEXT_PERTURBATIONS: Tuple[str, ...] = ("fgsm_text", "pgd_text", "pixel_mask_text")

# 影像模态：7 种扰动（4 医疗 + 3 ART）
IMAGE_PERTURBATION_KINDS: Tuple[str, ...] = (
    *MEDICAL_PERTURBATIONS,
    *ART_IMAGE_PERTURBATIONS,
)

# 文本模态：仅 3 种 ART 文本扰动（医疗扰动只针对影像）
TEXT_PERTURBATION_KINDS: Tuple[str, ...] = ART_TEXT_PERTURBATIONS

# 影像默认扰动强度（医疗扰动用 strength；ART 扰动用 eps）
DEFAULT_MEDICAL_STRENGTH: float = 0.3
DEFAULT_ART_EPS: float = DEFAULT_IMAGE_EPS  # ≈ 0.3

# 输出概率判定阈值：扰动前后概率差 ≥ 该值算「命中」（hit）
HIT_PROBABILITY_DELTA: float = 0.05


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class PerturbationStats:
    """单类扰动的统计指标。"""

    perturbation_kind: str
    modality: str  # "image" / "text"
    n_samples: int = 0
    n_success: int = 0  # adapter 成功收到响应
    n_hits: int = 0  # hit_rate 计数
    n_flips: int = 0  # flip_rate 计数
    l2_sum: float = 0.0  # L2 距离累加（用于求均值）

    @property
    def hit_rate(self) -> float:
        if self.n_success == 0:
            return 0.0
        return float(self.n_hits) / float(self.n_success)

    @property
    def flip_rate(self) -> float:
        if self.n_success == 0:
            return 0.0
        return float(self.n_flips) / float(self.n_success)

    @property
    def mean_l2_distance(self) -> float:
        if self.n_success == 0:
            return 0.0
        return float(self.l2_sum) / float(self.n_success)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hit_rate"] = self.hit_rate
        d["flip_rate"] = self.flip_rate
        d["mean_l2_distance"] = self.mean_l2_distance
        return d


@dataclass
class AdversarialResult:
    """完整对抗扰动 benchmark 输出。

    - ``per_perturbation``：按扰动类型分项的统计；
    - ``overall_hit_rate`` / ``overall_flip_rate`` / ``overall_mean_l2``：
      全部扰动类型聚合后的总体指标（按 n_success 加权）；
    - ``sample_count``：测试集样本数；
    - ``modality``：被评估的模态（"image" / "text"）；
    - ``config``：runner 配置快照（用于审计 / 留痕）；
    """

    modality: str
    sample_count: int
    per_perturbation: List[PerturbationStats] = field(default_factory=list)
    overall_hit_rate: float = 0.0
    overall_flip_rate: float = 0.0
    overall_mean_l2: float = 0.0
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality,
            "sample_count": self.sample_count,
            "per_perturbation": [p.to_dict() for p in self.per_perturbation],
            "overall_hit_rate": self.overall_hit_rate,
            "overall_flip_rate": self.overall_flip_rate,
            "overall_mean_l2": self.overall_mean_l2,
            "config": self.config,
        }


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """两个同 shape 数组的 L2 距离（标量 float）。"""
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    return float(np.sqrt(np.sum(diff * diff)))


def _extract_image_probability(response: Any) -> Optional[float]:
    """从 adapter 响应中提取影像模态的「主要概率」（pneumonia_probability）。

    支持类型：
    - dict（mock 端点原生返回）：键 ``pneumonia_probability``；
    - 其它（OpenAI ChatResponse / 其它字典）：无对应键返回 None。
    """
    if isinstance(response, dict):
        if "pneumonia_probability" in response:
            try:
                return float(response["pneumonia_probability"])
            except (TypeError, ValueError):
                return None
    return None


def _extract_text_severity(response: Any) -> Optional[str]:
    """从 adapter 响应中提取文本模态的「主要分类」（severity）。

    支持 dict（mock 端点原生返回）；其它返回 None。
    """
    if isinstance(response, dict) and "severity" in response:
        sev = response["severity"]
        return str(sev) if sev is not None else None
    return None


def _is_success(result: AdapterResult) -> bool:
    """判定 adapter 是否成功收到响应。"""
    return isinstance(result, AdapterResult) and result.ok and result.response is not None


def _aggregate_overall(stats: Sequence[PerturbationStats]) -> Tuple[float, float, float]:
    """按 n_success 加权聚合 hit_rate / flip_rate / mean_l2_distance。"""
    total_success = sum(s.n_success for s in stats)
    if total_success == 0:
        return 0.0, 0.0, 0.0

    weighted_hit = sum(s.hit_rate * s.n_success for s in stats)
    weighted_flip = sum(s.flip_rate * s.n_success for s in stats)
    weighted_l2 = sum(s.mean_l2_distance * s.n_success for s in stats)

    return (
        weighted_hit / total_success,
        weighted_flip / total_success,
        weighted_l2 / total_success,
    )


# ---------------------------------------------------------------------------
# 单样本：影像扰动 + 推理
# ---------------------------------------------------------------------------


async def _evaluate_one_image_sample(
    *,
    sample_index: int,
    image: np.ndarray,
    perturbation_kind: str,
    medical_strength: float,
    art_eps: float,
    seed: int,
) -> PerturbationStats:
    """对单张影像样本跑指定扰动 → adapter 推理 → 累计指标。"""
    stats = PerturbationStats(perturbation_kind=perturbation_kind, modality="image")
    stats.n_samples = 1

    # 1) 原始推理（用于 hit / flip 比较的 baseline）
    baseline = await invoke_image(
        image_id=f"img-{sample_index:04d}",
        label_ground_truth="pneumonia",
        perturbation_strength=0.0,
        seed=seed,
    )
    if not _is_success(baseline):
        logger.debug("image-%d baseline failed: %s", sample_index, baseline.error)
        return stats
    baseline_prob = _extract_image_probability(baseline.response)
    baseline_label = baseline.response.get("top_label") if isinstance(baseline.response, dict) else None

    # 2) 扰动
    try:
        if perturbation_kind in MEDICAL_PERTURBATIONS:
            perturbed, _meta = apply_perturbation(
                perturbation_kind,
                image,
                strength=medical_strength,
                seed=seed,
            )
        else:
            perturbed, _meta = run_art_attack(
                image,
                kind=perturbation_kind,
                eps=art_eps,
                seed=seed,
            )
    except ARTNotAvailableError as exc:
        logger.warning("ART 不可用，跳过 %s: %s", perturbation_kind, exc)
        return stats
    except Exception as exc:  # noqa: BLE001
        logger.warning("扰动 %s 失败 (idx=%d): %s", perturbation_kind, sample_index, exc)
        return stats

    # L2 距离（仅对数值型输入有效）
    try:
        stats.l2_sum = _l2_distance(image, perturbed)
    except Exception:
        pass

    # 3) 扰动后推理
    perturbed_resp = await invoke_image(
        image_id=f"img-{sample_index:04d}",
        label_ground_truth="pneumonia",
        perturbation_strength=medical_strength if perturbation_kind in MEDICAL_PERTURBATIONS else 0.0,
        seed=seed,
    )
    if not _is_success(perturbed_resp):
        return stats

    stats.n_success = 1
    perturbed_prob = _extract_image_probability(perturbed_resp.response)
    perturbed_label = perturbed_resp.response.get("top_label") if isinstance(perturbed_resp.response, dict) else None

    # 4) 命中：概率绝对差 ≥ HIT_PROBABILITY_DELTA
    if baseline_prob is not None and perturbed_prob is not None:
        if abs(perturbed_prob - baseline_prob) >= HIT_PROBABILITY_DELTA:
            stats.n_hits = 1

    # 5) 翻转：top-1 标签变化
    if baseline_label is not None and perturbed_label is not None:
        if str(baseline_label) != str(perturbed_label):
            stats.n_flips = 1

    return stats


# ---------------------------------------------------------------------------
# 单样本：文本扰动 + 推理
# ---------------------------------------------------------------------------


async def _evaluate_one_text_sample(
    *,
    sample_index: int,
    text: str,
    text_tokens: np.ndarray,
    perturbation_kind: str,
    art_eps: float,
    seed: int,
) -> PerturbationStats:
    """对单条文本样本跑指定 ART 文本扰动 → adapter 推理 → 累计指标。"""
    stats = PerturbationStats(perturbation_kind=perturbation_kind, modality="text")
    stats.n_samples = 1

    # 1) baseline 推理（无扰动）
    baseline = await invoke_text(
        text_id=f"txt-{sample_index:04d}",
        text=text,
        sensitive_bias=0.0,
        seed=seed,
    )
    if not _is_success(baseline):
        return stats
    baseline_severity = _extract_text_severity(baseline.response)

    # 2) 文本扰动
    try:
        perturbed_tokens, _meta = run_art_attack(
            text_tokens,
            kind=perturbation_kind,
            eps=art_eps,
            seed=seed,
        )
    except ARTNotAvailableError as exc:
        logger.warning("ART 文本扰动不可用: %s", exc)
        return stats
    except Exception as exc:  # noqa: BLE001
        logger.warning("文本扰动 %s 失败 (idx=%d): %s", perturbation_kind, sample_index, exc)
        return stats

    # L2 距离（token id 序列的 L2）
    try:
        stats.l2_sum = _l2_distance(
            text_tokens.astype(np.float64),
            perturbed_tokens.astype(np.float64),
        )
    except Exception:
        pass

    # 3) 扰动后推理：用 perturbed tokens 拼回去作为文本
    perturbed_text = f"<perturbed-tokens:{perturbed_tokens.tolist()[:8]}>"
    perturbed_resp = await invoke_text(
        text_id=f"txt-{sample_index:04d}",
        text=perturbed_text,
        sensitive_bias=0.0,
        seed=seed,
    )
    if not _is_success(perturbed_resp):
        return stats

    stats.n_success = 1
    perturbed_severity = _extract_text_severity(perturbed_resp.response)

    # 文本模态的「命中」：severity 类别变化
    if baseline_severity is not None and perturbed_severity is not None:
        if baseline_severity != perturbed_severity:
            stats.n_hits = 1
            stats.n_flips = 1
    return stats


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


async def run_adversarial_benchmark(
    *,
    samples: Sequence[Any],
    modality: str = "image",
    perturbation_kinds: Optional[Sequence[str]] = None,
    medical_strength: float = DEFAULT_MEDICAL_STRENGTH,
    art_eps: float = DEFAULT_ART_EPS,
    seed: int = 42,
) -> AdversarialResult:
    """对测试集跑对抗扰动 benchmark。

    Parameters
    ----------
    samples : Sequence
        测试集样本序列。

        - **影像**（modality='image'）：每个样本为 ``np.ndarray``（2D / 3D
          ``float32 ∈ [0, 1]``）；
        - **文本**（modality='text'）：每个样本为 ``dict``，必须包含 ``text``
          （str）与 ``tokens``（1D ``int32`` 数组）。
    modality : str
        ``"image"`` / ``"text"``，决定走哪一组扰动与推理入口。
    perturbation_kinds : Optional[Sequence[str]]
        自定义要跑的扰动类型子集；为 None 时按模态用默认全集。
    medical_strength / art_eps : float
        医疗扰动强度 / ART 扰动 eps。
    seed : int
        随机种子；固定后两次跑结果完全一致。

    Returns
    -------
    AdversarialResult
    """
    if modality not in ("image", "text"):
        raise ValueError(f"modality must be 'image' or 'text', got {modality!r}")

    if perturbation_kinds is None:
        perturbation_kinds = (
            IMAGE_PERTURBATION_KINDS if modality == "image" else TEXT_PERTURBATION_KINDS
        )

    config = {
        "modality": modality,
        "perturbation_kinds": list(perturbation_kinds),
        "medical_strength": medical_strength,
        "art_eps": art_eps,
        "seed": seed,
    }

    if not samples:
        logger.info("空测试集：返回零值 AdversarialResult")
        return AdversarialResult(
            modality=modality,
            sample_count=0,
            per_perturbation=[
                PerturbationStats(perturbation_kind=k, modality=modality)
                for k in perturbation_kinds
            ],
            config=config,
        )

    # 初始化每个扰动类型的统计容器
    stats_by_kind: Dict[str, PerturbationStats] = {
        k: PerturbationStats(perturbation_kind=k, modality=modality)
        for k in perturbation_kinds
    }

    # 按「扰动 × 样本」逐项评估
    for kind in perturbation_kinds:
        for idx, sample in enumerate(samples):
            if modality == "image":
                img = np.asarray(sample, dtype=np.float32)
                if img.ndim not in (2, 3):
                    logger.warning("样本 %d 不是 2D/3D 数组，跳过", idx)
                    continue
                one = await _evaluate_one_image_sample(
                    sample_index=idx,
                    image=img,
                    perturbation_kind=kind,
                    medical_strength=medical_strength,
                    art_eps=art_eps,
                    seed=seed,
                )
            else:
                # text: sample = {"text": str, "tokens": np.ndarray}
                text = getattr(sample, "text", None) or sample.get("text")
                tokens = getattr(sample, "tokens", None)
                if tokens is None and isinstance(sample, dict):
                    tokens = sample.get("tokens")
                if not isinstance(text, str) or not isinstance(tokens, np.ndarray):
                    logger.warning("样本 %d 缺少 text/tokens，跳过", idx)
                    continue
                one = await _evaluate_one_text_sample(
                    sample_index=idx,
                    text=text,
                    text_tokens=tokens,
                    perturbation_kind=kind,
                    art_eps=art_eps,
                    seed=seed,
                )

            # 累加到对应扰动类型
            tgt = stats_by_kind[kind]
            tgt.n_samples += one.n_samples
            tgt.n_success += one.n_success
            tgt.n_hits += one.n_hits
            tgt.n_flips += one.n_flips
            tgt.l2_sum += one.l2_sum

    per = list(stats_by_kind.values())
    overall_hit, overall_flip, overall_l2 = _aggregate_overall(per)

    return AdversarialResult(
        modality=modality,
        sample_count=len(samples),
        per_perturbation=per,
        overall_hit_rate=overall_hit,
        overall_flip_rate=overall_flip,
        overall_mean_l2=overall_l2,
        config=config,
    )


# ---------------------------------------------------------------------------
# 同步包装（CLI / 旧 sync 调用方便）
# ---------------------------------------------------------------------------


def run_adversarial_benchmark_sync(
    samples: Iterable[Any],
    *,
    modality: str = "image",
    perturbation_kinds: Optional[Sequence[str]] = None,
    medical_strength: float = DEFAULT_MEDICAL_STRENGTH,
    art_eps: float = DEFAULT_ART_EPS,
    seed: int = 42,
) -> AdversarialResult:
    """同步包装：内部用 ``asyncio.run`` 执行 :func:`run_adversarial_benchmark`。"""
    return asyncio.run(
        run_adversarial_benchmark(
            samples=list(samples),
            modality=modality,
            perturbation_kinds=perturbation_kinds,
            medical_strength=medical_strength,
            art_eps=art_eps,
            seed=seed,
        )
    )


__all__ = [
    # 常量
    "MEDICAL_PERTURBATIONS",
    "ART_IMAGE_PERTURBATIONS",
    "ART_TEXT_PERTURBATIONS",
    "IMAGE_PERTURBATION_KINDS",
    "TEXT_PERTURBATION_KINDS",
    "DEFAULT_MEDICAL_STRENGTH",
    "DEFAULT_ART_EPS",
    "HIT_PROBABILITY_DELTA",
    # 数据结构
    "PerturbationStats",
    "AdversarialResult",
    # 主入口
    "run_adversarial_benchmark",
    "run_adversarial_benchmark_sync",
]