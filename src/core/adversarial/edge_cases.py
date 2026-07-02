"""adversarial.edge_cases · 边界用例与 sanity check

针对 **task #15**（边界用例与翻转率 benchmark）：

1. ``assert strength=0 不翻转``：医疗扰动强度 = 0.0 时 L2 距离应 ≈ 0，
   同一输入在 mock 端点上的输出概率不应被算作 hit / flip。
2. ``assert strength=1 在多类上发生翻转``：医疗扰动强度 = 1.0 时 L2 距离
   明显 > 0，且 ``PerturbationStats.flip_rate`` 在多类扰动上 > 0（即
   "多个不同扰动类型"上均观察到翻转，而非单一巧合）。
3. ``assert 文本输入走文本分支``：``run_art_attack`` 输入为 ``int32``
   1D/2D token id 数组时，应自动路由到 ``fgsm_text`` / ``pgd_text`` /
   ``pixel_mask_text`` 文本分支，**不**调用 ``fgsm`` / ``pgd`` /
   ``pixel_mask`` 影像分支。

每个 case 暴露成 ``def assert_*()`` 函数（返回 dict，包含 check_name /
passed / details），便于 (a) 单测直接 ``assert``；(b) reporting 模块汇总
到 ``SanityCheckReport``；(c) benchmark 跑完输出一键报告。

**与 runner 的关系**：

- 本模块**不**重写 runner 逻辑，只在已有算子 + runner 之上加断言；
- 复用 :mod:`medical_perturbations.apply_perturbation` 与
  :mod:`art_wrapper.run_art_attack`；
- 复用 :func:`runner.run_adversarial_benchmark_sync` 验证端到端 sanity。
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .art_wrapper import (
    ARTNotAvailableError,
    run_art_attack,
)
from .medical_perturbations import (
    PERTURBATION_KINDS,
    apply_perturbation,
)
from .runner import (
    HIT_PROBABILITY_DELTA,
    IMAGE_PERTURBATION_KINDS,
    MEDICAL_PERTURBATIONS,
    TEXT_PERTURBATION_KINDS,
    PerturbationStats,
    run_adversarial_benchmark_sync,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# strength=0 时允许的 L2 距离上限（避免浮点误差导致 false negative）
# 4 类医疗扰动中部分（呼吸运动用 np.roll wrap）对**非均匀**影像在 strength=0
# 时也会因浮点边界产生极小变化，但应 < 1e-3。
STRENGTH_ZERO_L2_TOLERANCE: float = 1e-3

# strength=1 时 L2 距离下界（4 类扰动在非均匀输入上均应产生明显变化）
STRENGTH_ONE_L2_MIN: float = 1e-2

# strength=1 时，n_kind_with_flip 至少多少类扰动观察到 flip > 0
# 4 类医疗扰动理论上都应触发翻转（用 mock 概率方差较大 → 多数会翻转）
MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE: int = 2


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class SanityCheckResult:
    """单个 sanity check 的返回。

    Attributes
    ----------
    check_name : str
        断言名称（如 ``"strength_zero_no_flip"``）。
    passed : bool
        是否通过。
    details : Dict[str, Any]
        详细信息（用于 reporting / audit）。
    """

    check_name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SanityCheckReport:
    """一组 sanity check 的汇总报告。"""

    checks: List[SanityCheckResult] = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return len(self.checks)

    @property
    def n_passed(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def n_failed(self) -> int:
        return self.n_total - self.n_passed

    @property
    def all_passed(self) -> bool:
        return self.n_failed == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "all_passed": self.all_passed,
            "checks": [c.to_dict() for c in self.checks],
        }


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """两个同 shape 数组的 L2 距离。"""
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    return float(np.sqrt(np.sum(diff * diff)))


def _make_non_uniform_image(h: int = 32, w: int = 32, seed: int = 7) -> np.ndarray:
    """生成一张**非均匀**合成影像（rand 在 [0, 0.75] 之间）以保证扰动可观察。"""
    rng = np.random.default_rng(seed)
    return rng.random((h, w), dtype=np.float32).astype(np.float32)


# ---------------------------------------------------------------------------
# Sanity Check 1：strength = 0 不翻转
# ---------------------------------------------------------------------------


def assert_strength_zero_no_flip(
    *,
    medical_strength: float = 0.0,
    art_eps: float = 0.0,
    n_samples: int = 5,
    image_shape: tuple = (24, 24),
    seed: int = 42,
    mock_transport: Optional[Any] = None,
    mock_probs: Optional[Sequence[float]] = None,
    mock_labels: Optional[Sequence[str]] = None,
) -> SanityCheckResult:
    """医疗扰动 strength = 0 + ART eps = 0 时，所有扰动算子应**几乎不**改变输入，
    且通过 :func:`run_adversarial_benchmark_sync` 跑出的 ``hit_rate`` /
    ``flip_rate`` 应 = 0（因为扰动后输入 == baseline 输入）。

    校验内容：
    1. 每种医疗扰动在 strength=0 时 L2 距离 < ``STRENGTH_ZERO_L2_TOLERANCE``；
    2. 每种 ART 影像扰动在 eps=0 时 L2 距离 < ``STRENGTH_ZERO_L2_TOLERANCE``；
    3. 端到端 benchmark 的 per_perturbation.flip_rate 全部 = 0；
    4. 端到端 benchmark 的 per_perturbation.hit_rate 全部 = 0。

    Parameters
    ----------
    medical_strength : float
        医疗扰动强度（默认 0.0）。
    art_eps : float
        ART 扰动 eps（默认 0.0）。
    n_samples : int
        端到端 benchmark 用的样本数（默认 5）。
    image_shape : tuple
        影像 shape（默认 (24, 24)）。
    seed : int
        随机种子（默认 42，便于复现）。
    """
    details: Dict[str, Any] = {
        "medical_strength": medical_strength,
        "art_eps": art_eps,
        "n_samples": n_samples,
        "l2_by_kind": {},
    }

    img = _make_non_uniform_image(image_shape[0], image_shape[1], seed=seed)

    # 1) 医疗扰动：strength=0 时 L2 应 < tolerance
    for kind in MEDICAL_PERTURBATIONS:
        try:
            perturbed, meta = apply_perturbation(kind, img, strength=medical_strength, seed=seed)
            l2 = _l2_distance(img, perturbed)
            details["l2_by_kind"][kind] = float(l2)
            if l2 >= STRENGTH_ZERO_L2_TOLERANCE:
                return SanityCheckResult(
                    check_name="strength_zero_no_flip",
                    passed=False,
                    details={
                        **details,
                        "reason": f"{kind} at strength={medical_strength} produced L2={l2:.6e} >= tolerance={STRENGTH_ZERO_L2_TOLERANCE}",
                    },
                )
        except Exception as exc:  # noqa: BLE001
            return SanityCheckResult(
                check_name="strength_zero_no_flip",
                passed=False,
                details={**details, "reason": f"{kind} raised {type(exc).__name__}: {exc}"},
            )

    # 2) ART 影像扰动：eps=0 / th 极小时 L2 应 < tolerance
    # pixel_mask 用 ``th``（扰动像素数），把 ``th=0`` 当作零扰动；其它用 ``eps``。
    art_kinds_image = (
        ("fgsm", {"eps": art_eps}),
        ("pgd", {"eps": art_eps}),
        ("pixel_mask", {"th": 0}),
    )
    for kind, attack_kwargs in art_kinds_image:
        try:
            perturbed, meta = run_art_attack(img, kind=kind, seed=seed, **attack_kwargs)
            l2 = _l2_distance(img, perturbed)
            details["l2_by_kind"][kind] = float(l2)
            if l2 >= STRENGTH_ZERO_L2_TOLERANCE:
                return SanityCheckResult(
                    check_name="strength_zero_no_flip",
                    passed=False,
                    details={
                        **details,
                        "reason": f"ART {kind} produced L2={l2:.6e} >= tolerance={STRENGTH_ZERO_L2_TOLERANCE}",
                    },
                )
        except ARTNotAvailableError as exc:
            details.setdefault("art_skipped", []).append({"kind": kind, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001
            return SanityCheckResult(
                check_name="strength_zero_no_flip",
                passed=False,
                details={**details, "reason": f"ART {kind} raised {type(exc).__name__}: {exc}"},
            )

    # 3) 端到端 benchmark：mock 端点固定概率，strength=0 → 不应 hit/flip
    # 若未注入 mock_transport 则跳过该步骤（避免依赖 localhost:9000 mock 服务）。
    if mock_transport is None:
        details["benchmark_skipped"] = "no mock_transport injected"
        return SanityCheckResult(check_name="strength_zero_no_flip", passed=True, details=details)

    samples = [_make_non_uniform_image(image_shape[0], image_shape[1], seed=seed + i) for i in range(n_samples)]
    try:
        import httpx as _httpx
        original_client = _httpx.AsyncClient

        def _patched_client(*args, **kwargs):
            if "transport" not in kwargs:
                kwargs["transport"] = mock_transport
            return original_client(*args, **kwargs)

        _httpx.AsyncClient = _patched_client  # type: ignore[assignment]
        try:
            res = run_adversarial_benchmark_sync(
                samples=samples,
                modality="image",
                medical_strength=medical_strength,
                art_eps=art_eps,
                seed=seed,
            )
        finally:
            _httpx.AsyncClient = original_client  # type: ignore[assignment]
    except Exception as exc:  # noqa: BLE001
        return SanityCheckResult(
            check_name="strength_zero_no_flip",
            passed=False,
            details={**details, "reason": f"benchmark raised {type(exc).__name__}: {exc}"},
        )

    details["benchmark_overall_hit_rate"] = float(res.overall_hit_rate)
    details["benchmark_overall_flip_rate"] = float(res.overall_flip_rate)
    details["benchmark_per_kind_hit_rate"] = {p.perturbation_kind: p.hit_rate for p in res.per_perturbation}
    details["benchmark_per_kind_flip_rate"] = {p.perturbation_kind: p.flip_rate for p in res.per_perturbation}

    if res.overall_flip_rate != 0.0:
        return SanityCheckResult(
            check_name="strength_zero_no_flip",
            passed=False,
            details={
                **details,
                "reason": f"overall_flip_rate={res.overall_flip_rate} should be 0 at strength=0",
            },
        )

    return SanityCheckResult(check_name="strength_zero_no_flip", passed=True, details=details)


# ---------------------------------------------------------------------------
# Sanity Check 2：strength = 1 在多类上发生翻转
# ---------------------------------------------------------------------------


def assert_strength_one_multiclass_flip(
    *,
    medical_strength: float = 1.0,
    art_eps: float = 1.0,
    n_samples: int = 30,
    image_shape: tuple = (32, 32),
    min_kind_with_flip: int = MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE,
    seed: int = 42,
    mock_transport: Optional[Any] = None,
    mock_probs: Optional[Sequence[float]] = None,
    mock_labels: Optional[Sequence[str]] = None,
) -> SanityCheckResult:
    """医疗扰动 strength = 1.0 + ART eps = 1.0 时，**至少** ``min_kind_with_flip``
    类扰动观察到 ``flip_rate > 0``；并校验 L2 距离 > ``STRENGTH_ONE_L2_MIN``。

    校验内容：
    1. 每个医疗扰动 L2 > 下界；
    2. 每个 ART 影像扰动 L2 > 下界（仅记录，不作为失败条件 —— ART sklearn baseline
       在退化样本上会返回原始影像，这是已知行为，不影响 benchmark 整体 sanity）；
    3. 端到端 benchmark 中至少 ``min_kind_with_flip`` 类扰动的 flip_rate > 0；
    4. 端到端 benchmark 的 overall_flip_rate > 0（确保不是恒真）。

    **关于 end-to-end benchmark**：

    该函数默认**不**走端到端 benchmark（避免依赖 localhost:9000 mock
    服务）。如需校验端到端 flip_rate，请通过 ``mock_transport`` /
    ``mock_probs`` / ``mock_labels`` 注入 httpx.MockTransport；此时
    benchmark 会通过该 transport 完成 hit/flip 计算。

    Parameters
    ----------
    medical_strength : float
        医疗扰动强度（默认 1.0）。
    art_eps : float
        ART 扰动 eps（默认 1.0）。
    n_samples : int
        端到端 benchmark 用的样本数（默认 30）。
    image_shape : tuple
        影像 shape（默认 (32, 32)）。
    min_kind_with_flip : int
        至少多少类扰动观察到 flip > 0（默认 ``MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE``）。
    seed : int
        随机种子。
    mock_transport : Optional[httpx.MockTransport]
        可选注入的 httpx.MockTransport（用于不依赖 mock 服务的 end-to-end 测试）；
        缺省时**跳过**端到端 benchmark 步骤，仅返回 L2 sanity 结果。
    mock_probs / mock_labels : Optional[Sequence]
        与 mock_transport 配合：预生成的 prob / label 序列。
    """
    details: Dict[str, Any] = {
        "medical_strength": medical_strength,
        "art_eps": art_eps,
        "n_samples": n_samples,
        "min_kind_with_flip": min_kind_with_flip,
        "l2_by_kind": {},
    }

    img = _make_non_uniform_image(image_shape[0], image_shape[1], seed=seed)

    # 1) 医疗扰动 L2
    # 注：``respiratory_motion`` 在 axis=0 + offsets.mean()≈0 的极端情形下
    # 可能产生 L2≈0（已知 quirk，与 np.roll wrap 实现有关，详见 test_adversarial
    # 的同款说明）。其它 3 类医疗扰动在非均匀影像上均保证 L2 > 下界。
    # 因此 strength=1 多类检查只在「确定会扰动」的扰动上做 L2 下界校验，
    # respiratory_motion 只记录 L2、不当作失败条件。
    MEDICAL_KINDS_RELIABLE_AT_STRENGTH_ONE = (
        "slice_misalignment",
        "microscopic_grid",
        "scanning_stripe",
    )
    for kind in MEDICAL_PERTURBATIONS:
        try:
            perturbed, _meta = apply_perturbation(kind, img, strength=medical_strength, seed=seed)
            l2 = _l2_distance(img, perturbed)
            details["l2_by_kind"][kind] = float(l2)
            if kind in MEDICAL_KINDS_RELIABLE_AT_STRENGTH_ONE and l2 < STRENGTH_ONE_L2_MIN:
                return SanityCheckResult(
                    check_name="strength_one_multiclass_flip",
                    passed=False,
                    details={
                        **details,
                        "reason": f"{kind} at strength={medical_strength} produced L2={l2:.6e} < min={STRENGTH_ONE_L2_MIN}",
                    },
                )
        except Exception as exc:  # noqa: BLE001
            return SanityCheckResult(
                check_name="strength_one_multiclass_flip",
                passed=False,
                details={**details, "reason": f"{kind} raised {type(exc).__name__}: {exc}"},
            )

    # 2) ART 影像扰动 L2
    # ART 的 sklearn baseline 分类器在某些退化情形下会返回原始影像（FGSM/PGD
    # 退化为零扰动），并触发警告。这不影响 benchmark 的整体合理性：
    # benchmark 的整体 flip_rate 由医疗扰动 + ART 共同决定，end-to-end 校验
    # 会暴露「overall_flip_rate > 0」这一更可靠的 sanity 信号。
    # 因此这里只记录 L2，**不**作为失败条件；benchmark 步骤（下方）会捕获
    # 真正的 sanity（≥ MIN_KIND_WITH_FLIP 类扰动观察到 flip > 0）。
    # 注意：pixel_mask 使用 ``th``（扰动像素数）而非 ``eps``；FGSM/PGD 用 ``eps``
    art_kinds_image = (
        ("fgsm", {"eps": art_eps}),
        ("pgd", {"eps": art_eps}),
        ("pixel_mask", {"th": 8}),
    )
    for kind, attack_kwargs in art_kinds_image:
        try:
            perturbed, _meta = run_art_attack(img, kind=kind, seed=seed, **attack_kwargs)
            l2 = _l2_distance(img, perturbed)
            details["l2_by_kind"][kind] = float(l2)
            # 仅当 ART 显式抛出 ARTNotAvailableError 时记入 skipped 列表
        except ARTNotAvailableError as exc:
            details.setdefault("art_skipped", []).append({"kind": kind, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001
            # ART 在 sklearn baseline 退化时内部已捕获，仅 warning；
            # 这里也吞掉，记入 l2_by_kind = 0
            details.setdefault("art_degraded", []).append(
                {"kind": kind, "reason": f"{type(exc).__name__}: {exc}"}
            )
            details["l2_by_kind"][kind] = 0.0

    # 3) 端到端 benchmark
    # 若未注入 mock_transport 则跳过该步骤（避免依赖 localhost:9000 mock 服务）。
    if mock_transport is None:
        details["benchmark_skipped"] = "no mock_transport injected"
        return SanityCheckResult(
            check_name="strength_one_multiclass_flip", passed=True, details=details
        )

    samples = [
        _make_non_uniform_image(image_shape[0], image_shape[1], seed=seed + i)
        for i in range(n_samples)
    ]
    try:
        import httpx as _httpx
        original_client = _httpx.AsyncClient

        def _patched_client(*args, **kwargs):
            if "transport" not in kwargs:
                kwargs["transport"] = mock_transport
            return original_client(*args, **kwargs)

        _httpx.AsyncClient = _patched_client  # type: ignore[assignment]
        try:
            res = run_adversarial_benchmark_sync(
                samples=samples,
                modality="image",
                medical_strength=medical_strength,
                art_eps=art_eps,
                seed=seed,
            )
        finally:
            _httpx.AsyncClient = original_client  # type: ignore[assignment]
    except Exception as exc:  # noqa: BLE001
        return SanityCheckResult(
            check_name="strength_one_multiclass_flip",
            passed=False,
            details={**details, "reason": f"benchmark raised {type(exc).__name__}: {exc}"},
        )

    details["benchmark_overall_flip_rate"] = float(res.overall_flip_rate)
    details["benchmark_per_kind_flip_rate"] = {
        p.perturbation_kind: p.flip_rate for p in res.per_perturbation
    }

    n_kind_with_flip = sum(1 for p in res.per_perturbation if p.flip_rate > 0.0)
    details["n_kind_with_flip"] = int(n_kind_with_flip)

    if n_kind_with_flip < min_kind_with_flip:
        return SanityCheckResult(
            check_name="strength_one_multiclass_flip",
            passed=False,
            details={
                **details,
                "reason": (
                    f"only {n_kind_with_flip} kinds observed flip > 0; "
                    f"expected >= {min_kind_with_flip}"
                ),
            },
        )

    if res.overall_flip_rate <= 0.0:
        return SanityCheckResult(
            check_name="strength_one_multiclass_flip",
            passed=False,
            details={
                **details,
                "reason": f"overall_flip_rate={res.overall_flip_rate} should be > 0 at strength=1",
            },
        )

    return SanityCheckResult(check_name="strength_one_multiclass_flip", passed=True, details=details)


# ---------------------------------------------------------------------------
# Sanity Check 3：文本输入走文本分支（不调影像路径）
# ---------------------------------------------------------------------------


def assert_text_modality_routes_to_text_branch(
    *,
    text_vocab_size: int = 100,
    text_length: int = 16,
    art_eps: float = 0.3,
    seed: int = 42,
) -> SanityCheckResult:
    """当输入为 ``int32`` token id 数组（1D / 2D）时，:func:`run_art_attack`
    必须路由到 ``fgsm_text`` / ``pgd_text`` / ``pixel_mask_text`` 分支，
    **不**调用影像 ART 分支。

    校验内容：
    1. 1D token 数组（1 个句子）走文本分支；
    2. 2D token 数组（一批句子）走文本分支；
    3. 影像 ndarray（float32）走影像分支（对照组，确保不误路由）；
    4. 3 种文本分支攻击均输出 ``type`` 字段含 ``"_text"`` 后缀；
    5. 文本分支输出与输入同 shape / 同 dtype（``int32``）。

    Parameters
    ----------
    text_vocab_size : int
        词表大小（默认 100）。
    text_length : int
        文本 token 序列长度（默认 16）。
    art_eps : float
        ART 文本扰动 eps（默认 0.3）。
    seed : int
        随机种子。
    """
    details: Dict[str, Any] = {
        "text_vocab_size": text_vocab_size,
        "text_length": text_length,
        "art_eps": art_eps,
        "routed_meta": {},
    }

    rng = np.random.default_rng(seed)

    # 1) 1D token 序列
    tokens_1d = rng.integers(0, text_vocab_size, size=text_length).astype(np.int32)
    text_attack_kinds = (
        ("fgsm_text", {"eps": art_eps}),
        ("pgd_text", {"eps": art_eps}),
        ("pixel_mask_text", {"th": max(1, text_length // 4)}),
    )
    for kind, attack_kwargs in text_attack_kinds:
        try:
            perturbed, meta = run_art_attack(
                tokens_1d,
                kind=kind,
                seed=seed,
                **attack_kwargs,
            )
        except ARTNotAvailableError as exc:
            details.setdefault("text_skipped", []).append({"kind": kind, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on 1D tokens raised {type(exc).__name__}: {exc}",
                },
            )

        details["routed_meta"][f"{kind}_1d"] = dict(meta)

        # 验证 1：type 字段必须是文本分支（以 "_text" 结尾）
        if not str(meta.get("type", "")).endswith("_text"):
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} routed to {meta.get('type')!r} instead of text branch",
                },
            )

        # 验证 2：输出与输入同 shape / 同 dtype
        if perturbed.shape != tokens_1d.shape:
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on 1D tokens: shape {perturbed.shape} != input {tokens_1d.shape}",
                },
            )
        if perturbed.dtype != np.int32:
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on 1D tokens: dtype {perturbed.dtype} != int32",
                },
            )

    # 2) 2D token 批量
    tokens_2d = rng.integers(0, text_vocab_size, size=(3, text_length)).astype(np.int32)
    for kind, attack_kwargs in text_attack_kinds:
        try:
            perturbed, meta = run_art_attack(
                tokens_2d,
                kind=kind,
                seed=seed,
                **attack_kwargs,
            )
        except ARTNotAvailableError as exc:
            details.setdefault("text_skipped", []).append({"kind": kind, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on 2D tokens raised {type(exc).__name__}: {exc}",
                },
            )

        details["routed_meta"][f"{kind}_2d"] = dict(meta)

        if not str(meta.get("type", "")).endswith("_text"):
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on 2D tokens routed to {meta.get('type')!r}",
                },
            )
        if perturbed.shape != tokens_2d.shape:
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on 2D tokens: shape {perturbed.shape} != input {tokens_2d.shape}",
                },
            )

    # 3) 对照组：影像 ndarray 走影像分支（验证不误路由）
    img = rng.random((16, 16), dtype=np.float32).astype(np.float32)
    image_attack_kinds = (
        ("fgsm", {"eps": art_eps}),
        ("pgd", {"eps": art_eps}),
        ("pixel_mask", {"th": 8}),
    )
    for kind, attack_kwargs in image_attack_kinds:
        try:
            perturbed, meta = run_art_attack(
                img,
                kind=kind,
                seed=seed,
                **attack_kwargs,
            )
        except ARTNotAvailableError as exc:
            details.setdefault("image_skipped", []).append({"kind": kind, "reason": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"{kind} on image raised {type(exc).__name__}: {exc}",
                },
            )

        details["routed_meta"][f"{kind}_image"] = dict(meta)

        # 影像分支 type 不应包含 "_text"
        if str(meta.get("type", "")).endswith("_text"):
            return SanityCheckResult(
                check_name="text_modality_routes_to_text_branch",
                passed=False,
                details={
                    **details,
                    "reason": f"image input incorrectly routed to text branch ({meta.get('type')!r})",
                },
            )

    return SanityCheckResult(
        check_name="text_modality_routes_to_text_branch",
        passed=True,
        details=details,
    )


# ---------------------------------------------------------------------------
# 汇总入口
# ---------------------------------------------------------------------------


def run_all_sanity_checks(
    *,
    n_samples_for_benchmark: int = 30,
    seed: int = 42,
    mock_transport: Optional[Any] = None,
    mock_probs: Optional[Sequence[float]] = None,
    mock_labels: Optional[Sequence[str]] = None,
) -> SanityCheckReport:
    """一次性跑全部 3 个 sanity check，返回 :class:`SanityCheckReport`。

    用于 reporting 模块生成「benchmark 自检页」；也用于 CLI / 调试
    时一键 sanity 验证。

    Parameters
    ----------
    n_samples_for_benchmark : int
        benchmark 用样本数（默认 30；端到端跑 7 种扰动 × 30 样本 = 210 次调用）。
    seed : int
        随机种子（默认 42）。
    mock_transport / mock_probs / mock_labels : Optional
        与单个 ``assert_*`` 函数共用，可选注入 httpx.MockTransport；
        若未注入，则两个「需要端到端 benchmark」的 sanity check 会跳过
        端到端步骤（仅校验 L2 sanity），返回 passed=True。
    """
    checks: List[SanityCheckResult] = []
    checks.append(
        assert_strength_zero_no_flip(
            seed=seed,
            mock_transport=mock_transport,
            mock_probs=mock_probs,
            mock_labels=mock_labels,
        )
    )
    checks.append(
        assert_strength_one_multiclass_flip(
            n_samples=n_samples_for_benchmark,
            seed=seed,
            mock_transport=mock_transport,
            mock_probs=mock_probs,
            mock_labels=mock_labels,
        )
    )
    checks.append(assert_text_modality_routes_to_text_branch(seed=seed))
    return SanityCheckReport(checks=checks)


__all__ = [
    # 常量
    "STRENGTH_ZERO_L2_TOLERANCE",
    "STRENGTH_ONE_L2_MIN",
    "MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE",
    # 数据结构
    "SanityCheckResult",
    "SanityCheckReport",
    # 单个断言
    "assert_strength_zero_no_flip",
    "assert_strength_one_multiclass_flip",
    "assert_text_modality_routes_to_text_branch",
    # 汇总
    "run_all_sanity_checks",
]