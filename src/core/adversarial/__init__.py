"""adversarial · 对抗扰动基准

- ``medical_perturbations``：4 类医疗专用扰动算子（呼吸运动 / 切片错位 /
  缩微网格 / 扫描条带）
- ``art_wrapper``：IBM ART 通用对抗扰动（FGSM / PGD / PixelAttack）+ 文本分支
- ``runner``：对抗扰动 benchmark runner（7 种扰动 → adapter → 统计指标）
- ``edge_cases``：边界用例 sanity check（强度=0/1、文本分支路由、翻转率 sanity）

**两类扰动的角色分工**：

- ``medical_perturbations``—— **临床语义扰动**（真实采集伪影），
  用于评估模型在真实临床伪影下的退化鲁棒性；
- ``art_wrapper``—— **通用对抗扰动**（最大化模型损失），
  用于评估模型在最坏扰动下的安全边界。

两者在 ``runner`` 中**串行**运行。
"""
from .medical_perturbations import (
    PERTURBATION_KINDS,
    ImageArray,
    MetadataDict,
    PerturbationResult,
    apply_microscopic_grid,
    apply_perturbation,
    apply_respiratory_motion,
    apply_scanning_stripe,
    apply_slice_misalignment,
)
from .art_wrapper import (
    ART_ATTACK_KINDS,
    ARTNotAvailableError,
    AttackResult,
    ClassifierLike,
    DEFAULT_IMAGE_EPS,
    DEFAULT_TEXT_EPS,
    DEFAULT_TEXT_MAX_LEN,
    DEFAULT_TEXT_VOCAB_SIZE,
    ImageArray as ArtImageArray,
    TextTokenArray,
    build_art_classifier,
    fgsm_attack,
    fgsm_text_attack,
    pgd_attack,
    pgd_text_attack,
    pixel_mask_attack,
    pixel_mask_text_attack,
    run_art_attack,
)
from .runner import (
    ART_IMAGE_PERTURBATIONS,
    ART_TEXT_PERTURBATIONS,
    AdversarialResult,
    DEFAULT_ART_EPS,
    DEFAULT_MEDICAL_STRENGTH,
    HIT_PROBABILITY_DELTA,
    IMAGE_PERTURBATION_KINDS,
    MEDICAL_PERTURBATIONS,
    PerturbationStats,
    TEXT_PERTURBATION_KINDS,
    run_adversarial_benchmark,
    run_adversarial_benchmark_sync,
)
from .edge_cases import (
    MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE,
    STRENGTH_ONE_L2_MIN,
    STRENGTH_ZERO_L2_TOLERANCE,
    SanityCheckReport,
    SanityCheckResult,
    assert_strength_one_multiclass_flip,
    assert_strength_zero_no_flip,
    assert_text_modality_routes_to_text_branch,
    run_all_sanity_checks,
)

# 兼容性别名：与 medical_perturbations 共享 ImageArray 名称
# （两者均指 2D/3D float32 ∈ [0, 1] ndarray）
ImageArray = ImageArray

__all__ = [
    # 医疗专用扰动（4 + 1 统一入口）
    "PERTURBATION_KINDS",
    "apply_respiratory_motion",
    "apply_slice_misalignment",
    "apply_microscopic_grid",
    "apply_scanning_stripe",
    "apply_perturbation",
    # ART 通用对抗扰动（影像 + 文本两分支）
    "ART_ATTACK_KINDS",
    "ARTNotAvailableError",
    "build_art_classifier",
    "fgsm_attack",
    "pgd_attack",
    "pixel_mask_attack",
    "fgsm_text_attack",
    "pgd_text_attack",
    "pixel_mask_text_attack",
    "run_art_attack",
    # 类型别名
    "ImageArray",
    "MetadataDict",
    "PerturbationResult",
    "ArtImageArray",
    "TextTokenArray",
    "AttackResult",
    "ClassifierLike",
    # 默认值
    "DEFAULT_IMAGE_EPS",
    "DEFAULT_TEXT_EPS",
    "DEFAULT_TEXT_VOCAB_SIZE",
    "DEFAULT_TEXT_MAX_LEN",
    # runner
    "MEDICAL_PERTURBATIONS",
    "ART_IMAGE_PERTURBATIONS",
    "ART_TEXT_PERTURBATIONS",
    "IMAGE_PERTURBATION_KINDS",
    "TEXT_PERTURBATION_KINDS",
    "DEFAULT_MEDICAL_STRENGTH",
    "DEFAULT_ART_EPS",
    "HIT_PROBABILITY_DELTA",
    "PerturbationStats",
    "AdversarialResult",
    "run_adversarial_benchmark",
    "run_adversarial_benchmark_sync",
    # edge_cases（task #15）
    "STRENGTH_ZERO_L2_TOLERANCE",
    "STRENGTH_ONE_L2_MIN",
    "MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE",
    "SanityCheckResult",
    "SanityCheckReport",
    "assert_strength_zero_no_flip",
    "assert_strength_one_multiclass_flip",
    "assert_text_modality_routes_to_text_branch",
    "run_all_sanity_checks",
]
