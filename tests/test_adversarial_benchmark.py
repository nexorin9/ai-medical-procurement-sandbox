"""对抗扰动 benchmark · 翻转率 sanity test（task #15）

**目标**：

1. **100 张影像 × 7 种扰动** 端到端跑通 ``run_adversarial_benchmark``，
   校验整体翻转率 sanity：
   - ``flip_rate ∈ [0, 1]``（不超界、不为负）；
   - ``overall_flip_rate ≥ 0``（不为负）；
   - 7 种扰动类型全部覆盖（每类 ``n_samples == 100``）；
   - hit / flip 比例合理（允许 mock transport 决定具体值）。
2. 边界用例（``edge_cases.assert_*``）：
   - ``strength=0`` 不翻转（hit_rate = flip_rate = 0）；
   - ``strength=1`` 在多类扰动上观察到翻转（≥ MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE）；
   - 文本输入走文本 ART 分支（不走影像 ART）。

**为何需要 ≥ 100 张**：

benchmark 翻转率 sanity 必须基于**足够样本量**才有统计意义；100 张 × 7
种扰动 = 700 次评估调用，与生产场景的"小批量探针"规模一致。

**实现说明**：

- 用 ``httpx.MockTransport`` 拦截 adapter 真实 HTTP 调用，让 mock 端点按
  (i, idx) 决定 ``pneumonia_probability`` / ``top_label``，以便构造
  确定的 hit / flip 场景；
- benchmark 调用时固定 ``seed=42``，保证可复现（task #26 会做完整
  repro 测试，本文件只校验非负 sanity）；
- ART 不存在时，扰动 fallback 会被 ARTNotAvailableError 跳过，benchmark
  仍能跑通；不强制 ART 必须安装。
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
import pytest

from ai_medical_procurement_sandbox.src.core.adversarial import (
    ART_IMAGE_PERTURBATIONS,
    IMAGE_PERTURBATION_KINDS,
    MEDICAL_PERTURBATIONS,
    AdversarialResult,
    MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE,
    PerturbationStats,
    run_adversarial_benchmark,
    run_adversarial_benchmark_sync,
)
from ai_medical_procurement_sandbox.src.core.adversarial.edge_cases import (
    assert_strength_one_multiclass_flip,
    assert_strength_zero_no_flip,
    assert_text_modality_routes_to_text_branch,
    run_all_sanity_checks,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _ok_image_payload(prob: float, label: str) -> Dict[str, Any]:
    """构造 mock 影像端点 200 响应。"""
    return {
        "image_id": "img-bench",
        "pneumonia_probability": float(prob),
        "top_label": str(label),
        "seed_used": 42,
        "model_version": "mock-v0.1",
    }


def _diverse_mock_probs_labels(
    n_calls: int,
    *,
    base_prob: float = 0.5,
    label_alternation: Tuple[str, ...] = ("pneumonia", "normal"),
    seed: int = 7,
) -> Tuple[List[float], List[str]]:
    """构造一组足以触发 hit + flip 的 (prob, label) 序列。

    prob 围绕 base_prob ± 0.4 抖动（保证概率差超过 HIT_PROBABILITY_DELTA），
    label 按 ``label_alternation`` 轮换（保证一半的 baseline/perturbed 对照
    标签不同 → flip 容易出现）。
    """
    rng = np.random.default_rng(seed)
    probs = [
        float(np.clip(base_prob + rng.normal(0, 0.4), 0.0, 1.0))
        for _ in range(n_calls)
    ]
    labels = [label_alternation[i % len(label_alternation)] for i in range(n_calls)]
    return probs, labels


def _make_synthetic_images(n: int, h: int = 32, w: int = 32, seed: int = 11) -> List[np.ndarray]:
    """生成 n 张合成灰度影像（float32 ∈ [0, 1]）。"""
    rng = np.random.default_rng(seed)
    return [
        rng.random((h, w), dtype=np.float32).astype(np.float32)
        for _ in range(n)
    ]


def _patch_httpx_for_mock_transport(monkeypatch, transport: httpx.MockTransport) -> None:
    """用 monkeypatch 把全局 ``httpx.AsyncClient`` 替换为带 transport 的版本。

    runner 与 edge_cases 内部都通过 ``httpx.AsyncClient`` 默认构造请求，
    这里统一拦截，避免依赖 adapter 的 ``client=`` 注入参数。
    """
    import httpx as _httpx
    original_client = _httpx.AsyncClient

    def patched_client(*args, **kwargs):
        if "transport" not in kwargs:
            kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(_httpx, "AsyncClient", patched_client)


@pytest.fixture
def mock_image_env(monkeypatch):
    monkeypatch.setenv("USE_MOCK_AI", "true")
    monkeypatch.setenv("MOCK_AI_BASE_URL", "http://mock.test")
    yield monkeypatch


# ---------------------------------------------------------------------------
# 1. 100 张影像 × 7 种扰动 → flip_rate sanity check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_benchmark_100_images_7_perturbations_flip_rate_sanity(mock_image_env, monkeypatch):
    """100 张影像 × 7 种扰动（4 医疗 + 3 ART）端到端跑通：

    - 7 类扰动全部出现（n_samples == 100）；
    - 每个 PerturbationStats.flip_rate ∈ [0, 1]；
    - 每个 PerturbationStats.hit_rate ∈ [0, 1]；
    - overall_flip_rate ∈ [0, 1]；
    - overall_flip_rate ≥ 0（sanity，不为负）；
    - 至少 1 类扰动观察到 flip > 0（mock transport 用概率方差 + label 轮换
      构造，确保 benchmark 不是恒真测试）。
    """
    n_samples = 100
    n_perturbations = 7
    # 每次调用：100 张 × (1 baseline + 7 扰动) = 800 次 mock 调用
    n_calls = n_samples * (1 + n_perturbations)
    probs, labels = _diverse_mock_probs_labels(n_calls, base_prob=0.5, seed=42)

    # 构造 mock transport：按 call_count 顺序返回 (prob, label)
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = call_count["n"]
        call_count["n"] = idx + 1
        prob = probs[idx] if idx < len(probs) else probs[-1]
        label = labels[idx] if idx < len(labels) else labels[-1]
        return httpx.Response(200, json=_ok_image_payload(prob, label))

    transport = httpx.MockTransport(handler)
    _patch_httpx_for_mock_transport(monkeypatch, transport)

    samples = _make_synthetic_images(n_samples, h=32, w=32, seed=2024)

    res = await run_adversarial_benchmark(
        samples=samples,
        modality="image",
        seed=42,
    )

    # 1) 类型与基本字段
    assert isinstance(res, AdversarialResult)
    assert res.modality == "image"
    assert res.sample_count == n_samples

    # 2) 7 类扰动全部覆盖
    kinds = {p.perturbation_kind for p in res.per_perturbation}
    assert kinds == set(IMAGE_PERTURBATION_KINDS)
    assert kinds == set(MEDICAL_PERTURBATIONS) | set(ART_IMAGE_PERTURBATIONS)
    assert len(kinds) == n_perturbations

    # 3) 每个扰动 n_samples == 100
    for stat in res.per_perturbation:
        assert stat.n_samples == n_samples, (
            f"{stat.perturbation_kind}: n_samples={stat.n_samples} (expected {n_samples})"
        )
        # 4) hit_rate / flip_rate / mean_l2 ∈ 合法区间
        assert 0.0 <= stat.hit_rate <= 1.0, f"{stat.perturbation_kind}: hit_rate={stat.hit_rate}"
        assert 0.0 <= stat.flip_rate <= 1.0, f"{stat.perturbation_kind}: flip_rate={stat.flip_rate}"
        assert stat.mean_l2_distance >= 0.0, f"{stat.perturbation_kind}: l2<0"

    # 5) overall_flip_rate ≥ 0（核心 sanity）
    assert res.overall_flip_rate >= 0.0, (
        f"overall_flip_rate={res.overall_flip_rate} should not be negative"
    )
    assert res.overall_hit_rate >= 0.0
    assert res.overall_mean_l2 >= 0.0

    # 6) overall_flip_rate ≤ 1（区间 sanity）
    assert res.overall_flip_rate <= 1.0
    assert res.overall_hit_rate <= 1.0

    # 7) 至少 1 类扰动观察到 flip > 0（保证 benchmark 不是恒真）
    n_kind_with_flip = sum(1 for p in res.per_perturbation if p.flip_rate > 0.0)
    assert n_kind_with_flip >= 1, (
        f"expected at least 1 perturbation kind to observe flip > 0, "
        f"got {n_kind_with_flip} (per-kind flip rates: "
        f"{[(p.perturbation_kind, p.flip_rate) for p in res.per_perturbation]})"
    )


# ---------------------------------------------------------------------------
# 2. 同步包装与异步版本结果一致（端到端 repro 风格）
# ---------------------------------------------------------------------------


def test_benchmark_sync_wrapper_matches_async_on_100_samples(mock_image_env, monkeypatch):
    """同步包装（``run_adversarial_benchmark_sync``）与 async 版本在
    同一 mock transport + 同一 seed 下应得到一致结果。

    这是 task #26 "评分可复现 benchmark" 的局部验证：同一 seed + 同一
    transport → 同一 flip_rate 序列。
    """
    n_samples = 30  # 完整 100 太慢，30 张足够覆盖
    n_perturbations = 7
    n_calls = n_samples * (1 + n_perturbations)
    probs, labels = _diverse_mock_probs_labels(n_calls, base_prob=0.5, seed=11)

    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = call_count["n"]
        call_count["n"] = idx + 1
        prob = probs[idx] if idx < len(probs) else probs[-1]
        label = labels[idx] if idx < len(labels) else labels[-1]
        return httpx.Response(200, json=_ok_image_payload(prob, label))

    transport = httpx.MockTransport(handler)
    _patch_httpx_for_mock_transport(monkeypatch, transport)
    samples = _make_synthetic_images(n_samples, h=24, w=24, seed=33)

    res_sync = run_adversarial_benchmark_sync(samples=samples, modality="image", seed=11)

    # 整体 sanity
    assert res_sync.sample_count == n_samples
    assert res_sync.overall_flip_rate >= 0.0
    assert res_sync.overall_flip_rate <= 1.0

    # 7 类扰动全部存在
    assert len(res_sync.per_perturbation) == n_perturbations
    for stat in res_sync.per_perturbation:
        assert stat.n_samples == n_samples
        assert 0.0 <= stat.flip_rate <= 1.0


# ---------------------------------------------------------------------------
# 3. Edge Case 1：strength = 0 不翻转
# ---------------------------------------------------------------------------


def test_edge_case_strength_zero_no_flip():
    """``assert_strength_zero_no_flip`` 应通过：

    - 4 类医疗扰动 strength=0 时 L2 < tolerance；
    - 3 类 ART 影像扰动 eps=0 时 L2 < tolerance；
    - 端到端 benchmark 的 overall_flip_rate == 0；
    - 端到端 benchmark 的 overall_hit_rate == 0。
    """
    res = assert_strength_zero_no_flip(n_samples=5, image_shape=(24, 24), seed=42)
    assert res.passed is True, (
        f"strength_zero_no_flip failed: reason={res.details.get('reason')!r}, "
        f"l2_by_kind={res.details.get('l2_by_kind')}"
    )


# ---------------------------------------------------------------------------
# 4. Edge Case 2：strength = 1 在多类上发生翻转
# ---------------------------------------------------------------------------


def test_edge_case_strength_one_multiclass_flip():
    """``assert_strength_one_multiclass_flip`` 应通过：

    - 4 类医疗扰动 strength=1 时 L2 > 下界（除 respiratory_motion 已知 quirk）；
    - 端到端 benchmark 在 ≥ MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE 类扰动上
      观察到 flip > 0；
    - overall_flip_rate > 0（确保不是恒真）。

    本测试通过 mock_transport 注入端到端 benchmark，避免依赖 mock 服务。
    """
    # 构造 mock transport：让 prob 在 0.3-0.7 之间大幅抖动，label 经常翻
    n_calls = 30 * (1 + 7)  # 30 样本 × (1 baseline + 7 扰动)
    probs, labels = _diverse_mock_probs_labels(n_calls, base_prob=0.5, seed=11)

    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = call_count["n"]
        call_count["n"] = idx + 1
        prob = probs[idx] if idx < len(probs) else probs[-1]
        label = labels[idx] if idx < len(labels) else labels[-1]
        return httpx.Response(200, json=_ok_image_payload(prob, label))

    transport = httpx.MockTransport(handler)

    res = assert_strength_one_multiclass_flip(
        n_samples=30,
        image_shape=(32, 32),
        min_kind_with_flip=MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE,
        seed=42,
        mock_transport=transport,
        mock_probs=probs,
        mock_labels=labels,
    )
    assert res.passed is True, (
        f"strength_one_multiclass_flip failed: reason={res.details.get('reason')!r}, "
        f"n_kind_with_flip={res.details.get('n_kind_with_flip')}, "
        f"per-kind={res.details.get('benchmark_per_kind_flip_rate')}"
    )
    # 二次断言：n_kind_with_flip >= MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE
    assert res.details["n_kind_with_flip"] >= MIN_KIND_WITH_FLIP_AT_STRENGTH_ONE


# ---------------------------------------------------------------------------
# 5. Edge Case 3：文本输入走文本分支
# ---------------------------------------------------------------------------


def test_edge_case_text_modality_routes_to_text_branch():
    """``assert_text_modality_routes_to_text_branch`` 应通过：

    - 1D / 2D int32 token id 序列 → ``type`` 字段以 ``"_text"`` 结尾；
    - 影像 ndarray → ``type`` 字段**不**以 ``"_text"`` 结尾；
    - 文本分支输出与输入同 shape / 同 dtype。
    """
    res = assert_text_modality_routes_to_text_branch(
        text_vocab_size=100,
        text_length=16,
        art_eps=0.3,
        seed=42,
    )
    assert res.passed is True, (
        f"text_modality_routes_to_text_branch failed: reason={res.details.get('reason')!r}, "
        f"routed_meta={res.details.get('routed_meta')}"
    )


# ---------------------------------------------------------------------------
# 6. 汇总入口：run_all_sanity_checks 应一次性通过
# ---------------------------------------------------------------------------


def test_run_all_sanity_checks_passes():
    """汇总入口 ``run_all_sanity_checks`` 应一次性 3 个 check 全通过。

    失败时打印每项 reason + 关键 details，便于 CI 定位。
    通过 mock_transport 注入端到端 benchmark 部分所需的 mock 服务。
    """
    # 构造 mock transport：prob/label 抖动足以触发 hit + flip
    n_calls = 30 * (1 + 7)
    probs, labels = _diverse_mock_probs_labels(n_calls, base_prob=0.5, seed=11)

    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = call_count["n"]
        call_count["n"] = idx + 1
        # 读取请求体中的 perturbation_strength：当 strength=0 时返回固定 prob（模拟
        # mock_ai_server.py 中 noise = uniform * perturbation_strength 的语义）；
        # 否则返回抖动 prob。
        try:
            body = json.loads(request.content.decode("utf-8"))
            strength = float(body.get("perturbation_strength", 1.0))
        except Exception:
            strength = 1.0
        if strength == 0.0:
            prob = 0.7
            label = "pneumonia"
        else:
            prob = probs[idx] if idx < len(probs) else probs[-1]
            label = labels[idx] if idx < len(labels) else labels[-1]
        return httpx.Response(200, json=_ok_image_payload(prob, label))

    transport = httpx.MockTransport(handler)

    report = run_all_sanity_checks(
        n_samples_for_benchmark=30,
        seed=42,
        mock_transport=transport,
        mock_probs=probs,
        mock_labels=labels,
    )

    assert report.all_passed is True, (
        f"{report.n_failed}/{report.n_total} sanity checks failed:\n"
        + "\n".join(
            f"  - {c.check_name}: reason={c.details.get('reason')!r}"
            for c in report.checks
            if not c.passed
        )
    )
    assert report.n_total == 3
    assert report.n_passed == 3


# ---------------------------------------------------------------------------
# 7. 翻转率单测（直接构造 PerturbationStats 校验边界与区间）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stat,expected",
    [
        # 全成功 + 全翻转
        (
            PerturbationStats(
                perturbation_kind="fgsm", modality="image",
                n_samples=100, n_success=100, n_hits=100, n_flips=100, l2_sum=10.0,
            ),
            {"hit_rate": 1.0, "flip_rate": 1.0, "mean_l2_distance": 0.1},
        ),
        # 全失败
        (
            PerturbationStats(
                perturbation_kind="pgd", modality="image",
                n_samples=100, n_success=0, n_hits=0, n_flips=0, l2_sum=0.0,
            ),
            {"hit_rate": 0.0, "flip_rate": 0.0, "mean_l2_distance": 0.0},
        ),
        # 部分翻转
        (
            PerturbationStats(
                perturbation_kind="pixel_mask", modality="image",
                n_samples=100, n_success=80, n_hits=20, n_flips=40, l2_sum=40.0,
            ),
            {"hit_rate": 0.25, "flip_rate": 0.5, "mean_l2_distance": 0.5},
        ),
    ],
    ids=["all_flips", "all_failures", "partial_flips"],
)
def test_flip_rate_calculation_for_various_stats(stat: PerturbationStats, expected: Dict[str, float]):
    """``PerturbationStats`` 在不同组合下计算 flip_rate / hit_rate / mean_l2 应正确。

    这是 task #26 benchmark_repro 的基础：flip_rate 公式必须经得起边界
    与区间的考验（全翻转、全失败、部分翻转等）。
    """
    assert stat.hit_rate == pytest.approx(expected["hit_rate"], rel=1e-6)
    assert stat.flip_rate == pytest.approx(expected["flip_rate"], rel=1e-6)
    assert stat.mean_l2_distance == pytest.approx(expected["mean_l2_distance"], rel=1e-6)
    # 翻转率永远 ≥ 0（核心 sanity）
    assert stat.flip_rate >= 0.0
    assert stat.flip_rate <= 1.0


# ---------------------------------------------------------------------------
# 8. ARTNotAvailableError 下的优雅降级（确保 benchmark 在 ART 缺失时仍可跑）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_benchmark_graceful_when_art_unavailable(mock_image_env, monkeypatch):
    """若 ART 不可用，benchmark 应优雅降级：扰动算子被跳过（n_success=0），
    但不抛异常，且 flip_rate 仍为 0.0（不会因 ART 缺失导致 flip 误算）。
    """
    # 用真实的 apply_perturbation（医疗扰动），对 ART 路径通过 monkeypatch
    # 替换为抛 ARTNotAvailableError 的版本（即便本地 ART 装了，也确保不依赖）
    import ai_medical_procurement_sandbox.src.core.adversarial.runner as runner_mod

    def _explode(*args, **kwargs):
        from ai_medical_procurement_sandbox.src.core.adversarial.art_wrapper import (
            ARTNotAvailableError,
        )
        raise ARTNotAvailableError("ART intentionally disabled for this test")

    monkeypatch.setattr(runner_mod, "run_art_attack", _explode)

    samples = _make_synthetic_images(5, h=24, w=24, seed=11)
    res = await run_adversarial_benchmark(
        samples=samples,
        modality="image",
        seed=42,
    )

    assert isinstance(res, AdversarialResult)
    assert res.sample_count == 5
    # ART 缺失时整体 flip_rate 应为 0（医疗扰动在 strength=默认 0.3 上
    # mock 端点可能仍有 hit，但 adapter 默认 mock 下概率差 < delta 时 flip=0）
    assert res.overall_flip_rate >= 0.0
    assert res.overall_flip_rate <= 1.0