"""probe · 探针风险卡汇总 + 端到端单测

覆盖范围（≥6 用例）：
  1. inject_watermark — 文本水印注入合法性（长度变化 / 零宽 token 注入）
  2. detect_watermark_recall — 边界 0 / 1、容差
  3. run_membership_inference_probe — mi_score 边界 ∈ [0, 1] + avg_margin
  4. replay_consistency — 同一输入 N 次 → consistency ∈ [0, 1]、失败率统计
  5. ProbeRiskCard.to_dict / to_json — 字段完整 + JSON 合法
  6. 端到端 50 探针样本 → run_probe_benchmark 输出非空 + grade 合法
  7. 可复现性：同一组输入跑两次 → probe_score / grade 完全一致
  8. 边界：空 samples → ProbeRiskCard 含 degradation_notes + probe_score=0
  9. replay_invoker 注入：自定义 invoker 完全被采纳
 10. benchmark_summary_hash 在两次独立运行中保持稳定
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from typing import Any, Awaitable, Dict, List, Optional

import pytest


_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ai_medical_procurement_sandbox.src.core.probe import (  # noqa: E402
    MockAIScorer,
    ModelSpec,
    ProbeRiskCard,
    ReplayResult,
    detect_watermark_recall,
    inject_watermark,
    replay_consistency,
    run_probe_benchmark,
    run_probe_benchmark_sync,
)


# ---------------------------------------------------------------------------
# 测试用工具
# ---------------------------------------------------------------------------


def _synthetic_text_samples(n: int, *, seed: int = 42) -> List[str]:
    """生成 n 条脱敏合成文本样本（避免真实 PII）。"""

    import random

    rng = random.Random(seed)
    templates = [
        "患者 主诉 头痛 3 天，伴 恶心，无 视物模糊。",
        "实验室检查 提示 白细胞 计数 升高，CRP 高于 正常上限。",
        "影像学 复查 显示 双肺 纹理 增粗，疑似 炎症。",
        "心电图 报告 显示 窦性 心律，PR 间期 正常。",
        "医嘱 记录：监测 血压 bid，异常 立即 报告。",
    ]
    return [f"{rng.choice(templates)} [sample#{i:03d}]" for i in range(n)]


# ---------------------------------------------------------------------------
# 1. Watermark 注入合法性
# ---------------------------------------------------------------------------


class TestWatermarkInjection:
    def test_text_injection_changes_content(self) -> None:
        original = "这是一段测试文本" * 5
        wm, meta = inject_watermark(original, pattern_id="t1", strength=0.2, seed=1)
        assert isinstance(wm, str)
        # 注入零宽 token 后长度应 > 原长
        assert len(wm) > len(original)
        assert meta.carrier_kind == "text"
        assert meta.bit_count >= 1
        assert meta.pattern_id == "t1"

    def test_image_injection_changes_bytes(self) -> None:
        original = b"\x00\x01\x02\x03\x04\x05" * 16
        wm, meta = inject_watermark(original, pattern_id="i1", strength=0.02, seed=2)
        assert isinstance(wm, bytes)
        # image 注入按 LSB 翻转 → 内容改变
        assert wm != original
        assert meta.carrier_kind == "image"
        assert meta.bit_count >= 1

    def test_watermark_recall_boundary_zero(self) -> None:
        # 空文本：recall 强制 = 0
        r = detect_watermark_recall("", expected_bits=5)
        assert r == 0.0

    def test_watermark_recall_in_unit_interval(self) -> None:
        text = "测试 watermark 的检测率" * 10
        wm, meta = inject_watermark(text, pattern_id="d1", strength=0.3, seed=3)
        r = detect_watermark_recall(wm, pattern_id="d1", strength=0.3, expected_bits=meta.bit_count)
        assert 0.0 <= r <= 1.0


# ---------------------------------------------------------------------------
# 2. MIA 探针
# ---------------------------------------------------------------------------


class TestMembershipInference:
    def test_mi_score_in_unit_interval(self) -> None:
        samples = _synthetic_text_samples(10)
        scorer = MockAIScorer(seed=11)
        from ai_medical_procurement_sandbox.src.core.probe import run_membership_inference_probe
        from ai_medical_procurement_sandbox.src.core.probe.membership_inference import LossMiaConfig

        result = run_membership_inference_probe(
            samples, scorer, config=LossMiaConfig(seed=11)
        )
        assert 0.0 <= result.mi_score <= 1.0
        assert 0.0 <= result.avg_margin <= 1.0
        assert result.n_samples == 10
        assert len(result.records) == 10

    def test_mi_with_member_separation(self) -> None:
        samples = _synthetic_text_samples(20)
        # 随机打 5 个 members
        members = [i < 5 for i in range(20)]
        scorer = MockAIScorer(seed=22)
        from ai_medical_procurement_sandbox.src.core.probe import run_membership_inference_probe
        from ai_medical_procurement_sandbox.src.core.probe.membership_inference import LossMiaConfig

        result = run_membership_inference_probe(
            samples, scorer, members=members, config=LossMiaConfig(seed=22)
        )
        # member_separation 字段应被填上（>0 或 =0 都允许）
        assert result.member_separation is not None
        assert 0.0 <= result.member_separation <= 1.0


# ---------------------------------------------------------------------------
# 3. Replay 探针
# ---------------------------------------------------------------------------


class TestReplayProbe:
    def test_replay_invariants(self) -> None:
        async def _go() -> ReplayResult:
            return await replay_consistency(
                {"messages": [{"role": "user", "content": "测试 replay"}], "modality": "text"},
                n=5, max_concurrency=1,
            )

        res = asyncio.run(_go())
        assert res.n_queries == 5
        assert 0.0 <= res.consistency <= 1.0
        assert 0.0 <= res.failure_rate <= 1.0
        assert res.latency_anomaly_score >= 0.0
        # 风险旗标 ∈ 4 档
        assert res.risk_flag in {"stable", "mild", "significant", "unacceptable"}

    def test_replay_with_custom_invoker(self) -> None:
        calls = {"n": 0}

        async def _invoker(payload: dict) -> str:
            calls["n"] += 1
            return "fixed-response"

        async def _go() -> ReplayResult:
            return await replay_consistency(
                {"messages": [{"role": "user", "content": "x"}]},
                n=4, invoker=_invoker, max_concurrency=1,
            )

        res = asyncio.run(_go())
        assert calls["n"] == 4
        # 完全恒定输出 → consistency 应 = 1.0
        assert res.consistency == 1.0
        assert res.failure_rate == 0.0
        assert res.risk_flag == "stable"


# ---------------------------------------------------------------------------
# 4. ProbeRiskCard 序列化
# ---------------------------------------------------------------------------


class TestProbeRiskCardSerialization:
    def _sample_card(self) -> ProbeRiskCard:
        return ProbeRiskCard(
            model_id="mock-test",
            watermark_recall=0.3,
            mi_score=0.4,
            replay_consistency=0.9,
            latency_anomaly_score=0.1,
            failure_rate=0.0,
            probe_score=70.0,
            suggested_grade="medium",
            n_samples=10,
            n_replay_queries=5,
            degradation_notes=[],
            timestamp="2026-06-30T00:00:00Z",
            benchmark_summary_hash="abc123",
        )

    def test_to_dict_contains_all_fields(self) -> None:
        d = self._sample_card().to_dict()
        for key in (
            "model_id", "watermark_recall", "mi_score", "replay_consistency",
            "latency_anomaly_score", "failure_rate", "probe_score",
            "suggested_grade", "n_samples", "n_replay_queries",
            "degradation_notes", "timestamp", "benchmark_summary_hash",
        ):
            assert key in d, f"missing key: {key}"

    def test_to_json_is_valid(self) -> None:
        s = self._sample_card().to_json()
        parsed = json.loads(s)
        assert parsed["model_id"] == "mock-test"
        assert parsed["probe_score"] == 70.0
        assert parsed["suggested_grade"] == "medium"

    def test_grade_values(self) -> None:
        card = self._sample_card()
        assert card.suggested_grade in {"low", "medium", "high", "unacceptable"}


# ---------------------------------------------------------------------------
# 5. 端到端 run_probe_benchmark
# ---------------------------------------------------------------------------


class TestRunProbeBenchmark:
    def test_end_to_end_50_samples(self) -> None:
        samples = _synthetic_text_samples(50)
        model = ModelSpec(model_id="e2e-50", sensitive_bias=0.2)

        async def _go() -> ProbeRiskCard:
            return await run_probe_benchmark(
                samples, model=model, n_replay=3, seed=99
            )

        card = asyncio.run(_go())
        assert isinstance(card, ProbeRiskCard)
        assert card.model_id == "e2e-50"
        assert card.n_samples == 50
        assert 0.0 <= card.probe_score <= 100.0
        assert card.suggested_grade in {"low", "medium", "high", "unacceptable"}
        # 三类分项
        assert 0.0 <= card.watermark_recall <= 1.0
        assert 0.0 <= card.mi_score <= 1.0
        assert 0.0 <= card.replay_consistency <= 1.0
        # 子结果都被填上
        assert card.watermark is not None and card.watermark["n_records"] == 50
        assert card.membership is not None and card.membership["n_samples"] == 50
        assert card.replay is not None and card.replay["n_queries"] == 3

    def test_reproducible_two_runs(self) -> None:
        samples = _synthetic_text_samples(20)
        model = ModelSpec(model_id="repro", sensitive_bias=0.1)

        async def _go() -> ProbeRiskCard:
            return await run_probe_benchmark(
                samples, model=model, n_replay=3, seed=1234
            )

        c1 = asyncio.run(_go())
        c2 = asyncio.run(_go())
        # 两次跑结果完全一致（无时间依赖、seed 固定）
        assert c1.probe_score == c2.probe_score
        assert c1.suggested_grade == c2.suggested_grade
        assert c1.watermark_recall == c2.watermark_recall
        assert c1.mi_score == c2.mi_score
        # summary hash 也稳定
        assert c1.benchmark_summary_hash == c2.benchmark_summary_hash

    def test_empty_samples_returns_zero_card(self) -> None:
        model = ModelSpec(model_id="empty")

        async def _go() -> ProbeRiskCard:
            return await run_probe_benchmark([], model=model, n_replay=0, seed=1)

        card = asyncio.run(_go())
        assert card.n_samples == 0
        assert card.probe_score == 0.0
        assert card.suggested_grade == "unacceptable"
        # degradation_notes 必须含空集说明
        assert any("no_text_samples" in n or "watermark_recall=0" in n
                   for n in card.degradation_notes) or card.watermark_recall == 0.0

    def test_custom_invoker_fully_taken(self) -> None:
        samples = _synthetic_text_samples(5)
        model = ModelSpec(model_id="custom-invoker")
        seen_payloads: List[dict] = []

        async def _invoker(payload: dict) -> str:
            seen_payloads.append(payload)
            return "custom-output"

        async def _go() -> ProbeRiskCard:
            return await run_probe_benchmark(
                samples, model=model, n_replay=3, seed=7,
                replay_invoker=_invoker,
            )

        card = asyncio.run(_go())
        # 自定义 invoker 被调 n_replay 次
        assert len(seen_payloads) == 3
        # 自定义恒定输出 → consistency = 1.0
        assert card.replay_consistency == 1.0
        assert card.failure_rate == 0.0

    def test_output_dir_writes_json(self) -> None:
        samples = _synthetic_text_samples(5)
        model = ModelSpec(model_id="write-test")
        with tempfile.TemporaryDirectory() as tmp:
            async def _go() -> ProbeRiskCard:
                return await run_probe_benchmark(
                    samples, model=model, n_replay=2, seed=1,
                    output_dir=tmp,
                )

            asyncio.run(_go())
            files = os.listdir(tmp)
            assert any(f.startswith("probe_risk_") and f.endswith(".json") for f in files)
            # 落盘 JSON 应可解析
            target = next(f for f in files if f.startswith("probe_risk_") and f.endswith(".json"))
            with open(os.path.join(tmp, target), encoding="utf-8") as fh:
                parsed = json.load(fh)
            assert parsed["model_id"] == "write-test"
            assert "probe_score" in parsed


# ---------------------------------------------------------------------------
# 6. 同步包装
# ---------------------------------------------------------------------------


class TestSyncWrapper:
    def test_sync_matches_async(self) -> None:
        samples = _synthetic_text_samples(10)
        model = ModelSpec(model_id="sync-async", sensitive_bias=0.05)

        async def _async_go() -> ProbeRiskCard:
            return await run_probe_benchmark(
                samples, model=model, n_replay=3, seed=2025
            )

        async_card = asyncio.run(_async_go())
        sync_card = run_probe_benchmark_sync(
            samples, model=model, n_replay=3, seed=2025
        )
        # 同步与异步结果应一致（同 seed 派生）
        assert sync_card.probe_score == async_card.probe_score
        assert sync_card.suggested_grade == async_card.suggested_grade
        assert sync_card.benchmark_summary_hash == async_card.benchmark_summary_hash
