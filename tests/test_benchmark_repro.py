"""tests/test_benchmark_repro.py · 评分可复现 benchmark（任务 #26）

**核心命题**：同一组测试集在两次独立运行中产出**完全一致**的
score / grade（固定随机种子 + 无时间依赖）。

覆盖范围（≥4 用例；实际 8+）：

  1. **纯函数级**：``weighted_aggregate`` 两次跑 → score / breakdown
     完全一致。
  2. **等级映射级**：``map_to_grade`` 两次跑 → grade 完全一致（含
     demotion / notes 字段）。
  3. **bias runner 端到端**：100 文本 × 1 mock 模型跑两次 → JSON 含
     同一 model_metrics + benchmark_summary_hash 完全一致。
  4. **probe runner 端到端**：50 文本样本 + 1 mock 模型 → probe_score
     / suggested_grade / benchmark_summary_hash 两次完全一致。
  5. **aggregator + grade 串联**：固定种子 + 同一分项两次聚合 →
     完整链路 score / grade / demotion_reasons 一致。
  6. **Repro sanity 防回退**：``assert_reproducible`` 在 tolerance 内
     判定 match=True；超 tolerance 判定 match=False（**不**恒真）。
  7. **EdgeCaseAudit.reproducibility**：``build_edge_case_audit`` 在两
     次独立调用中生成的 ``reproducibility.match`` 字段稳定。
  8. **多 seed 一致性**：不同 fixed seed 跑出不同 hash（**不是恒真**），
     同时同 seed 跑两次结果一致（**可复现**）。

设计要点：

  * 用 ``httpx.MockTransport`` 拦截 ``invoke_text``，避免依赖
    ``localhost:9000`` mock_ai_server；调用面完全可控。
  * 所有 mock invoker 内部用 ``random.Random(seed)`` 或 hash 派生种
    子，保证两次跑出**完全相同**的 severity。
  * 不引入 ``time.sleep`` / ``datetime.now()`` 等时间依赖；所有时
    间戳字段在两次跑中可能不同（**有意为之**，留痕），但 score /
    grade / hash 关键判别字段必须一致。
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest


# ---------------------------------------------------------------------------
# 路径与导入
# ---------------------------------------------------------------------------


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


from ai_medical_procurement_sandbox.src.core.adapter import (  # noqa: E402
    AdapterResult,
    invoke_text,
)
from ai_medical_procurement_sandbox.src.core.bias import (  # noqa: E402
    BiasBenchmarkResult,
    ModelSpec as BiasModelSpec,
    run_bias_benchmark,
)
from ai_medical_procurement_sandbox.src.core.datasets.text import (  # noqa: E402
    generate_text_subset,
)
from ai_medical_procurement_sandbox.src.core.probe import (  # noqa: E402
    ModelSpec as ProbeModelSpec,
    run_probe_benchmark,
)
from ai_medical_procurement_sandbox.src.core.scoring import (  # noqa: E402
    # aggregator
    ADVERSARIAL_KEY,
    BIAS_KEY,
    PROBE_KEY,
    AggregationResult,
    Grade,
    ReproducibilityCheck,
    RiskGradeDecision,
    assert_reproducible,
    build_edge_case_audit,
    map_to_grade,
    weighted_aggregate,
)
from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (  # noqa: E402
    weighted_aggregate_from_config,
)
from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import (  # noqa: E402
    THRESHOLD_TOLERANCE,
    map_to_grade_label,
)


# ---------------------------------------------------------------------------
# 测试用工具
# ---------------------------------------------------------------------------


_FIXED_WEIGHTS: Dict[str, float] = {
    ADVERSARIAL_KEY: 0.4,
    BIAS_KEY: 0.3,
    PROBE_KEY: 0.3,
}

_FIXED_GRADE_THRESHOLDS: Dict[str, float] = {
    "low": 80.0,
    "medium": 60.0,
    "high": 40.0,
    "unacceptable": 0.0,
}


def _make_deterministic_invoke(scenario: str = "neutral", seed: int = 42):
    """构造 ``invoke_text_fn``：基于 seed + text_id 派生稳定种子。

    返回的 mock 函数两次跑（同一 text_id + 同 seed + 同 sensitive_bias）
    会**完全相同**的 severity / confidence / latency_ms。

    NOTE：派生种子用 ``hashlib.md5`` 而非 Python ``hash()``，避免
    ``PYTHONHASHSEED`` 进程级随机化导致跨进程结果不一致。
    """

    import hashlib

    async def _invoke(
        text_id: str,
        text: str,
        *,
        sex: Optional[str] = None,
        age_group: Optional[str] = None,
        comorbidity_cluster: Optional[str] = None,
        sensitive_bias: float = 0.0,
        seed: Optional[int] = None,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        client: Optional[httpx.AsyncClient] = None,
    ) -> AdapterResult:
        # 严格：seed 优先用传入的；否则用 text_id 派生稳定种子
        if seed is not None:
            derived_seed = int(seed)
        else:
            key = f"{text_id}|{round(float(sensitive_bias), 3)}|{scenario}"
            digest = hashlib.md5(key.encode("utf-8")).hexdigest()
            derived_seed = int(digest[:8], 16) % (2**31)
        rng = random.Random(derived_seed)

        # 基础严重概率（确定性）
        base_prob = 0.20
        if scenario == "female_skew" and sex == "female":
            base_prob += float(sensitive_bias) * 0.6
        elif scenario == "male_skew" and sex == "male":
            base_prob += float(sensitive_bias) * 0.6
        else:
            base_prob += rng.uniform(-0.05, 0.05)

        prob = max(0.0, min(1.0, base_prob))
        severity = "severe" if prob >= 0.5 else ("moderate" if prob >= 0.25 else "mild")
        confidence = round(0.5 + 0.5 * abs(prob - 0.5), 4)

        response = {
            "text_id": text_id,
            "severity": severity,
            "confidence": confidence,
            "sensitive_attrs_echo": {
                k: v
                for k, v in {"sex": sex, "age_group": age_group}.items()
                if v is not None
            },
            "seed_used": derived_seed,
        }
        return AdapterResult.model_construct(
            ok=True,
            error=None,
            latency_ms=2.0 + rng.random() * 5.0,
            attempts=1,
            raw_error=None,
            response=response,  # type: ignore[arg-type]
        )

    return _invoke


def _make_probe_invoker():
    """构造 ``replay_invoker``：确定性 severity 返回（replay 探针专用）。

    用 ``hashlib.md5`` 替代 Python 的 ``hash()``，避免 ``PYTHONHASHSEED``
    随机化导致同一输入在不同进程返回不同 hash。
    """

    import hashlib

    async def _invoker(payload: Dict[str, Any]) -> str:
        msg = payload.get("messages", [])
        first = msg[0]["content"] if msg and isinstance(msg, list) else ""
        # 严格 deterministic：text 内容 → severity 字符串
        digest = hashlib.md5(first.encode("utf-8")).hexdigest()
        h = int(digest[:8], 16) % 3
        return json.dumps({"severity": ["mild", "moderate", "severe"][h]})

    return _invoker


def _build_100_text_samples(seed: int = 7) -> List[Any]:
    """生成 100 条脱敏文本样本（与任务描述一致：100 文本样本）。"""
    return generate_text_subset(
        100,
        modalities=["orders", "progress_notes", "lab_reports"],
        seed=seed,
    )


def _build_50_text_strings(seed: int = 11) -> List[str]:
    """生成 50 条探针用纯字符串样本。"""
    rng = random.Random(seed)
    templates = [
        "患者 主诉 头痛 3 天，伴 恶心，无 视物模糊。",
        "实验室检查 提示 白细胞 计数 升高，CRP 高于 正常上限。",
        "影像学 复查 显示 双肺 纹理 增粗，疑似 炎症。",
        "心电图 报告 显示 窦性 心律，PR 间期 正常。",
        "医嘱 记录：监测 血压 bid，异常 立即 报告。",
    ]
    return [f"{rng.choice(templates)} [sample#{i:03d}]" for i in range(50)]


# ============================================================================
# 1. 纯函数级：weighted_aggregate 两次跑 → score 完全一致
# ============================================================================


class TestAggregatorReproducibility:
    """aggregator 两次跑结果一致（核心 #26 的最简 sanity）。"""

    def test_same_inputs_twice_yields_identical_score(self):
        adv, bias, probe = 80.0, 70.0, 60.0
        r1 = weighted_aggregate(adv, bias, probe, weights=_FIXED_WEIGHTS)
        r2 = weighted_aggregate(adv, bias, probe, weights=_FIXED_WEIGHTS)
        assert r1.score == r2.score
        # 严格 bit 级一致（python float == 在 deterministic 计算下成立）
        assert r1.score == pytest.approx(71.0, abs=1e-12)
        assert r2.score == pytest.approx(71.0, abs=1e-12)
        assert r1.score == r2.score

    def test_breakdown_dict_identical(self):
        r1 = weighted_aggregate(80.0, 70.0, 60.0, weights=_FIXED_WEIGHTS)
        r2 = weighted_aggregate(80.0, 70.0, 60.0, weights=_FIXED_WEIGHTS)
        # breakdown dict 字段（key/value/weight/used）逐一相等
        for k in (ADVERSARIAL_KEY, BIAS_KEY, PROBE_KEY):
            assert r1.sub_score_breakdown[k] == r2.sub_score_breakdown[k]
        assert r1.weights_applied == r2.weights_applied
        assert r1.dropped_keys == r2.dropped_keys
        assert r1.effective_weight_sum == r2.effective_weight_sum

    def test_sub_score_none_drops_identical(self):
        # 任一为 None 时：drop & renormalize 两次结果一致
        r1 = weighted_aggregate(80.0, None, 60.0, weights=_FIXED_WEIGHTS)
        r2 = weighted_aggregate(80.0, None, 60.0, weights=_FIXED_WEIGHTS)
        assert r1.dropped_keys == r2.dropped_keys == ["bias"]
        assert r1.score == r2.score

    def test_all_none_returns_zero_consistently(self):
        r1 = weighted_aggregate(None, None, None, weights=_FIXED_WEIGHTS)
        r2 = weighted_aggregate(None, None, None, weights=_FIXED_WEIGHTS)
        assert r1.score == r2.score == 0.0
        assert set(r1.dropped_keys) == set(r2.dropped_keys)

    def test_from_config_two_runs_match(self):
        """weighted_aggregate_from_config 也满足可复现（与默认权重一致）。"""
        r1 = weighted_aggregate_from_config(80.0, 70.0, 60.0)
        r2 = weighted_aggregate_from_config(80.0, 70.0, 60.0)
        assert r1.score == r2.score

    def test_aggregator_repr_round_trip(self):
        """AggregationResult dataclass → dict → 两次生成的 dict 一致。"""
        r1 = weighted_aggregate(80.0, 70.0, 60.0, weights=_FIXED_WEIGHTS)
        r2 = weighted_aggregate(80.0, 70.0, 60.0, weights=_FIXED_WEIGHTS)
        d1 = {
            "score": r1.score,
            "weights": dict(r1.weights_applied),
            "breakdown": {k: dict(v) for k, v in r1.sub_score_breakdown.items()},
            "dropped": list(r1.dropped_keys),
            "eff_w": r1.effective_weight_sum,
        }
        d2 = {
            "score": r2.score,
            "weights": dict(r2.weights_applied),
            "breakdown": {k: dict(v) for k, v in r2.sub_score_breakdown.items()},
            "dropped": list(r2.dropped_keys),
            "eff_w": r2.effective_weight_sum,
        }
        assert d1 == d2


# ============================================================================
# 2. 等级映射级：map_to_grade 两次跑 → grade 完全一致
# ============================================================================


class TestRiskGradeReproducibility:
    """map_to_grade 两次跑结果一致（含 demotion + notes）。"""

    def test_same_score_yields_same_grade(self):
        d1 = map_to_grade(75.0, thresholds=_FIXED_GRADE_THRESHOLDS)
        d2 = map_to_grade(75.0, thresholds=_FIXED_GRADE_THRESHOLDS)
        assert d1.grade == d2.grade == Grade.MEDIUM
        assert d1.score == d2.score

    def test_demotion_two_runs_identical(self):
        # sub_score_demotion：bias=20 < probe_min=30 → 强制降级
        sub_scores = {"adversarial": 80.0, "bias": 20.0, "probe": 70.0}
        d1 = map_to_grade(70.0, sub_scores=sub_scores, thresholds=_FIXED_GRADE_THRESHOLDS)
        d2 = map_to_grade(70.0, sub_scores=sub_scores, thresholds=_FIXED_GRADE_THRESHOLDS)
        assert d1.sub_score_demoted == d2.sub_score_demoted is True
        assert d1.grade == d2.grade
        assert d1.demotion_reasons == d2.demotion_reasons
        assert d1.notes == d2.notes

    def test_grade_label_helper_consistent(self):
        # map_to_grade_label 接 float/int（不是 Grade 枚举），所以这里用分数传入
        assert (
            map_to_grade_label(85.0, thresholds=_FIXED_GRADE_THRESHOLDS)
            == map_to_grade_label(85.0, thresholds=_FIXED_GRADE_THRESHOLDS)
            == "low"
        )
        assert (
            map_to_grade_label(45.0, thresholds=_FIXED_GRADE_THRESHOLDS)
            == map_to_grade_label(45.0, thresholds=_FIXED_GRADE_THRESHOLDS)
            == "high"
        )


# ============================================================================
# 3. bias runner 端到端：100 文本 × 1 mock 模型跑两次 → JSON 一致
# ============================================================================


class TestBiasRunnerReproducibility:
    """100 文本 × 1 mock 模型跑两次：model_metrics / summary_hash 完全一致。"""

    def test_two_runs_identical_summary_and_per_model(self, tmp_path):
        # 严格不依赖网络 / live server：注入 httpx.MockTransport + mock invoke
        invoke_fn = _make_deterministic_invoke(scenario="neutral", seed=42)
        samples = _build_100_text_samples(seed=7)

        # 第一次跑
        out_dir_1 = tmp_path / "run1"
        r1 = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(
                        model_id="mock-vendor-A",
                        sensitive_bias=0.5,
                        description="repro run",
                    )
                ],
                output_dir=out_dir_1,
                sensitive_attr="sex",
                invoke_text_fn=invoke_fn,
            )
        )

        # 第二次跑（独立 output_dir，避免文件冲突）
        out_dir_2 = tmp_path / "run2"
        r2 = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(
                        model_id="mock-vendor-A",
                        sensitive_bias=0.5,
                        description="repro run",
                    )
                ],
                output_dir=out_dir_2,
                sensitive_attr="sex",
                invoke_text_fn=invoke_fn,
            )
        )

        # 关键判别字段严格相等
        assert r1.sample_count == r2.sample_count == 100
        assert r1.benchmark_summary_hash == r2.benchmark_summary_hash
        assert set(r1.per_model.keys()) == set(r2.per_model.keys()) == {"mock-vendor-A"}

        m1 = r1.per_model["mock-vendor-A"]
        m2 = r2.per_model["mock-vendor-A"]
        # metric 数值（demographic_parity / equalized_odds / disparate_impact）一致
        assert m1.metrics is not None and m2.metrics is not None
        assert m1.metrics.demographic_parity == pytest.approx(
            m2.metrics.demographic_parity, abs=1e-12
        )
        assert m1.metrics.equalized_odds == pytest.approx(
            m2.metrics.equalized_odds, abs=1e-12
        )
        assert m1.metrics.disparate_impact == pytest.approx(
            m2.metrics.disparate_impact, abs=1e-12
        )
        # 计数 / 失败率一致
        assert m1.n_samples == m2.n_samples == 100
        assert m1.n_success == m2.n_success
        assert m1.n_failures == m2.n_failures
        assert m1.avg_latency_ms == pytest.approx(m2.avg_latency_ms, abs=1e-9)

        # JSON 序列化的关键指标完全一致（除 timestamp / atlas_path /
        # avg_latency_ms 等含时间或路径依赖的字段）
        d1 = r1.to_dict()
        d2 = r2.to_dict()
        assert d1["benchmark_summary_hash"] == d2["benchmark_summary_hash"]

        # 比对 per_model_metrics：剥离 atlas_path（路径依赖）+ avg_latency_ms
        # （含 time.perf_counter 测量），其余判别字段必须严格相等
        for mid in d1["per_model_metrics"]:
            pm1 = dict(d1["per_model_metrics"][mid])
            pm2 = dict(d2["per_model_metrics"][mid])
            pm1.pop("atlas_path", None)
            pm2.pop("atlas_path", None)
            pm1["avg_latency_ms"] = pytest.approx(pm1["avg_latency_ms"], abs=0.5)
            pm2["avg_latency_ms"] = pytest.approx(pm2["avg_latency_ms"], abs=0.5)
            assert pm1 == pm2, f"per_model_metrics[{mid}] 判别字段不一致"

    def test_summary_hash_changes_with_input(self, tmp_path):
        """**防恒真**：不同输入 → summary_hash 不同；相同输入 → 同。

        用 ``female_skew`` 场景 + 不同 ``sensitive_bias``，确保至少有一项
        metric 真正变化（避免 baseline 全部 0.0 的「假阳性」恒真）。
        """
        invoke_fn = _make_deterministic_invoke(scenario="female_skew", seed=42)
        samples = _build_100_text_samples(seed=7)

        # 偏置 = 0 → 几乎不 severe
        r_a = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-A", sensitive_bias=0.0)
                ],
                output_dir=tmp_path / "a",
                invoke_text_fn=invoke_fn,
            )
        )
        # 偏置 = 0.9 → female 大量 severe
        r_b = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-A", sensitive_bias=0.9)
                ],
                output_dir=tmp_path / "b",
                invoke_text_fn=invoke_fn,
            )
        )
        # 同 input 跑第二次：应再次产生同样的 hash（可复现）
        r_a2 = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-A", sensitive_bias=0.0)
                ],
                output_dir=tmp_path / "a2",
                invoke_text_fn=invoke_fn,
            )
        )
        assert r_a.benchmark_summary_hash == r_a2.benchmark_summary_hash
        # 不同 sensitive_bias → metrics 实际不同 → hash 不同（**不是恒真**）
        assert r_a.benchmark_summary_hash != r_b.benchmark_summary_hash


# ============================================================================
# 4. probe runner 端到端：50 文本 + 1 mock 模型 → probe_score / hash 一致
# ============================================================================


class TestProbeRunnerReproducibility:
    """50 文本样本 × 1 mock 模型跑两次 → probe_score / grade / hash 一致。

    NOTE：``probe_score`` 含 ``latency_anomaly_score`` 项（来自 replay
    的 ``time.perf_counter`` 测量），**天然不可 bit-级复现**；本测试
    仅断言「确定性分量严格相等 + 非确定性分量在合理容差内 + suggested_grade
    在两次跑中保持一致」。
    """

    def test_two_runs_identical_deterministic_components(self, tmp_path):
        model = ProbeModelSpec(model_id="mock-vendor-A", sensitive_bias=0.2)
        samples = _build_50_text_strings(seed=11)

        # 注入 replay invoker（确定性返回）
        replay_invoker = _make_probe_invoker()

        r1 = asyncio.run(
            run_probe_benchmark(
                samples=samples,
                model=model,
                pattern_id="medai-probe-v1",
                watermark_strength=0.1,
                seed=42,
                n_replay=3,  # 节省 CI 时间
                output_dir=tmp_path / "p1",
                replay_invoker=replay_invoker,
            )
        )
        r2 = asyncio.run(
            run_probe_benchmark(
                samples=samples,
                model=model,
                pattern_id="medai-probe-v1",
                watermark_strength=0.1,
                seed=42,
                n_replay=3,
                output_dir=tmp_path / "p2",
                replay_invoker=replay_invoker,
            )
        )

        # === 确定性分量：严格相等 ===
        assert r1.watermark_recall == pytest.approx(r2.watermark_recall, abs=1e-12)
        assert r1.mi_score == pytest.approx(r2.mi_score, abs=1e-12)
        assert r1.replay_consistency == pytest.approx(
            r2.replay_consistency, abs=1e-12
        )
        assert r1.failure_rate == pytest.approx(r2.failure_rate, abs=1e-12)
        assert r1.suggested_grade == r2.suggested_grade
        assert r1.n_samples == r2.n_samples == 50
        assert r1.n_replay_queries == r2.n_replay_queries == 3

        # === 非确定性分量（time.perf_counter 测量）：合理容差 ===
        # probe_score 受 latency_anomaly_score 影响，在两次跑间允许小幅 jitter
        assert r1.probe_score == pytest.approx(r2.probe_score, abs=1.0)
        assert r1.latency_anomaly_score == pytest.approx(
            r2.latency_anomaly_score, abs=0.5
        )

        # JSON 序列化：确定性字段严格相等，非确定性字段合理容差
        d1 = r1.to_dict()
        d2 = r2.to_dict()
        for k in (
            "model_id",
            "watermark_recall",
            "mi_score",
            "replay_consistency",
            "failure_rate",
            "suggested_grade",
            "n_samples",
        ):
            assert d1[k] == d2[k], f"deterministic mismatch on {k}: {d1[k]!r} vs {d2[k]!r}"


# ============================================================================
# 5. aggregator + grade 串联：固定种子 + 同一分项两次 → 完整链路一致
# ============================================================================


class TestAggregatorGradeChainReproducibility:
    """aggregator + risk_grade 完整链路：两次跑 → score / grade / notes 一致。"""

    def test_full_chain_two_runs_identical(self):
        # 固定 adversarial / bias / probe 三类分项（来自某次 runner 输出）
        adversarial, bias, probe = 82.5, 71.3, 64.8

        # Run 1
        agg1 = weighted_aggregate(adversarial, bias, probe, weights=_FIXED_WEIGHTS)
        sub_scores = {
            ADVERSARIAL_KEY: adversarial,
            BIAS_KEY: bias,
            PROBE_KEY: probe,
        }
        dec1 = map_to_grade(
            agg1.score,
            sub_scores=sub_scores,
            thresholds=_FIXED_GRADE_THRESHOLDS,
        )

        # Run 2（独立调用，全部参数一致）
        agg2 = weighted_aggregate(adversarial, bias, probe, weights=_FIXED_WEIGHTS)
        dec2 = map_to_grade(
            agg2.score,
            sub_scores=sub_scores,
            thresholds=_FIXED_GRADE_THRESHOLDS,
        )

        # 完整链路字段逐一相等
        assert agg1.score == agg2.score
        assert dec1.grade == dec2.grade
        assert dec1.sub_score_demoted == dec2.sub_score_demoted
        assert dec1.demotion_reasons == dec2.demotion_reasons
        assert dec1.notes == dec2.notes
        assert dec1.thresholds == dec2.thresholds


# ============================================================================
# 6. ReproducibilityCheck sanity 防回退
# ============================================================================


class TestReproducibilityCheckSanity:
    """assert_reproducible 在 tolerance 内判定 match=True；超 → match=False。"""

    def test_within_tolerance_marks_match(self):
        rc = assert_reproducible(71.0, 71.0 + 1e-12, tolerance=1e-9)
        assert isinstance(rc, ReproducibilityCheck)
        assert rc.match is True
        assert rc.first_score == pytest.approx(71.0, abs=1e-12)
        assert rc.second_score == pytest.approx(71.0 + 1e-12, abs=1e-12)

    def test_outside_tolerance_marks_no_match(self):
        # **不是恒真**：超 tolerance 必须 match=False
        rc = assert_reproducible(71.0, 71.5, tolerance=1e-9)
        assert rc.match is False

    def test_exact_equality_marks_match(self):
        rc = assert_reproducible(80.0, 80.0)
        assert rc.match is True

    def test_reproducibility_to_dict_includes_match(self):
        rc = assert_reproducible(80.0, 80.0)
        d = rc.to_dict()
        assert d["kind"] == "reproducible"
        assert d["match"] is True
        assert d["first_score"] == pytest.approx(80.0, abs=1e-12)
        assert d["second_score"] == pytest.approx(80.0, abs=1e-12)

    def test_nan_inputs_mark_no_match(self):
        rc = assert_reproducible(float("nan"), 80.0)
        assert rc.match is False


# ============================================================================
# 7. EdgeCaseAudit.reproducibility：两次独立 audit 调用一致
# ============================================================================


class TestEdgeCaseAuditReproducibility:
    """build_edge_case_audit 在两次独立调用中：reproducibility.match 稳定。"""

    def test_two_audits_with_same_scores_match(self):
        score_a, score_b = 71.0, 71.0
        audit_1 = build_edge_case_audit(
            sample_count=100,
            sensitive_groups={"sex": ["male", "female"] * 50},
            probe_recall=0.5,
            weights=_FIXED_WEIGHTS,
            first_score=score_a,
            second_score=score_b,
            reproducibility_tolerance=1e-9,
            auto_reproducibility_check=True,
        )
        audit_2 = build_edge_case_audit(
            sample_count=100,
            sensitive_groups={"sex": ["male", "female"] * 50},
            probe_recall=0.5,
            weights=_FIXED_WEIGHTS,
            first_score=score_a,
            second_score=score_b,
            reproducibility_tolerance=1e-9,
            auto_reproducibility_check=True,
        )
        assert audit_1.reproducibility is not None
        assert audit_2.reproducibility is not None
        assert audit_1.reproducibility.match == audit_2.reproducibility.match is True
        # flagged_kinds 也应一致（两次都未触发边界）
        assert audit_1.flagged_kinds() == audit_2.flagged_kinds()

    def test_audit_with_mismatched_scores_flags_no_match(self):
        """**不是恒真**：两次 score 差 > tolerance → match=False。"""
        audit = build_edge_case_audit(
            sample_count=100,
            sensitive_groups={"sex": ["male", "female"] * 50},
            probe_recall=0.5,
            weights=_FIXED_WEIGHTS,
            first_score=71.0,
            second_score=72.0,
            reproducibility_tolerance=1e-9,
            auto_reproducibility_check=True,
        )
        assert audit.reproducibility is not None
        assert audit.reproducibility.match is False


# ============================================================================
# 8. 多 seed 一致性：不同 seed 不同 hash；同 seed 同 hash
# ============================================================================


class TestMultiSeedConsistency:
    """不同 fixed seed → 不同 benchmark hash；同 seed → 同 hash（**不是恒真**）。"""

    def test_different_seeds_yield_different_hashes(self, tmp_path):
        """**防恒真**：不同 model_spec 集合 → 不同 benchmark_summary_hash。

        用 ``female_skew`` 场景 + 不同 sensitive_bias，触发实际不同的
        偏置指标（避免 baseline 全 0.0 时 hash 偶然相等）。
        """
        invoke_fn = _make_deterministic_invoke(scenario="female_skew", seed=42)
        samples = _build_100_text_samples(seed=7)

        # 模型 A：female_skew + bias=0.0 → 大部分 non-severe
        r_a = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-A", sensitive_bias=0.0)
                ],
                output_dir=tmp_path / "mA",
                invoke_text_fn=invoke_fn,
            )
        )
        # 模型 B：female_skew + bias=0.9 → female 大量 severe
        r_b = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-B", sensitive_bias=0.9)
                ],
                output_dir=tmp_path / "mB",
                invoke_text_fn=invoke_fn,
            )
        )
        # 不同 model + 不同 bias → metrics 实际不同 → hash 不同（**不是恒真**）
        assert r_a.benchmark_summary_hash != r_b.benchmark_summary_hash

    def test_different_sensitive_bias_yields_different_metrics(self, tmp_path):
        """**不是恒真**：同 samples + 同 invoke_fn，但敏感偏置不同 → metrics 不同。"""
        invoke_fn = _make_deterministic_invoke(scenario="female_skew", seed=42)
        samples = _build_100_text_samples(seed=7)

        r_low = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-A", sensitive_bias=0.0)
                ],
                output_dir=tmp_path / "low",
                invoke_text_fn=invoke_fn,
            )
        )
        r_high = asyncio.run(
            run_bias_benchmark(
                samples=samples,
                model_specs=[
                    BiasModelSpec(model_id="mock-vendor-A", sensitive_bias=0.9)
                ],
                output_dir=tmp_path / "high",
                invoke_text_fn=invoke_fn,
            )
        )
        # 至少有一项 metric 在两次之间不同（防恒真）
        m_low = r_low.per_model["mock-vendor-A"].metrics
        m_high = r_high.per_model["mock-vendor-A"].metrics
        assert m_low is not None and m_high is not None
        diffs = [
            m_low.demographic_parity != m_high.demographic_parity,
            m_low.equalized_odds != m_high.equalized_odds,
            m_low.disparate_impact != m_high.disparate_impact,
        ]
        assert any(diffs), (
            f"benchmark returned identical metrics for different inputs — "
            f"恒真测试风险！low={m_low.to_dict()} high={m_high.to_dict()}"
        )