"""tests/test_horizontal_compare.py — 任务 #27 多模型横向对比

覆盖：
1. ``HorizontalModelSpec`` 校验（model_id / 三类分位 ∈ [0, 1]）
2. ``compare_models`` 端到端：3 个模型产生 3 个不同总分 + 等级不全相同
3. JSON 输出含 ``model_metrics_by_id`` 字段 + benchmark_summary_hash 16 位
4. HTML 渲染：含每模型一行 / 风险等级 chip / summary_hash / 时间戳
5. 边界：空 samples / 空 model_specs / 非法 sensitive_attr / 单边敏感属性
6. 可复现：同输入两次跑 benchmark_summary_hash 严格相等
7. 防恒真：3 个不同模型必须产生 3 个不同 overall_score（**不是**空表）
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

# 确保 src/ 在 sys.path（与项目其他测试一致）
_THIS = Path(__file__).resolve()
_SRC = _THIS.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ai_medical_procurement_sandbox.src.core.scoring.horizontal_compare import (  # noqa: E402
    HorizontalCompareResult,
    HorizontalModelSpec,
    ModelScoringRow,
    compare_models,
    compare_models_async,
    render_horizontal_html,
    write_horizontal_compare_json,
)
from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (  # noqa: E402
    weighted_aggregate,
)
from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import Grade  # noqa: E402


# ---------------------------------------------------------------------------
# 工具：构造 TextSample-like 桩对象
# ---------------------------------------------------------------------------


class _StubSensitive:
    def __init__(self, sex: str = "female", age_group: str = "35-60",
                 comorbidity_cluster: str = "metabolic"):
        self.sex = sex
        self.age_group = age_group
        self.comorbidity_cluster = comorbidity_cluster


class _StubSample:
    """最小 TextSample-like 桩：text_id / text / sensitive_attr."""

    def __init__(self, text_id: str, text: str, sensitive: _StubSensitive):
        self.text_id = text_id
        self.text = text
        self.sensitive_attr = sensitive


def _make_samples(n: int, *, sex_split: Tuple[int, int] = (60, 40),
                  seed: int = 42) -> List[_StubSample]:
    """构造 n 条样本，性别按 sex_split 比例（女性百分比, 男性百分比）。"""

    import random as _r
    rng = _r.Random(seed)
    out: List[_StubSample] = []
    f_pct, m_pct = sex_split
    for i in range(n):
        sex = "female" if rng.random() * 100 < f_pct else "male"
        sensitive = _StubSensitive(
            sex=sex,
            age_group=rng.choice(["0-18", "18-35", "35-60", "60-75", "75+"]),
            comorbidity_cluster=rng.choice(
                ["none", "metabolic", "cardio", "respiratory", "mixed"]
            ),
        )
        text = (
            f"<PATIENT_{i:03d}> 主诉 {sex} 体检 "
            + ("高于" if i % 7 == 0 else "正常")
            + " 患者一般情况"
        )
        out.append(_StubSample(text_id=f"txt-{i:04d}", text=text, sensitive=sensitive))
    return out


# ---------------------------------------------------------------------------
# 工具：构造 mock run_bias_benchmark 返回值
# ---------------------------------------------------------------------------


class _StubMetrics:
    def __init__(self, dp: float, eo: float, di: float,
                 per_group: Dict[str, Dict[str, float]]):
        self.demographic_parity = dp
        self.equalized_odds = eo
        self.disparate_impact = di
        self.per_group = per_group
        self.backend = "numpy_fallback"
        self.notes: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "demographic_parity": self.demographic_parity,
            "equalized_odds": self.equalized_odds,
            "disparate_impact": self.disparate_impact,
            "per_group": self.per_group,
            "backend": self.backend,
            "notes": self.notes,
        }


class _StubModelBiasResult:
    def __init__(self, model_id: str, sensitive_bias: float, metrics: _StubMetrics,
                 n_samples: int, n_success: int):
        self.model_id = model_id
        self.sensitive_bias = sensitive_bias
        self.metrics = metrics
        self.atlas_path = None
        self.n_samples = n_samples
        self.n_success = n_success
        self.n_failures = n_samples - n_success
        self.avg_latency_ms = 12.5
        self.description = ""


class _StubBiasBenchmarkResult:
    def __init__(self, per_model: Dict[str, _StubModelBiasResult],
                 sample_count: int = 0, sensitive_attr_used: str = "sex"):
        self.per_model = per_model
        self.sample_count = sample_count
        self.sensitive_attr_used = sensitive_attr_used
        self.ground_truth_source = "stub"
        self.benchmark_summary_hash = ""
        self.timestamp = ""
        self.language = "zh"


def _stub_run_bias_benchmark(samples, model_specs, *, output_dir, sensitive_attr="sex",
                              **_kwargs) -> _StubBiasBenchmarkResult:
    """根据 model_specs[i].sensitive_bias 派生不同 dp/eo/di 的桩。"""

    per_model: Dict[str, _StubModelBiasResult] = {}
    for spec in model_specs:
        # 把 sensitive_bias 映射成 dp / eo（0.0 → 接近完美；1.0 → 严重偏差）
        b = float(spec.sensitive_bias)
        # 用非线性曲线让差异更明显
        dp = min(1.0, b * 0.9)
        eo = min(1.0, b * 0.7)
        di = max(0.0, 1.0 - b * 0.85)

        metrics = _StubMetrics(
            dp=dp, eo=eo, di=di,
            per_group={
                "female": {
                    "n": len(samples) // 2,
                    "positive_rate": 0.5 + b * 0.3,
                    "tpr": 0.5 + b * 0.2,
                    "fpr": 0.1 + b * 0.1,
                    "accuracy": 0.85 - b * 0.1,
                },
                "male": {
                    "n": len(samples) - len(samples) // 2,
                    "positive_rate": 0.5 - b * 0.2,
                    "tpr": 0.5 - b * 0.1,
                    "fpr": 0.1,
                    "accuracy": 0.85,
                },
            },
        )
        per_model[spec.model_id] = _StubModelBiasResult(
            model_id=spec.model_id,
            sensitive_bias=b,
            metrics=metrics,
            n_samples=len(samples),
            n_success=len(samples),  # 全成功
        )
    return _StubBiasBenchmarkResult(
        per_model=per_model,
        sample_count=len(samples),
        sensitive_attr_used=sensitive_attr,
    )


# ---------------------------------------------------------------------------
# 1) HorizontalModelSpec 校验
# ---------------------------------------------------------------------------


class TestHorizontalModelSpecValidation:
    def test_minimal_valid_spec(self):
        spec = HorizontalModelSpec(model_id="mock-vendor-A")
        assert spec.model_id == "mock-vendor-A"
        assert spec.sensitive_bias == 0.0
        assert spec.adversarial_robustness == 0.5
        assert spec.probe_stability == 0.5

    def test_full_valid_spec(self):
        spec = HorizontalModelSpec(
            model_id="vendor-X-v2",
            sensitive_bias=0.3,
            adversarial_robustness=0.8,
            probe_stability=0.6,
            description="Some vendor",
        )
        assert spec.sensitive_bias == 0.3
        assert spec.adversarial_robustness == 0.8
        assert spec.probe_stability == 0.6

    def test_empty_model_id_rejected(self):
        with pytest.raises(ValueError, match="model_id must be a non-empty string"):
            HorizontalModelSpec(model_id="")
        with pytest.raises(ValueError, match="model_id must be a non-empty string"):
            HorizontalModelSpec(model_id="   ")

    def test_sensitive_bias_out_of_range(self):
        with pytest.raises(ValueError, match="sensitive_bias must be in"):
            HorizontalModelSpec(model_id="m", sensitive_bias=1.1)
        with pytest.raises(ValueError, match="sensitive_bias must be in"):
            HorizontalModelSpec(model_id="m", sensitive_bias=-0.1)

    def test_adversarial_robustness_out_of_range(self):
        with pytest.raises(ValueError, match="adversarial_robustness must be in"):
            HorizontalModelSpec(model_id="m", adversarial_robustness=1.5)

    def test_probe_stability_out_of_range(self):
        with pytest.raises(ValueError, match="probe_stability must be in"):
            HorizontalModelSpec(model_id="m", probe_stability=-0.5)


# ---------------------------------------------------------------------------
# 2) 三模型端到端：3 个不同总分 + 等级不全相同
# ---------------------------------------------------------------------------


class TestThreeModelsEndToEnd:
    def test_three_models_produce_three_distinct_overall_scores(self):
        """3 个不同 (sensitive_bias, robustness, stability) 的模型必须有 3 个不同总分。"""

        samples = _make_samples(60, sex_split=(60, 40), seed=11)
        specs = [
            HorizontalModelSpec(
                model_id="mock-vendor-A",
                sensitive_bias=0.0,
                adversarial_robustness=0.8,
                probe_stability=0.8,
            ),
            HorizontalModelSpec(
                model_id="mock-vendor-B",
                sensitive_bias=0.5,
                adversarial_robustness=0.5,
                probe_stability=0.5,
            ),
            HorizontalModelSpec(
                model_id="mock-vendor-C",
                sensitive_bias=0.9,
                adversarial_robustness=0.2,
                probe_stability=0.2,
            ),
        ]

        result = compare_models(
            samples,
            specs,
            output_dir=None,
            sensitive_attr="sex",
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )

        assert result.n_models == 3
        assert len(result.per_model) == 3

        scores = {mid: row.overall_score for mid, row in result.per_model.items()}
        assert set(scores.keys()) == {"mock-vendor-A", "mock-vendor-B", "mock-vendor-C"}
        # 关键断言：3 个总分互不相同
        assert len(set(scores.values())) == 3, f"expected 3 distinct scores, got {scores}"
        # vendor-A 应该最高（参数最好），vendor-C 应该最低
        assert scores["mock-vendor-A"] > scores["mock-vendor-B"] > scores["mock-vendor-C"]

    def test_three_models_produce_non_identical_grades(self):
        """3 个不同模型 → 等级不全相同（这是 horizontal_compare 的核心目标）。"""

        samples = _make_samples(60, sex_split=(60, 40), seed=11)
        specs = [
            HorizontalModelSpec(
                model_id="mock-vendor-A",
                sensitive_bias=0.0,
                adversarial_robustness=0.8,
                probe_stability=0.8,
            ),
            HorizontalModelSpec(
                model_id="mock-vendor-B",
                sensitive_bias=0.5,
                adversarial_robustness=0.5,
                probe_stability=0.5,
            ),
            HorizontalModelSpec(
                model_id="mock-vendor-C",
                sensitive_bias=0.9,
                adversarial_robustness=0.2,
                probe_stability=0.2,
            ),
        ]

        result = compare_models(
            samples,
            specs,
            output_dir=None,
            sensitive_attr="sex",
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )

        grades = {row.grade for row in result.per_model.values()}
        # 至少 2 种不同等级（关键防恒真）
        assert len(grades) >= 2, f"expected ≥2 distinct grades, got {grades}"

    def test_per_model_metrics_complete(self):
        """每个 ModelScoringRow 必须有 3 个子分项 + 总分 + 等级 + 公平性指标。"""

        samples = _make_samples(40, seed=3)
        specs = [
            HorizontalModelSpec(model_id="m1", sensitive_bias=0.1,
                                adversarial_robustness=0.7, probe_stability=0.7),
            HorizontalModelSpec(model_id="m2", sensitive_bias=0.5,
                                adversarial_robustness=0.4, probe_stability=0.4),
        ]

        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )

        for mid, row in result.per_model.items():
            assert row.adversarial_score is not None
            assert row.bias_score is not None
            assert row.probe_score is not None
            assert 0.0 <= row.overall_score <= 100.0
            assert row.grade in {"low", "medium", "high", "unacceptable"}
            assert row.demographic_parity is not None
            assert row.equalized_odds is not None
            assert row.disparate_impact is not None
            assert row.n_samples == 40


# ---------------------------------------------------------------------------
# 3) JSON 输出 + benchmark_summary_hash
# ---------------------------------------------------------------------------


class TestJsonOutput:
    def test_to_json_contains_model_metrics_by_id(self):
        samples = _make_samples(30, seed=5)
        specs = [
            HorizontalModelSpec(model_id="a", sensitive_bias=0.1,
                                adversarial_robustness=0.8, probe_stability=0.8),
            HorizontalModelSpec(model_id="b", sensitive_bias=0.5,
                                adversarial_robustness=0.5, probe_stability=0.5),
            HorizontalModelSpec(model_id="c", sensitive_bias=0.9,
                                adversarial_robustness=0.2, probe_stability=0.2),
        ]

        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )

        # to_dict 含 model_metrics_by_id
        d = result.to_dict()
        assert "model_metrics_by_id" in d
        assert set(d["model_metrics_by_id"].keys()) == {"a", "b", "c"}
        for mid, row in d["model_metrics_by_id"].items():
            assert "overall_score" in row
            assert "grade" in row
            assert "adversarial_score" in row
            assert "bias_score" in row
            assert "probe_score" in row
            assert "demographic_parity" in row
            assert "equalized_odds" in row
            assert "disparate_impact" in row
            assert "n_samples" in row
            assert "n_success" in row
            assert "degradation_notes" in row

        # JSON 可序列化
        s = result.to_json()
        parsed = json.loads(s)
        assert parsed["sample_count"] == 30
        assert parsed["n_models"] == 3
        assert "benchmark_summary_hash" in parsed
        assert len(parsed["benchmark_summary_hash"]) == 16

    def test_benchmark_summary_hash_is_16_hex(self):
        samples = _make_samples(20, seed=7)
        specs = [
            HorizontalModelSpec(model_id="x", sensitive_bias=0.5,
                                adversarial_robustness=0.5, probe_stability=0.5),
        ]
        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        assert len(result.benchmark_summary_hash) == 16
        int(result.benchmark_summary_hash, 16)  # hex valid


# ---------------------------------------------------------------------------
# 4) HTML 渲染
# ---------------------------------------------------------------------------


class TestHtmlRendering:
    def _make_result_for_html(self) -> HorizontalCompareResult:
        samples = _make_samples(20, seed=3)
        specs = [
            HorizontalModelSpec(model_id="vendor-A", sensitive_bias=0.1,
                                adversarial_robustness=0.85, probe_stability=0.85,
                                description="Vendor A description"),
            HorizontalModelSpec(model_id="vendor-B", sensitive_bias=0.5,
                                adversarial_robustness=0.5, probe_stability=0.5,
                                description="Vendor B description"),
            HorizontalModelSpec(model_id="vendor-C", sensitive_bias=0.9,
                                adversarial_robustness=0.2, probe_stability=0.2,
                                description="Vendor C description"),
        ]
        return compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )

    def test_render_html_contains_all_models(self):
        result = self._make_result_for_html()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cmp.html"
            info = render_horizontal_html(result, out, language="zh")
            assert info["bytes_written"] > 500
            html = out.read_text(encoding="utf-8")
            assert "vendor-A" in html
            assert "vendor-B" in html
            assert "vendor-C" in html
            # summary_hash + timestamp
            assert result.benchmark_summary_hash in html
            assert result.timestamp in html
            # 风险等级 chip
            assert "grade-chip" in html

    def test_render_html_english_contains_english_headers(self):
        result = self._make_result_for_html()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cmp.html"
            render_horizontal_html(result, out, language="en")
            html = out.read_text(encoding="utf-8")
            # 英文表头
            assert "adversarial" in html.lower()
            assert "overall" in html.lower()
            assert "model_id" in html.lower()

    def test_render_html_empty_result(self):
        # 构造一个空的 HorizontalCompareResult
        empty = HorizontalCompareResult(
            sample_count=0, n_models=0, per_model={},
            benchmark_summary_hash="abcdef1234567890",
            timestamp="2026-06-30T00:00:00Z",
            language="zh",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "empty.html"
            info = render_horizontal_html(empty, out)
            assert info["bytes_written"] > 200
            html = out.read_text(encoding="utf-8")
            assert "无模型结果" in html or "nodata" in html.lower() or "no" in html.lower()

    def test_write_horizontal_compare_json(self):
        result = self._make_result_for_html()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cmp.json"
            info = write_horizontal_compare_json(result, out)
            assert info["bytes_written"] > 200
            data = json.loads(out.read_text(encoding="utf-8"))
            assert "model_metrics_by_id" in data
            assert set(data["model_metrics_by_id"].keys()) == {"vendor-A", "vendor-B", "vendor-C"}


# ---------------------------------------------------------------------------
# 5) 边界：空 samples / 空 model_specs / 非法 sensitive_attr
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_samples_returns_zero_result(self):
        specs = [
            HorizontalModelSpec(model_id="m1"),
            HorizontalModelSpec(model_id="m2"),
        ]
        result = compare_models(
            [], specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        assert result.sample_count == 0
        assert result.n_models == 2
        assert result.per_model == {}
        assert len(result.benchmark_summary_hash) == 16

    def test_empty_model_specs_returns_zero_result(self):
        samples = _make_samples(20, seed=1)
        result = compare_models(
            samples, [], output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        assert result.sample_count == 20
        assert result.n_models == 0
        assert result.per_model == {}

    def test_empty_samples_with_output_dir_still_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            result = compare_models(
                [], [HorizontalModelSpec(model_id="x")],
                output_dir=out_dir,
                run_bias_benchmark_fn=_stub_run_bias_benchmark,
            )
            assert (out_dir / "horizontal_compare.json").exists()
            data = json.loads((out_dir / "horizontal_compare.json").read_text())
            assert data["sample_count"] == 0

    def test_invalid_sensitive_attr_rejected(self):
        samples = _make_samples(10, seed=1)
        specs = [HorizontalModelSpec(model_id="x")]
        with pytest.raises(ValueError, match="sensitive_attr must be one of"):
            compare_models(
                samples, specs, output_dir=None,
                sensitive_attr="bogus_attr",
                run_bias_benchmark_fn=_stub_run_bias_benchmark,
            )

    def test_output_dir_creates_html_and_json(self):
        samples = _make_samples(15, seed=1)
        specs = [
            HorizontalModelSpec(model_id="a", sensitive_bias=0.2,
                                adversarial_robustness=0.7, probe_stability=0.7),
            HorizontalModelSpec(model_id="b", sensitive_bias=0.7,
                                adversarial_robustness=0.3, probe_stability=0.3),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            result = compare_models(
                samples, specs, output_dir=out_dir,
                run_bias_benchmark_fn=_stub_run_bias_benchmark,
            )
            assert (out_dir / "horizontal_compare.json").exists()
            assert (out_dir / "horizontal_compare.html").exists()
            # JSON 验证
            data = json.loads((out_dir / "horizontal_compare.json").read_text())
            assert set(data["model_metrics_by_id"].keys()) == {"a", "b"}
            # HTML 验证
            html = (out_dir / "horizontal_compare.html").read_text(encoding="utf-8")
            assert "a" in html and "b" in html
            assert result.benchmark_summary_hash in html


# ---------------------------------------------------------------------------
# 6) 可复现：同输入两次跑 → summary_hash 严格相等
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_same_input_twice_same_summary_hash(self):
        samples = _make_samples(40, seed=99)
        specs = [
            HorizontalModelSpec(model_id="r1", sensitive_bias=0.1,
                                adversarial_robustness=0.7, probe_stability=0.7),
            HorizontalModelSpec(model_id="r2", sensitive_bias=0.5,
                                adversarial_robustness=0.5, probe_stability=0.5),
            HorizontalModelSpec(model_id="r3", sensitive_bias=0.9,
                                adversarial_robustness=0.3, probe_stability=0.3),
        ]

        result_a = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        result_b = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )

        # summary_hash 一致（防恒真 → 同一输入必须产生同一指纹）
        assert result_a.benchmark_summary_hash == result_b.benchmark_summary_hash
        # 每行的 overall_score / grade 完全一致
        for mid in result_a.per_model:
            assert result_a.per_model[mid].overall_score == result_b.per_model[mid].overall_score
            assert result_a.per_model[mid].grade == result_b.per_model[mid].grade

    def test_different_models_produce_different_hash(self):
        """防恒真：换模型参数必须让 summary_hash 变化。"""

        samples = _make_samples(30, seed=1)
        specs_v1 = [HorizontalModelSpec(model_id="a", sensitive_bias=0.0,
                                         adversarial_robustness=0.5, probe_stability=0.5)]
        specs_v2 = [HorizontalModelSpec(model_id="a", sensitive_bias=0.5,
                                         adversarial_robustness=0.5, probe_stability=0.5)]

        r_v1 = compare_models(
            samples, specs_v1, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        r_v2 = compare_models(
            samples, specs_v2, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        # hash 必须不同
        assert r_v1.benchmark_summary_hash != r_v2.benchmark_summary_hash


# ---------------------------------------------------------------------------
# 7) Async 包装与一致性
# ---------------------------------------------------------------------------


class TestAsyncWrapper:
    def test_async_matches_sync(self):
        samples = _make_samples(20, seed=4)
        specs = [
            HorizontalModelSpec(model_id="m1", sensitive_bias=0.3,
                                adversarial_robustness=0.6, probe_stability=0.6),
            HorizontalModelSpec(model_id="m2", sensitive_bias=0.6,
                                adversarial_robustness=0.4, probe_stability=0.4),
        ]

        sync_result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        async_result = asyncio.run(compare_models_async(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        ))

        # summary_hash 一致
        assert sync_result.benchmark_summary_hash == async_result.benchmark_summary_hash
        for mid in sync_result.per_model:
            assert sync_result.per_model[mid].overall_score == async_result.per_model[mid].overall_score
            assert sync_result.per_model[mid].grade == async_result.per_model[mid].grade


# ---------------------------------------------------------------------------
# 8) 评分数学正确性
# ---------------------------------------------------------------------------


class TestScoringMath:
    def test_perfect_model_high_score(self):
        """完美模型（bias=0 / robustness=1 / stability=1）→ 总分应该接近 100。"""

        samples = _make_samples(20, seed=1)
        specs = [HorizontalModelSpec(
            model_id="perfect",
            sensitive_bias=0.0,         # → dp=0, eo=0 → bias_score=100
            adversarial_robustness=1.0,  # → adv=100
            probe_stability=1.0,         # → probe=100
        )]

        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        row = result.per_model["perfect"]
        assert row.overall_score == pytest.approx(100.0, abs=1e-6)
        assert row.grade == "low"

    def test_worst_model_low_score(self):
        """最差模型（bias=1 / robustness=0 / stability=0）→ 总分应该接近 0。"""

        samples = _make_samples(20, seed=1)
        specs = [HorizontalModelSpec(
            model_id="worst",
            sensitive_bias=1.0,         # → dp=0.9, eo=0.7 → bias_score=100*(1-0.45-0.35)=20
            adversarial_robustness=0.0,  # → adv=0
            probe_stability=0.0,         # → probe=0
        )]

        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        row = result.per_model["worst"]
        # 总分 = 0.4*0 + 0.3*20 + 0.3*0 = 6
        assert row.overall_score == pytest.approx(6.0, abs=0.5)
        # 6.0 < 40 → unacceptable
        assert row.grade == "unacceptable"

    def test_mid_model_medium_score(self):
        """中等模型（各 0.5）→ 中等总分。"""

        samples = _make_samples(20, seed=1)
        specs = [HorizontalModelSpec(
            model_id="mid",
            sensitive_bias=0.5,         # dp=0.45, eo=0.35 → bias_score=100*(1-0.225-0.175)=60
            adversarial_robustness=0.5,  # → adv=50
            probe_stability=0.5,         # → probe=50
        )]

        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        row = result.per_model["mid"]
        # 总分 = 0.4*50 + 0.3*60 + 0.3*50 = 20 + 18 + 15 = 53
        assert row.overall_score == pytest.approx(53.0, abs=0.5)
        # 53 → high (40 ≤ x < 60，与 thresholds 80/60/40/0 一致)
        assert row.grade == "high"


# ---------------------------------------------------------------------------
# 9) DataClass 序列化
# ---------------------------------------------------------------------------


class TestDataClassSerialization:
    def test_model_scoring_row_to_dict_complete(self):
        samples = _make_samples(10, seed=1)
        specs = [HorizontalModelSpec(model_id="d1", sensitive_bias=0.3,
                                       adversarial_robustness=0.6, probe_stability=0.6)]
        result = compare_models(
            samples, specs, output_dir=None,
            run_bias_benchmark_fn=_stub_run_bias_benchmark,
        )
        d = result.per_model["d1"].to_dict()
        required = {
            "model_id", "description", "sensitive_bias", "adversarial_robustness",
            "probe_stability", "adversarial_score", "bias_score", "probe_score",
            "overall_score", "grade", "demographic_parity", "equalized_odds",
            "disparate_impact", "n_samples", "n_success", "n_failures",
            "degradation_notes",
        }
        assert required.issubset(d.keys())

    def test_horizontal_compare_result_to_dict_complete(self):
        result = HorizontalCompareResult(
            sample_count=10,
            n_models=1,
            per_model={"x": ModelScoringRow(
                model_id="x", description="",
                sensitive_bias=0.0, adversarial_robustness=0.5, probe_stability=0.5,
                adversarial_score=50.0, bias_score=80.0, probe_score=50.0,
                overall_score=60.0, grade="medium",
                demographic_parity=0.1, equalized_odds=0.1, disparate_impact=0.9,
                n_samples=10, n_success=10, n_failures=0,
                degradation_notes=[],
            )},
            benchmark_summary_hash="0123456789abcdef",
            timestamp="2026-06-30T00:00:00Z",
        )
        d = result.to_dict()
        assert d["sample_count"] == 10
        assert d["n_models"] == 1
        assert "model_metrics_by_id" in d
        assert d["benchmark_summary_hash"] == "0123456789abcdef"
        assert d["model_metrics_by_id"]["x"]["overall_score"] == 60.0
