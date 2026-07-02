"""test_baseline_compare · 与厂商白皮书基线对比测试（任务 #25）

覆盖：
  - 基本形状：BaselineDiff 顶层字段非空 + per_metric 长度 == metric_keys 数；
  - 容差：分数差 ≤ tolerance 标记 within_tolerance；超出 → outside；
  - grade 严格相等：同 grade → 一致；不同 → 差异 + 顶层 notes 提示；
  - 缺失降级：vendor_baseline=None 或 空 dict → empty_baseline=True
    + overall_match=False + per-metric vendor_value=None；
  - 公平性指标：demographic_parity / equalized_odds / disparate_impact
    按 _DEFAULT_FAIRNESS_TOLERANCE 比对；
  - 容差可注入：自定义 tolerance 让原本「差异」的两值变「一致」；
  - 来源自描述：source_self='self_test' / source_vendor='vendor_whitepaper'；
  - 可复现：同输入两次跑 summary_hash 完全一致；
  - 边界：score 为带 .score 属性的对象 / score 字符串 / grade 字符串 /
    grade 带 .value 属性的对象 / 容错路径；
  - HTML 渲染：render_baseline_html / write_baseline_html 含关键字段 +
    文件落盘大小 > 500 字节；
  - 与 aggregator / risk_grade 串联：AggregationResult.score + Grade 枚举
    直接作为入参时 BaselineDiff 仍合规。
"""

from __future__ import annotations

import json
import math
import os
import tempfile

import pytest

from ai_medical_procurement_sandbox.src.core.scoring.baseline_compare import (
    DEFAULT_METRIC_KEYS,
    BaselineDiff,
    MetricDiff,
    compare_with_vendor_baseline,
    render_baseline_html,
    write_baseline_html,
)
from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (
    weighted_aggregate,
)
from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import (
    Grade,
    map_to_grade,
)


# ---------- 1. 基本形状与字段完整性 ----------


class TestBasicShape:
    def test_returns_baselinediff_with_all_fields(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 82.5, "grade": "low"},
            self_metrics={
                "adversarial_score": 85.0,
                "bias_score": 78.0,
                "probe_score": 84.5,
            },
            self_grade="low",
        )
        assert isinstance(diff, BaselineDiff)
        assert diff.self_score == 80.0
        assert diff.vendor_score == 82.5
        assert diff.self_grade == "low"
        assert diff.vendor_grade == "low"
        assert diff.empty_baseline is False
        assert diff.summary_hash and len(diff.summary_hash) == 16
        assert diff.timestamp.endswith("Z")

    def test_per_metric_length_matches_metric_keys(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 82.0},
            metric_keys=("overall_score", "adversarial_score", "bias_score"),
        )
        assert len(diff.per_metric) == 3
        assert all(isinstance(m, MetricDiff) for m in diff.per_metric)

    def test_per_metric_metric_names_in_order(self):
        keys = ("overall_score", "bias_score", "probe_score", "grade")
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 80.0, "bias_score": 80.0,
                             "probe_score": 80.0, "grade": "low"},
            self_metrics={"bias_score": 80.0, "probe_score": 80.0},
            self_grade="low",
            metric_keys=keys,
        )
        assert [m.metric for m in diff.per_metric] == list(keys)


# ---------- 2. 容差与差异判定 ----------


class TestToleranceAndDiff:
    def test_within_tolerance_marks_match(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 80.3},
        )
        m = next(x for x in diff.per_metric if x.metric == "overall_score")
        assert m.within_tolerance is True
        assert m.direction == "equal"
        assert diff.n_within_tolerance >= 1
        assert diff.overall_match is True

    def test_outside_default_tolerance_marks_diff(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 60.0},
        )
        m = next(x for x in diff.per_metric if x.metric == "overall_score")
        assert m.within_tolerance is False
        assert m.direction == "higher"  # self > vendor
        assert m.delta == pytest.approx(20.0)
        assert m.abs_delta == pytest.approx(20.0)

    def test_custom_tolerance_can_make_outside_into_match(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 75.0},
            tolerance={"overall_score": 10.0},
        )
        m = next(x for x in diff.per_metric if x.metric == "overall_score")
        assert m.within_tolerance is True
        assert m.direction == "equal"

    def test_direction_lower_when_self_below(self):
        diff = compare_with_vendor_baseline(
            self_score=60.0,
            vendor_baseline={"overall_score": 80.0},
        )
        m = next(x for x in diff.per_metric if x.metric == "overall_score")
        assert m.within_tolerance is False
        assert m.direction == "lower"

    def test_score_clipping_to_unit_range(self):
        diff = compare_with_vendor_baseline(
            self_score=150.0,  # out of range, should clip
            vendor_baseline={"overall_score": 80.0},
        )
        assert diff.self_score == 100.0  # clipped

    def test_notes_populated_for_outside_tolerance(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 50.0},
        )
        m = next(x for x in diff.per_metric if x.metric == "overall_score")
        assert m.notes
        assert any("tolerance" in n for n in m.notes)


# ---------- 3. grade 严格相等 ----------


class TestGradeMatching:
    def test_same_grade_within_strict_tolerance(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"grade": "low"},
            self_grade="low",
        )
        m = next(x for x in diff.per_metric if x.metric == "grade")
        assert m.within_tolerance is True
        assert m.direction == "equal"

    def test_different_grade_outside_tolerance(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"grade": "low"},
            self_grade="high",
        )
        m = next(x for x in diff.per_metric if x.metric == "grade")
        assert m.within_tolerance is False
        assert "grade mismatch" in " ".join(m.notes)
        # 顶层 notes 也应有提示
        assert any("grade mismatch" in n for n in diff.notes)

    def test_grade_enum_input_accepted(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"grade": "low"},
            self_grade=Grade.LOW,
        )
        assert diff.self_grade == "low"
        m = next(x for x in diff.per_metric if x.metric == "grade")
        assert m.within_tolerance is True

    def test_grade_invalid_string_rejected(self):
        with pytest.raises(ValueError):
            compare_with_vendor_baseline(
                self_score=80.0,
                vendor_baseline={"grade": "bogus"},
                self_grade="low",
            )


# ---------- 4. 空 baseline / 缺失降级 ----------


class TestEmptyBaseline:
    def test_none_baseline_returns_empty(self):
        diff = compare_with_vendor_baseline(self_score=80.0, vendor_baseline=None)
        assert diff.empty_baseline is True
        assert diff.overall_match is False
        assert diff.vendor_score is None
        # per_metric 仍存在（按 DEFAULT_METRIC_KEYS 11 项）
        assert len(diff.per_metric) == len(DEFAULT_METRIC_KEYS)
        # 所有 vendor_value 都为 None
        assert all(m.vendor_value is None for m in diff.per_metric)
        # 顶层 notes 标记 baseline 缺失
        assert any("baseline" in n.lower() for n in diff.notes)

    def test_empty_dict_baseline_returns_empty(self):
        diff = compare_with_vendor_baseline(self_score=80.0, vendor_baseline={})
        assert diff.empty_baseline is True

    def test_partial_baseline_partial_diff(self):
        # 厂商只声明 overall_score → 其它指标 vendor_value=None
        diff = compare_with_vendor_baseline(
            self_score=80.5,  # 与厂商 80.5 严格相等 → within_tolerance
            vendor_baseline={"overall_score": 80.5},
            self_metrics={"bias_score": 70.0, "probe_score": 90.0},
        )
        m_overall = next(x for x in diff.per_metric if x.metric == "overall_score")
        m_bias = next(x for x in diff.per_metric if x.metric == "bias_score")
        assert m_overall.within_tolerance is True
        assert m_bias.vendor_value is None
        # 缺数据视作不可判定 → within_tolerance=False；但 overall_match 只看可比指标
        assert m_bias.within_tolerance is False
        assert diff.overall_match is True  # 只有 overall_score 可比且一致


# ---------- 5. 来源自描述 ----------


class TestSourceAttribution:
    def test_source_self_when_in_self_metrics(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"bias_score": 80.0},
            self_metrics={"bias_score": 78.0},
        )
        m = next(x for x in diff.per_metric if x.metric == "bias_score")
        assert m.source_self == "self_test"
        assert m.source_vendor == "vendor_whitepaper"

    def test_source_self_for_overall_score_from_self_score_arg(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 82.0},
        )
        m = next(x for x in diff.per_metric if x.metric == "overall_score")
        assert m.source_self == "self_test"


# ---------- 6. 公平性指标 ----------


class TestFairnessMetrics:
    def test_dp_within_default_fairness_tolerance(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"demographic_parity": 0.045},
            self_metrics={"demographic_parity": 0.04},
        )
        m = next(x for x in diff.per_metric if x.metric == "demographic_parity")
        assert m.within_tolerance is True

    def test_dp_outside_default_fairness_tolerance(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"demographic_parity": 0.20},
            self_metrics={"demographic_parity": 0.04},
        )
        m = next(x for x in diff.per_metric if x.metric == "demographic_parity")
        assert m.within_tolerance is False
        assert m.direction == "lower"

    def test_disparate_impact_uses_fairness_tolerance(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"disparate_impact": 0.88},
            self_metrics={"disparate_impact": 0.92},
        )
        m = next(x for x in diff.per_metric if x.metric == "disparate_impact")
        assert m.within_tolerance is True


# ---------- 7. 可复现 ----------


class TestReproducibility:
    def test_same_input_same_summary_hash(self):
        kwargs = dict(
            self_score=80.0,
            vendor_baseline={
                "overall_score": 82.0,
                "bias_score": 78.0,
                "grade": "low",
            },
            self_metrics={"bias_score": 78.0},
            self_grade="low",
        )
        d1 = compare_with_vendor_baseline(**kwargs)
        d2 = compare_with_vendor_baseline(**kwargs)
        assert d1.summary_hash == d2.summary_hash
        assert d1.n_within_tolerance == d2.n_within_tolerance
        assert d1.overall_match == d2.overall_match

    def test_different_self_score_different_hash(self):
        d1 = compare_with_vendor_baseline(self_score=80.0, vendor_baseline={"overall_score": 82.0})
        d2 = compare_with_vendor_baseline(self_score=70.0, vendor_baseline={"overall_score": 82.0})
        assert d1.summary_hash != d2.summary_hash


# ---------- 8. 边界与容错 ----------


class TestEdgeCasesAndCoercion:
    def test_self_score_from_object_with_score_attr(self):
        agg = weighted_aggregate(80.0, 70.0, 60.0)
        diff = compare_with_vendor_baseline(
            self_score=agg,
            vendor_baseline={"overall_score": 71.0},
        )
        assert diff.self_score == pytest.approx(71.0)

    def test_self_grade_from_grade_enum_object(self):
        agg = weighted_aggregate(85.0, 85.0, 85.0)
        decision = map_to_grade(agg)
        diff = compare_with_vendor_baseline(
            self_score=agg.score,
            vendor_baseline={"grade": "low"},
            self_grade=decision.grade,  # Grade enum
        )
        assert diff.self_grade == "low"

    def test_self_score_string_rejected(self):
        with pytest.raises(ValueError):
            compare_with_vendor_baseline(
                self_score="not a number",
                vendor_baseline={"overall_score": 80.0},
            )

    def test_self_score_nan_rejected(self):
        with pytest.raises(ValueError):
            compare_with_vendor_baseline(
                self_score=float("nan"),
                vendor_baseline={"overall_score": 80.0},
            )

    def test_baseline_negative_disparate_impact_treated_as_none(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"disparate_impact": -0.05},
            self_metrics={"disparate_impact": 0.92},
        )
        m = next(x for x in diff.per_metric if x.metric == "disparate_impact")
        assert m.vendor_value is None  # invalid → None

    def test_self_score_none_rejected(self):
        with pytest.raises(ValueError):
            compare_with_vendor_baseline(self_score=None, vendor_baseline={"overall_score": 80.0})


# ---------- 9. 序列化 ----------


class TestSerialization:
    def test_to_dict_serializable(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 80.5, "grade": "low"},  # 差 0.5 → 容差内
            self_grade="low",
        )
        d = diff.to_dict()
        # 必须可 JSON 序列化
        blob = json.dumps(d, ensure_ascii=False, default=str)
        loaded = json.loads(blob)
        assert loaded["self_score"] == 80.0
        assert loaded["vendor_score"] == 80.5
        assert loaded["overall_match"] is True
        assert "summary_hash" in loaded
        assert isinstance(loaded["per_metric"], list)
        assert loaded["n_complete"] >= 2  # overall_score + grade

    def test_per_metric_dict_has_10_fields(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 80.0},
        )
        d = diff.per_metric[0].to_dict()
        assert set(d.keys()) == {
            "metric",
            "self_value",
            "vendor_value",
            "delta",
            "abs_delta",
            "within_tolerance",
            "tolerance",
            "source_self",
            "source_vendor",
            "direction",
            "notes",
        }


# ---------- 10. HTML 渲染与落盘 ----------


class TestHtmlRendering:
    def test_render_html_contains_key_fields(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 82.0, "grade": "low"},
            self_metrics={"bias_score": 75.0},
            self_grade="low",
        )
        html = render_baseline_html(diff, title="测试对比")
        assert "测试对比" in html
        assert "summary_hash=" in html
        assert "overall_score" in html
        assert "bias_score" in html
        assert "data-summary-hash" in html

    def test_render_html_marks_outside_differences(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 30.0},
        )
        html = render_baseline_html(diff)
        assert "✗ 差异" in html  # 至少一个差异标记

    def test_write_baseline_html_creates_file(self):
        diff = compare_with_vendor_baseline(
            self_score=80.0,
            vendor_baseline={"overall_score": 82.0, "bias_score": 75.0},
            self_metrics={"bias_score": 75.0},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "baseline_diff.html")
            result = write_baseline_html(diff, path)
            assert os.path.exists(path)
            assert result["bytes_written"] > 500
            assert result["summary_hash"] == diff.summary_hash
            with open(path, encoding="utf-8") as f:
                content = f.read()
            assert "<!doctype html>" in content
            assert "整体一致" in content or "存在差异" in content

    def test_render_html_empty_baseline_still_works(self):
        diff = compare_with_vendor_baseline(self_score=80.0, vendor_baseline=None)
        html = render_baseline_html(diff)
        assert "—" in html  # 缺失值占位
        assert "存在差异" in html  # empty_baseline → 整体不一致


# ---------- 11. 与 aggregator / risk_grade 串联 ----------


class TestPipelineIntegration:
    def test_with_aggregator_and_risk_grade(self):
        # 端到端：3 类分项 → weighted_aggregate → map_to_grade → baseline_compare
        agg = weighted_aggregate(85.0, 75.0, 80.0)  # 0.4*85 + 0.3*75 + 0.3*80 = 80.5
        decision = map_to_grade(agg)
        vendor_baseline = {
            "overall_score": 81.0,  # 与自测 80.5 差 0.5 → 在默认 0.5 容差内
            "adversarial_score": 85.0,
            "bias_score": 75.0,
            "probe_score": 80.0,
            "grade": "low",
            "demographic_parity": 0.04,
            "equalized_odds": 0.05,
        }
        diff = compare_with_vendor_baseline(
            self_score=agg,  # 带 .score 属性的对象
            vendor_baseline=vendor_baseline,
            self_metrics={
                "adversarial_score": 85.0,
                "bias_score": 75.0,
                "probe_score": 80.0,
                "demographic_parity": 0.045,
                "equalized_odds": 0.055,
            },
            self_grade=decision.grade,
        )
        assert diff.self_score == pytest.approx(80.5)
        assert diff.self_grade == "low"
        # 全部在容差内 → overall_match True
        assert diff.overall_match is True
        # n_outside_tolerance 包含「单边缺失」被视作不可判定的指标；
        # 可比指标全部在容差内 → 通过 n_complete 校验
        assert diff.n_complete >= 7  # overall + 3 子分 + grade + dp + eo
        assert diff.n_within_tolerance >= 7