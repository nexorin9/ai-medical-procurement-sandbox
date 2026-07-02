"""bias · 切片 / 公平性指标 / HTML 图谱单测

覆盖范围（≥5 用例）：
  1. slice_by_sensitive_attr — 4 个 case: 基本切片 / 缺失值归 __missing__ /
     数值与字符串混用 / 空输入
  2. compute_fairness_metrics — 三档公平性指标数值正确性
     （完美预测 → dp=0 / eo=0 / di=1.0；倾斜数据 → 指标 > 0）
  3. render_bias_atlas — 输出包含关键分项（标题 / 柱状图 / 表格 /
     fairness 卡片 / 审计 hash / timestamp）
  4. render_bias_atlas — English locale 仍生成合法 HTML
  5. render_bias_atlas — 空 per_group 走 no_data 降级
  6. metrics_to_atlas_dict — FairnessMetrics 实例 / dict 兼容

按既有风格以纯 pytest 编写；统计断言沿用 NumPy 实现，避免依赖
fairlearn 在沙盒环境的可用性。
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from typing import List

import numpy as np
import pytest


# 项目相对路径处理（与既有测试一致）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ai_medical_procurement_sandbox.src.core.bias import (  # noqa: E402
    MISSING_GROUP,
    slice_by_sensitive_attr,
    compute_fairness_metrics,
)
from ai_medical_procurement_sandbox.src.core.bias.fairlearn_wrapper import (  # noqa: E402
    FairnessMetrics,
)
from ai_medical_procurement_sandbox.src.core.bias.visualizer import (  # noqa: E402
    render_bias_atlas,
    metrics_to_atlas_dict,
)


# ---------------------------------------------------------------------------
# 切片器
# ---------------------------------------------------------------------------


class TestSliceBySensitiveAttr:
    def test_basic_string_grouping(self) -> None:
        groups = slice_by_sensitive_attr(["m", "f", "m", "f", "o"])
        assert set(groups.keys()) == {"m", "f", "o"}
        assert groups["m"] == [0, 2]
        assert groups["f"] == [1, 3]
        assert groups["o"] == [4]

    def test_missing_values_collapse_to_sentinel(self) -> None:
        groups = slice_by_sensitive_attr(["m", None, "f", "", "f"])
        assert MISSING_GROUP in groups
        # 缺失值（None + ""）合并到 __missing__ 分组，索引为 1 和 3
        assert sorted(groups[MISSING_GROUP]) == [1, 3]
        assert sorted(groups["f"]) == [2, 4]

    def test_mixed_string_and_int(self) -> None:
        groups = slice_by_sensitive_attr(["m", 0, "m", 0, 1])
        # 字符串 / int 都按可哈希值分组
        assert set(groups.keys()) == {"m", 0, 1}
        assert sorted(groups[0]) == [1, 3]
        assert groups[1] == [4]

    def test_empty_input(self) -> None:
        groups = slice_by_sensitive_attr([])
        assert groups == {}


# ---------------------------------------------------------------------------
# 公平性指标数值正确性
# ---------------------------------------------------------------------------


class TestFairnessMetricsNumerical:
    def test_perfect_predictions_all_groups_zero_gap(self) -> None:
        # 4 男 + 4 女全部预测正确 → 任何公平性差距应为 0
        y_true = [1, 0, 1, 0, 1, 0, 1, 0]
        y_pred = [1, 0, 1, 0, 1, 0, 1, 0]
        sens = ["m", "m", "m", "m", "f", "f", "f", "f"]
        m = compute_fairness_metrics(y_true, y_pred, sens, prefer_fairlearn=False)
        assert m.demographic_parity == 0.0
        assert m.equalized_odds == 0.0
        assert m.disparate_impact == pytest.approx(1.0)

    def test_imbalanced_positive_rate_yields_gap(self) -> None:
        # 男: y_pred = [1, 0, 1, 1] → 正例率 3/4 = 0.75
        # 女: y_pred = [0, 0, 0, 0] → 正例率 0/4 = 0.0
        # → dp = 0.75 - 0.0 = 0.75
        # → 男 TPR=3/3=1.0, 女 TPR=0/0→0.0 → eo = 1.0
        # → di = 0.0 / 0.75 = 0.0（min=0 → 兜底为 0.0）
        y_true = [1, 0, 1, 1, 0, 0, 0, 0]
        y_pred = [1, 0, 1, 1, 0, 0, 0, 0]
        sens = ["m"] * 4 + ["f"] * 4
        m = compute_fairness_metrics(y_true, y_pred, sens, prefer_fairlearn=False)
        assert m.demographic_parity == pytest.approx(0.75)
        assert m.equalized_odds == pytest.approx(1.0)
        assert m.disparate_impact == pytest.approx(0.0)

    def test_per_group_contains_required_fields(self) -> None:
        y_true = [1, 0, 0, 1]
        y_pred = [1, 0, 1, 1]
        sens = ["m", "m", "f", "f"]
        m = compute_fairness_metrics(y_true, y_pred, sens, prefer_fairlearn=False)
        # 至少应有 m / f 两组
        assert set(m.per_group.keys()) >= {"m", "f"}
        for g_metrics in m.per_group.values():
            for key in ("n", "positive_rate", "tpr", "fpr", "accuracy"):
                assert key in g_metrics

    def test_fairness_metrics_serializable_to_dict(self) -> None:
        y_true = [1, 0, 1, 0]
        y_pred = [1, 1, 0, 0]
        sens = ["m", "m", "f", "f"]
        m = compute_fairness_metrics(y_true, y_pred, sens, prefer_fairlearn=False)
        d = m.to_dict()
        # 必须能被 JSON 序列化
        encoded = json.dumps(d, ensure_ascii=False, default=float)
        assert "demographic_parity" in encoded


# ---------------------------------------------------------------------------
# HTML 图谱
# ---------------------------------------------------------------------------


def _sample_metrics() -> FairnessMetrics:
    """构造一个稳定的 FairnessMetrics，用于图谱渲染断言。"""

    return compute_fairness_metrics(
        y_true=[1, 0, 1, 0, 1, 0, 1, 1],
        y_pred=[1, 0, 0, 0, 1, 0, 0, 1],
        sensitive=["m"] * 4 + ["f"] * 4,
        prefer_fairlearn=False,
    )


class TestRenderBiasAtlas:
    def test_render_contains_required_sections(self, tmp_path) -> None:
        out = tmp_path / "atlas.html"
        result = render_bias_atlas(_sample_metrics(), out)
        assert os.path.exists(out)
        text = out.read_text(encoding="utf-8")
        # 标题 / 公平性卡片 / 表格 / svg 全部出现
        assert "<title>" in text and "偏见审计图谱" in text
        assert "公平性指标总览" in text
        assert "分项性能" in text
        assert "<svg" in text
        assert "<table" in text
        # fairness 三项标题
        assert "人口统计均等差" in text
        assert "均等机会差" in text
        assert "差别影响比" in text
        # 审计 metadata
        assert "data-summary-hash" in text
        assert "data-timestamp" in text
        # AtlasResult 字段
        assert result.bytes_written > 1000
        assert len(result.summary_hash) >= 8
        assert result.groups_rendered >= 2

    def test_render_accepts_raw_dict(self, tmp_path) -> None:
        out = tmp_path / "atlas2.html"
        d = {
            "per_group": {
                "m": {"n": 10, "accuracy": 0.9, "tpr": 0.85,
                       "fpr": 0.12, "positive_rate": 0.5},
                "f": {"n": 10, "accuracy": 0.82, "tpr": 0.7,
                       "fpr": 0.2, "positive_rate": 0.45},
            },
            "demographic_parity": 0.05,
            "equalized_odds": 0.15,
            "disparate_impact": 0.90,
        }
        result = render_bias_atlas(d, out)
        text = out.read_text(encoding="utf-8")
        assert "TPR=" in text and "FPR=" in text
        # 表格至少含 m / f 两行
        assert "m" in text and "f" in text
        assert result.groups_rendered == 2

    def test_render_english_locale(self, tmp_path) -> None:
        out = tmp_path / "atlas_en.html"
        result = render_bias_atlas(_sample_metrics(), out, language="en")
        text = out.read_text(encoding="utf-8")
        assert "Bias Audit Atlas" in text
        assert "Demographic parity diff" in text
        assert "Equalized odds diff" in text
        assert "Disparate impact" in text
        assert result.bytes_written > 1000

    def test_render_handles_empty_groups(self, tmp_path) -> None:
        out = tmp_path / "atlas_empty.html"
        result = render_bias_atlas({"per_group": {}}, out)
        text = out.read_text(encoding="utf-8")
        # 仍然输出合法 HTML
        assert "<!doctype html>" in text.lower()
        # 提示语出现
        assert "无可视化数据" in text or "no data" in text.lower()
        assert result.groups_rendered == 0
        assert result.bytes_written > 200

    def test_render_handles_fairness_metrics_object(self, tmp_path) -> None:
        out = tmp_path / "atlas_fm.html"
        fm = _sample_metrics()
        # 传入真正的 FairnessMetrics 实例
        result = render_bias_atlas(fm, out)
        text = out.read_text(encoding="utf-8")
        assert result.bytes_written > 1000
        # per_group 中至少有一个组名出现在 HTML 中
        decoded = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        assert any(str(g) in decoded for g in fm.per_group.keys())

    def test_metrics_to_atlas_dict_round_trip(self) -> None:
        fm = _sample_metrics()
        d = metrics_to_atlas_dict(fm)
        assert isinstance(d, dict)
        # 应包含三类公平性指标 + per_group
        assert "demographic_parity" in d
        assert "equalized_odds" in d
        assert "disparate_impact" in d
        assert "per_group" in d
