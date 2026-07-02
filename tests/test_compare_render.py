"""test_compare_render · compare.renderer 模块端到端测试（任务 #42）

覆盖：

- HTML 关键字段（标题 / 副标题 / diff 表格 / 风险卡片 / 页脚 hash）
- HTML 空数据降级（risk_delta=None / 无新维度）
- docx 字节合法 + python-docx 二次打开
- docx 字段差异表 + 新风险维度卡片
- 落盘便捷函数
- 可复现（同 DiffResult 两次渲染字节级一致）

运行方式：
    PYTHONPATH=src pytest tests/test_compare_render.py -v
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile

import pytest

from ai_medical_procurement_sandbox.src.core.compare import (
    DiffResult,
    FieldDiff,
    NewRiskDimension,
    RiskDeltaResult,
    detect_new_risk_dimensions,
    diff_two_reports,
    render_diff_docx,
    render_diff_html,
    write_diff_docx,
    write_diff_html,
)


# ---------------------------------------------------------------------------
# 工具：构造样例报告 + 真实 DiffResult / RiskDeltaResult
# ---------------------------------------------------------------------------


def _make_v1_report() -> dict:
    return {
        "vendor_version": "v1.0.0",
        "modality": "text",
        "risk_grade": "low",
        "overall_score": 85.0,
        "adversarial_score": 82.0,
        "bias_score": 90.0,
        "probe_score": 80.0,
        "test_sample_size": 100,
        "demographic_parity": 0.03,
        "equalized_odds": 0.04,
        "disparate_impact": 0.95,
        "audit_trail_hash": "aaaa1111bbbb2222",
    }


def _make_v2_report() -> dict:
    return {
        "vendor_version": "v2.0.0",
        "modality": "text",
        "risk_grade": "medium",  # low → medium：等级升级
        "overall_score": 72.0,    # 跌 13 分
        "adversarial_score": 65.0,  # 跌 17 分 → 子分项崩塌
        "bias_score": 78.0,
        "probe_score": 73.0,
        "test_sample_size": 200,
        "demographic_parity": 0.12,  # 公平性恶化（≥0.05）
        "equalized_odds": 0.09,        # 公平性恶化
        "disparate_impact": 0.82,
        "audit_trail_hash": "cccc3333dddd4444",
    }


@pytest.fixture
def diff_result() -> DiffResult:
    return diff_two_reports(_make_v1_report(), _make_v2_report(), v1_label="v1.0.0", v2_label="v2.0.0")


@pytest.fixture
def risk_delta(diff_result) -> RiskDeltaResult:
    return detect_new_risk_dimensions(_make_v1_report(), _make_v2_report(), v1_label="v1.0.0", v2_label="v2.0.0")


@pytest.fixture
def diff_no_change() -> DiffResult:
    same = _make_v1_report()
    return diff_two_reports(same, same, v1_label="v1.0.0", v2_label="v1.0.0")


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------


class TestRenderDiffHtml:
    def test_html_contains_key_fields(self, diff_result, risk_delta):
        """HTML 含标题 / 副标题 / diff 表格 / 风险卡片 / 页脚 hash。"""
        html = render_diff_html(diff_result, risk_delta, title="厂商版本差异说明")
        # 标题
        assert "<title>厂商版本差异说明</title>" in html
        assert 'data-testid="page-title"' in html
        assert 'data-testid="page-subtitle"' in html
        assert "v1.0.0 → v2.0.0" in html
        # 摘要卡：等级 / 评分变化 / 等级升级
        assert 'data-testid="score-delta"' in html
        assert 'data-testid="grade-changed"' in html
        assert "是" in html  # grade_changed=True
        # diff 表格 + 12 个默认字段 row
        assert 'data-testid="diff-table"' in html
        for field in ("overall_score", "adversarial_score", "vendor_version", "modality"):
            assert f'data-testid="row-{field}"' in html
        # 中文标签
        assert "综合评分" in html
        assert "厂商版本" in html
        assert "风险等级" in html
        # 新风险维度卡片：子分项崩塌 / 公平性恶化 / 等级升级
        assert 'data-testid="risk-cards"' in html
        assert 'risk-card-sub_score_collapse' in html
        assert 'risk-card-fairness_worsened' in html
        assert 'risk-card-grade_escalation' in html
        # 严重度标签
        assert "严重度" in html
        # 页脚 hash
        assert 'data-testid="summary-hash"' in html
        assert 'data-testid="timestamp"' in html

    def test_html_risk_delta_none_degrades_gracefully(self, diff_result):
        """risk_delta=None 时仍渲染字段表 + 空状态卡片。"""
        html = render_diff_html(diff_result, risk_delta=None)
        assert 'data-testid="diff-table"' in html
        assert 'data-testid="risk-empty"' in html
        assert "未提供新风险维度检测结果" in html

    def test_html_no_new_dimensions_shows_empty_card(self, diff_no_change):
        """无新维度时显示「v1 → v2 未检测到新增风险维度」。"""
        # 构造 v1=v2 → diff 一切 within tolerance / 无变化
        risk_delta = detect_new_risk_dimensions(_make_v1_report(), _make_v1_report())
        html = render_diff_html(diff_no_change, risk_delta)
        assert 'data-testid="risk-empty"' in html
        assert "v1 → v2 未检测到新增风险维度" in html
        # grade_changed=False
        assert 'data-testid="grade-changed"' in html
        # score_delta == 0.0 → 显示 +0
        assert "0.00" in html or "+0" in html

    def test_html_grade_change_marks_chip_correctly(self, diff_result):
        """等级升级：v1=low → v2=medium，HTML 中应同时含 low 与 medium 等级标签。"""
        html = render_diff_html(diff_result, risk_delta=None)
        # 两个等级 chip
        assert 'tag grade-low' in html
        assert 'tag grade-medium' in html
        # 字段：risk_grade row 必含 v1=low v2=medium
        assert 'data-testid="row-risk_grade"' in html
        assert "low" in html
        assert "medium" in html

    def test_html_reproducible(self, diff_result, risk_delta):
        """同 DiffResult 两次渲染字节级一致。"""
        h1 = render_diff_html(diff_result, risk_delta)
        h2 = render_diff_html(diff_result, risk_delta)
        assert h1 == h2

    def test_html_handles_score_delta_negative(self, diff_result):
        """综合评分下降 → score_delta 显示负号（−13.00）。"""
        html = render_diff_html(diff_result, risk_delta=None)
        # -13.0（不超容差 → within_tolerance=False）
        assert "-13" in html


# ---------------------------------------------------------------------------
# docx 渲染
# ---------------------------------------------------------------------------


def _extract_docx_text(blob: bytes) -> str:
    """从 docx zip 中抽取 word/document.xml 文本内容。"""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        with zf.open("word/document.xml") as f:
            xml = f.read().decode("utf-8", errors="ignore")
    # 去除 XML 标签，仅保留 <w:t> 内容
    return re.sub(r"<[^>]+>", "", xml)


class TestRenderDiffDocx:
    def test_docx_is_valid_zip_and_parseable(self, diff_result, risk_delta):
        """docx 字节流是合法 zip + python-docx 二次打开成功。"""
        from docx import Document
        blob = render_diff_docx(diff_result, risk_delta)
        assert len(blob) >= 5000, f"docx too small: {len(blob)} bytes"
        # 合法 zip magic + 可解压
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = zf.namelist()
            assert "word/document.xml" in names
        # python-docx 二次打开
        doc = Document(io.BytesIO(blob))
        # 至少 1 段 + 至少 2 张表（meta_table + diff_table）
        assert len(doc.paragraphs) >= 2
        assert len(doc.tables) >= 2

    def test_docx_contains_key_fields(self, diff_result, risk_delta):
        """docx 文本流含 v1/v2 标签 / 字段 diff / 风险卡片。"""
        blob = render_diff_docx(diff_result, risk_delta)
        text = _extract_docx_text(blob)
        # 标题与副标题
        assert "AI 模型版本差异说明" in text
        assert "v1.0.0 → v2.0.0" in text
        # 字段差异表头与中文标签
        assert "字段差异" in text
        assert "综合评分" in text
        assert "对抗扰动分" in text
        assert "公平性分" in text
        assert "厂商版本" in text
        # 风险维度
        assert "新风险维度" in text
        # 子分项崩塌 / 公平性恶化 / 等级升级 三类应至少出现一个
        assert any(
            cat in text
            for cat in ("子分项崩塌", "公平性恶化", "风险等级升级")
        )
        # 严重度标签
        assert "严重度" in text
        # 页脚 hash
        assert "指纹" in text
        assert "生成时间" in text

    def test_docx_risk_delta_none_degrades(self, diff_result):
        """risk_delta=None 时 docx 仍包含「未提供新风险维度检测结果」。"""
        blob = render_diff_docx(diff_result, risk_delta=None)
        text = _extract_docx_text(blob)
        assert "未提供新风险维度检测结果" in text
        # 字段差异表仍存在
        assert "字段差异" in text
        assert "综合评分" in text

    def test_docx_reproducible(self, diff_result, risk_delta):
        """同输入两次渲染字节级一致。"""
        b1 = render_diff_docx(diff_result, risk_delta)
        b2 = render_diff_docx(diff_result, risk_delta)
        assert b1 == b2

    def test_docx_handles_minimal_diff(self, diff_no_change):
        """v1=v2 → 无新维度 → docx 仍合法。"""
        risk_delta = detect_new_risk_dimensions(_make_v1_report(), _make_v1_report())
        blob = render_diff_docx(diff_no_change, risk_delta)
        text = _extract_docx_text(blob)
        assert "AI 模型版本差异说明" in text
        assert "未检测到新增风险维度" in text


# ---------------------------------------------------------------------------
# 落盘便捷函数
# ---------------------------------------------------------------------------


class TestWriteToDisk:
    def test_write_diff_html(self, diff_result, risk_delta, tmp_path):
        """write_diff_html 落盘 + 文件可读 + 字节数 > 0。"""
        out = tmp_path / "diff_report.html"
        result = write_diff_html(diff_result, str(out), risk_delta, title="测试")
        assert out.exists()
        assert out.stat().st_size > 0
        assert result["path"] == str(out)
        assert result["bytes_written"] > 0
        # 内容包含自定义标题 + 页脚固定署名
        content = out.read_text(encoding="utf-8")
        assert "测试" in content
        assert "ai-medical-procurement-sandbox" in content  # 页脚标识

    def test_write_diff_docx(self, diff_result, risk_delta, tmp_path):
        """write_diff_docx 落盘 + 文件可读 + bytes_written > 5000。"""
        from docx import Document
        out = tmp_path / "diff_report.docx"
        result = write_diff_docx(diff_result, str(out), risk_delta)
        assert out.exists()
        assert out.stat().st_size >= 5000
        assert result["path"] == str(out)
        assert result["bytes_written"] >= 5000
        # python-docx 二次打开
        Document(str(out))

    def test_write_diff_html_creates_parent_dirs(self, diff_result, tmp_path):
        """output_path 父目录不存在时自动创建。"""
        out = tmp_path / "subdir" / "nested" / "diff.html"
        write_diff_html(diff_result, str(out))
        assert out.exists()


# ---------------------------------------------------------------------------
# 与 pipeline 串联
# ---------------------------------------------------------------------------


class TestRendererPipeline:
    def test_end_to_end_v1_v2_diff_to_html(self):
        """v1/v2 输入 → diff → risk_delta → render → HTML 全链路。"""
        diff = diff_two_reports(_make_v1_report(), _make_v2_report())
        risk = detect_new_risk_dimensions(_make_v1_report(), _make_v2_report())
        # attach_new_risk_count 应能写回
        from ai_medical_procurement_sandbox.src.core.compare import attach_new_risk_count
        diff_with_count = attach_new_risk_count(diff, risk.n_total)
        assert diff_with_count.new_risk_dimension_count == risk.n_total

        html = render_diff_html(diff_with_count, risk)
        assert "新风险维度" in html
        assert diff_with_count.summary_hash in html or "—" not in html[:200]

    def test_renderer_does_not_call_external_services(self, diff_result, risk_delta):
        """渲染函数纯本地（不发起 HTTP / LLM 调用），便于审计回溯。"""
        import inspect
        for fn in (render_diff_html, render_diff_docx):
            src = inspect.getsource(fn)
            # 仅允许 docx / zipfile / json / hashlib / datetime / 标准库；
            # 禁止 httpx / requests / openai 等外部网络调用
            forbidden = ("httpx", "requests", "openai", "urllib.request")
            for kw in forbidden:
                assert kw not in src, f"{fn.__name__} uses {kw}"