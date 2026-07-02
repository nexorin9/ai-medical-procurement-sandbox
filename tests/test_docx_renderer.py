"""tests/test_docx_renderer.py · DOCX 渲染器测试（任务 #31）

**核心命题**：把 :class:`NmpaReport` + 可选归因 dict 渲染为符合
NMPA《人工智能医疗器械注册审查指导原则》字段映射的 docx 报告，包含
风险等级卡片 / 三类分项柱状图 / 归因小图 / NMPA 字段表 / 三栏签字位
/ 时间戳 / 审计 trail 脚注，且 docx 字节流可被 python-docx 二次解析、
可在文件系统中正确落盘。

覆盖范围（≥5 用例；实际 ≥7 个）：

  1. **基础 docx 字节流** — 100 文本样本 + 完整 NmpaReport → docx
     字节流 ≥5KB 且以 ``PK`` (zip) 开头。
  2. **docx 文件落盘** — ``write_docx_report`` 把 docx 写到目标路径，
     文件可读回且大小一致；二次渲染 size 一致。
  3. **签字位关键字** — 用 python-docx 二次解析，确认含「信息科 / 医务科 /
     法务合规」三栏标签。
  4. **时间戳关键字** — docx 文档含 ISO 8601 时间戳片段（至少含年份与
     ``T`` 分隔）。
  5. **NMPA 字段关键字** — docx 文档含 NMPA 字段中文标签（如「产品名称」、
     「数据来源」、「审计 trail 哈希」）至少 5 个。
  6. **风险等级色彩块** — docx 表格单元格底纹含 hex 颜色（OXML w:shd），
     且包含等级中文关键字。
  7. **归因小图（可选）** — 提供 SHAP 归因 dict → docx 含归因方法名与
     至少 1 个特征名。
  8. **归因缺失降级** — 不提供 attribution → docx 仍生成且含「(暂无归因
     数据)」或类似降级文本。

设计要点：

* **真实渲染路径** — 调用 :func:`render_docx_report` 走真实 python-docx
  路径，避免 mock。
* **二次解析** — 使用 ``docx.Document(BytesIO(bytes))`` 重新打开 docx，
  校验 OOXML 结构与文字内容。
* **独立可运行** — 不依赖 mock_ai_server / FastAPI；只需最小 NmpaReport
  即可。
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest


# ---------------------------------------------------------------------------
# 路径与导入
# ---------------------------------------------------------------------------


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


from ai_medical_procurement_sandbox.src.core.report import (  # noqa: E402
    NmpaReport,
    map_to_nmpa_fields,
    render_docx_report,
    write_docx_report,
)
from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (  # noqa: E402
    weighted_aggregate,
)
from ai_medical_procurement_sandbox.src.core.scoring.pipeline import (  # noqa: E402
    ScoringOutput,
)
from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import (  # noqa: E402
    map_to_grade,
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _make_nmpa_report(
    *,
    grade: str = "medium",
    overall_score: float = 75.0,
    modality: str = "text",
    vendor_version: str = "v1.0.0",
    timestamp: str = "2026-06-30T15:30:00+0800",
    audit_hash: str = "abcdef0123456789",
) -> NmpaReport:
    """构造一个最小可用的 NmpaReport（不依赖 scoring pipeline）。"""
    fields = {
        "product_name": "肺结节辅助诊断 AI",
        "vendor_name": "示例医疗科技",
        "vendor_version": vendor_version,
        "data_source": "脱敏合成数据集（公开数据集抽样 / 程序化合成）",
        "test_dataset": {
            "modality": modality,
            "n_samples": 100,
            "sensitive_attr_distribution": {"sex": {"m": 50, "f": 50}},
            "sample_preview": [{"type": "TextSample"}],
        },
        "test_sample_size": 100,
        "modality": modality,
        "risk_grade": grade,
        "overall_score": overall_score,
        "adversarial_score": 80.0,
        "bias_score": 70.0,
        "probe_score": 60.0,
        "test_methodology": (
            "三类基准：(1) 对抗扰动；(2) 偏见切片；(3) 探针。"
        ),
        "test_operator": "信息科 张三",
        "test_institution": "示例三甲医院",
        "timestamp": timestamp,
        "mitigation_measures": "需关注偏见切片失衡（女性亚组）",
        "audit_trail_hash": audit_hash,
    }
    field_order = [
        "product_name",
        "vendor_name",
        "vendor_version",
        "data_source",
        "test_dataset",
        "test_sample_size",
        "modality",
        "risk_grade",
        "overall_score",
        "adversarial_score",
        "bias_score",
        "probe_score",
        "test_methodology",
        "test_operator",
        "test_institution",
        "timestamp",
        "mitigation_measures",
        "audit_trail_hash",
    ]
    return NmpaReport(fields=fields, field_order=field_order)


def _extract_docx_text(docx_bytes: bytes) -> str:
    """从 docx 字节流中提取所有可见文本（含段落、表格、单元格）。

    docx 本质是 zip，解包后读取 ``word/document.xml`` 并 strip 标签即可。
    """
    if not docx_bytes:
        return ""
    try:
        with zipfile.ZipFile(__import__("io").BytesIO(docx_bytes)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError):
        return ""
    # 提取 <w:t>...</w:t> 之间的文字
    parts = re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml)
    return "".join(parts)


def _extract_docx_xml(docx_bytes: bytes) -> str:
    """读取 word/document.xml 完整 XML 字符串（用于断言 hex 颜色 / OOXML 结构）。"""
    if not docx_bytes:
        return ""
    try:
        with zipfile.ZipFile(__import__("io").BytesIO(docx_bytes)) as zf:
            return zf.read("word/document.xml").decode("utf-8", errors="ignore")
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError):
        return ""


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


def test_basic_docx_bytes_minimum_size():
    """基础 docx 字节流：100 文本样本 + 完整 NmpaReport → 字节流 ≥5KB。

    docx 是 zip 容器，magic bytes 为 ``PK\\x03\\x04``。
    """
    report = _make_nmpa_report()
    attribution = {
        "method": "shap",
        "top_features": [
            {"name": "对抗-呼吸运动扰动", "value": -0.42},
            {"name": "年龄段-male", "value": 0.31},
        ],
    }
    docx_bytes = render_docx_report(
        report, attribution=attribution, risk_explanation="测试风险来源说明"
    )
    assert len(docx_bytes) >= 5 * 1024, (
        f"docx size too small: {len(docx_bytes)} bytes"
    )
    assert docx_bytes.startswith(b"PK"), (
        f"docx magic bytes invalid: {docx_bytes[:4]!r}"
    )


def test_docx_write_to_disk_and_reopen():
    """write_docx_report 落盘：路径一致 + 文件 ≥5KB + 二次渲染 size 一致。"""
    report = _make_nmpa_report(grade="low", overall_score=85.0)
    out_path = _ROOT / "tests" / "_tmp_docx_basic.docx"
    try:
        written = write_docx_report(report, path=out_path)
        assert written == out_path
        assert out_path.exists()
        size = out_path.stat().st_size
        assert size >= 5 * 1024, f"file size too small: {size}"

        # 二次渲染：相同输入应得到相同字节数（python-docx 时间戳除外）
        second = render_docx_report(report)
        # docx 含文档生成时间字段，两次渲染可能差几个字节；容差 ±1KB
        assert abs(len(second) - size) < 1024, (
            f"second render size diverged: {size} -> {len(second)}"
        )

        # python-docx 可二次打开
        from docx import Document as _Doc
        doc2 = _Doc(str(out_path))
        assert len(doc2.paragraphs) > 0 or len(doc2.tables) > 0
    finally:
        if out_path.exists():
            out_path.unlink()


def test_signature_columns_present():
    """签字位关键字：docx 含「信息科 / 医务科 / 法务合规」三栏标签。"""
    report = _make_nmpa_report()
    docx_bytes = render_docx_report(report)
    text = _extract_docx_text(docx_bytes)
    for label in ("信息科", "医务科", "法务合规"):
        assert label in text, f"signature column missing: {label}; text={text[:200]}"
    # 签字 / 日期 与 会签意见 提示
    assert "签字" in text or "日期" in text
    assert "会签意见" in text


def test_iso_timestamp_present():
    """时间戳关键字：docx 文本含 ISO 8601 时间戳片段。

    NmpaReport.fields['timestamp'] = '2026-06-30T15:30:00+0800'，应出现于文档中。
    """
    timestamp = "2026-06-30T15:30:00+0800"
    report = _make_nmpa_report(timestamp=timestamp)
    docx_bytes = render_docx_report(report)
    text = _extract_docx_text(docx_bytes)
    # 抽取年份与 T 分隔（不要求完整字符串，因 docx 可能分多段）
    assert "2026" in text, f"year not found in docx text"
    assert "T" in text and "06-30" in text, f"timestamp fragment missing"


def test_nmpa_field_labels_present():
    """NMPA 字段关键字：docx 含 NMPA 字段中文标签至少 5 个。"""
    report = _make_nmpa_report()
    docx_bytes = render_docx_report(report)
    text = _extract_docx_text(docx_bytes)
    expected = [
        "产品名称",
        "数据来源",
        "测试集描述",
        "数据模态",
        "风险等级",
        "综合评分",
        "审计 trail 哈希",
    ]
    found = [label for label in expected if label in text]
    assert len(found) >= 5, (
        f"expected ≥5 NMPA labels, got {len(found)}: {found}"
    )


def test_grade_color_shading_in_xml():
    """风险等级色彩块：docx 表格单元格底纹含 hex 颜色（OXML w:shd）。

    grade='medium' → _GRADE_HEX['medium'] = 'F9A825'，应出现在 document.xml 中。
    """
    report = _make_nmpa_report(grade="medium")
    docx_bytes = render_docx_report(report)
    xml = _extract_docx_xml(docx_bytes)
    assert xml != "", "document.xml empty"
    # 找到 w:shd 元素并校验 fill 属性
    shd_matches = re.findall(
        r'<w:shd[^/]*?w:fill="([0-9A-Fa-f]{6})"', xml
    )
    assert len(shd_matches) >= 1, (
        f"no w:shd shading found; docx has no cell background colors"
    )
    # 至少有一个单元格颜色是 F9A825（medium grade）
    assert "F9A825" in [s.upper() for s in shd_matches], (
        f"medium-grade color F9A825 not in shadings; got {set(shd_matches)}"
    )

    # 同时校验 grade 中文标签出现在文本中
    text = _extract_docx_text(docx_bytes)
    assert "中风险" in text, f"grade label '中风险' not in text"


def test_attribution_features_rendered():
    """归因小图：提供 SHAP 归因 dict → docx 含归因方法名 + 至少 1 个特征名。"""
    report = _make_nmpa_report()
    attribution = {
        "method": "shap",
        "top_features": [
            {"name": "呼吸运动扰动", "value": -0.42},
            {"name": "年龄段-male", "value": 0.31},
            {"name": "水印召回", "value": -0.15},
        ],
    }
    docx_bytes = render_docx_report(
        report, attribution=attribution, risk_explanation="评分主要受对抗扰动影响"
    )
    text = _extract_docx_text(docx_bytes)
    # 方法名（SHAP 大写）
    assert "SHAP" in text, f"method name SHAP not in docx"
    # 至少 1 个特征名
    feature_names = ["呼吸运动扰动", "年龄段-male", "水印召回"]
    found = [f for f in feature_names if f in text]
    assert len(found) >= 1, (
        f"expected ≥1 feature name in docx; found {found}"
    )
    # 风险来源说明
    assert "评分主要受对抗扰动影响" in text


def test_attribution_missing_graceful_degrade():
    """归因缺失降级：不提供 attribution → docx 仍生成 + 含「(暂无归因数据)」。"""
    report = _make_nmpa_report()
    docx_bytes = render_docx_report(report)  # attribution=None
    text = _extract_docx_text(docx_bytes)
    assert len(docx_bytes) >= 5 * 1024, "docx size too small when no attribution"
    assert "暂无归因数据" in text, (
        f"missing-data graceful message not in docx; text head={text[:300]}"
    )


def test_audit_trail_hash_and_footer_present():
    """审计 trail 与页脚：docx 含 audit_trail_hash 前 16 位 + 复核命令。"""
    audit_hash = "abcdef0123456789fedcba"
    report = _make_nmpa_report(audit_hash=audit_hash)
    docx_bytes = render_docx_report(report)
    text = _extract_docx_text(docx_bytes)
    assert "abcdef0123456789" in text, (
        f"audit hash prefix not in docx; got head={text[:200]}"
    )
    assert "复核命令" in text
    assert "ai-sandbox evaluate" in text


def test_low_and_high_grade_color_mappings():
    """不同等级色映射：low=绿 / high=橙，hex 颜色块应出现在 docx 中。"""
    for grade, hex_color in [
        ("low", "2E7D32"),
        ("high", "EF6C00"),
        ("unacceptable", "C62828"),
    ]:
        report = _make_nmpa_report(grade=grade, overall_score=50.0)
        docx_bytes = render_docx_report(report)
        xml = _extract_docx_xml(docx_bytes)
        shd_matches = re.findall(
            r'<w:shd[^/]*?w:fill="([0-9A-Fa-f]{6})"', xml
        )
        assert hex_color in [s.upper() for s in shd_matches], (
            f"grade={grade}: expected hex {hex_color} not in shadings {set(shd_matches)}"
        )