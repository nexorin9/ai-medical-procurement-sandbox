"""docx_renderer · python-docx 渲染 NMPA 报告 docx（核心模块 ⑦ 任务 #31）

把 :class:`NmpaReport` 渲染为 Microsoft Word 兼容的 ``.docx`` 字节流，便
于信息科 / 医务 / 法务三方在 Word 中直接批注、签字、加意见后归档。

docx 结构（自顶向下，与 PDF 渲染端保持一致）：

  1. 文档标题 + 副标题（厂商 / 模态 / 时间戳）
  2. 顶部风险等级卡片（左侧色块 / 右侧等级 + 综合评分大字）
  3. 三类基准分项水平柱状图（自绘条形 Table，颜色按分数阈值映射）
  4. SHAP / Integrated Gradients 归因横向条形图 + 风险来源文字说明
  5. NMPA 字段映射表（产品名称 / 厂商 / 版本 / 数据来源 / 测试集 / 风险
     等级 / 缓解措施 / 时间戳 / 审计 hash 等）
  6. 签字位留白三栏（信息科 / 医务科 / 法务合规）
  7. 审计 trail 脚注（链式 hash 前 16 位 + 重跑命令）

设计要点：

* **与 PDF 同源同构** — 渲染端只共享 :class:`NmpaReport` + 归因 dict 输入，
  字段顺序与 NMPA YAML 严格一致；输出三份（PDF / docx / JSON）内容可
  一一对应，便于审计追踪。
* **零外部 CDN 依赖** — 所有图表使用 ``docx.shared.RGBColor`` + ``add_table``
  自绘，与 ``bias.visualizer`` 风格保持一致；不嵌入 matplotlib 图像。
* **签字位留白** — 三栏固定宽度 5.5cm，下方留签字 / 日期线 + 会签意见线。
* **时间戳一致性** — 与 :class:`NmpaReport` 共享同一字段；渲染端若未
  显式提供则复用 ``report.fields['timestamp']``。
* **audit trail 脚注** — 以小号灰字落在文档末尾；哈希前 16 位 + 全流程
  重跑命令（脱敏）。

入口：:func:`render_docx_report`（bytes 输出）与 :func:`write_docx_report`（落盘）。
"""
from __future__ import annotations

import datetime as _dt
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .nmpa_mapper import NmpaReport

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量：风险等级 ↔ 颜色映射（与 config/scoring_weights.yaml 阈值语义对齐）
# ---------------------------------------------------------------------------


# 风险等级 hex 颜色（与 pdf_renderer._GRADE_COLORS 保持一致）
_GRADE_HEX: Dict[str, str] = {
    "low": "2E7D32",          # 深绿
    "medium": "F9A825",       # 琥珀黄
    "high": "EF6C00",         # 警示橙
    "unacceptable": "C62828", # 警示红
}


_GRADE_LABELS_ZH: Dict[str, str] = {
    "low": "低风险（可采购）",
    "medium": "中风险（有条件采购）",
    "high": "高风险（暂缓采购）",
    "unacceptable": "不可接受（建议拒绝）",
}


_DEFAULT_TITLE = "AI 医疗器械采购前自测评估报告（NMPA 字段映射版 · DOCX）"


# 三类基准分项的中文标签与 key 映射（与 pdf_renderer 对齐）
_SUB_SCORE_ROWS: List[Tuple[str, str]] = [
    ("adversarial_score", "对抗鲁棒性"),
    ("bias_score", "偏见公平性"),
    ("probe_score", "探针隐私"),
]


# NMPA 字段中文标签（与 config/nmpa_fields.yaml.chinese_name 对齐）
_NMPA_FIELD_LABELS: Dict[str, str] = {
    "product_name": "产品名称",
    "vendor_name": "申请人/制造商名称",
    "vendor_version": "软件版本号",
    "data_source": "数据来源",
    "test_dataset": "测试集描述",
    "test_sample_size": "测试样本量",
    "modality": "数据模态",
    "risk_grade": "风险等级",
    "overall_score": "综合评分",
    "adversarial_score": "对抗鲁棒性分项评分",
    "bias_score": "偏见公平性分项评分",
    "probe_score": "探针隐私分项评分",
    "test_methodology": "测试方法",
    "test_operator": "测试人",
    "test_institution": "测试机构",
    "timestamp": "报告生成时间",
    "mitigation_measures": "缓解措施",
    "audit_trail_hash": "审计 trail 哈希",
}


_SIGNATURE_COLUMNS: List[str] = ["信息科", "医务科", "法务合规"]


# 签字位几何参数（cm）
_SIGNATURE_COL_WIDTH_CM = 5.5
_SIGNATURE_LINE_GAP_CM = 2.0


# 中文字体名（用于 set_stealth_font 兼容处理；非 Windows 也可正常工作）
_CJK_FONT_NAME = "宋体"


# ---------------------------------------------------------------------------
# 内部工具：低层 XML / 字体操作
# ---------------------------------------------------------------------------


def _hex_to_rgb(hex_color: str) -> RGBColor:
    """将 6 位 hex 颜色字符串转为 docx RGBColor。"""
    s = hex_color.lstrip("#").strip()
    if len(s) != 6:
        s = "424242"
    return RGBColor(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _set_cell_shading(cell, hex_color: str) -> None:
    """设置单元格底纹颜色（OOXML w:shd 元素）。"""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    # 替换已有 shd，避免重复
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    tc_pr.append(shd)


def _set_cell_border(cell, *, top: bool = False, bottom: bool = False,
                     left: bool = False, right: bool = False,
                     size: int = 6, color: str = "212121") -> None:
    """给单元格添加指定边框（OOXML w:tcBorders）。"""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = tc_pr.find(qn("w:tcBorders"))
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    sides = {"top": top, "bottom": bottom, "left": left, "right": right}
    for side, on in sides.items():
        # 删除已有
        existing = tc_borders.find(qn(f"w:{side}"))
        if existing is not None:
            tc_borders.remove(existing)
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single" if on else "nil")
        b.set(qn("w:sz"), str(size if on else 0))
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), color)
        tc_borders.append(b)


def _add_run_with_font(paragraph, text: str, *, bold: bool = False,
                       size_pt: float = 10.5,
                       color: Optional[RGBColor] = None) -> None:
    """向段落追加一个 run，强制设置字体（兼容中文 / 西文）。"""
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(size_pt)
    if color is not None:
        run.font.color.rgb = color
    # 中文字体设置（OOXML w:rFonts）
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), _CJK_FONT_NAME)
    rFonts.set(qn("w:ascii"), "Calibri")
    rFonts.set(qn("w:hAnsi"), "Calibri")


def _set_paragraph_spacing(paragraph, *, before_pt: float = 0,
                           after_pt: float = 4, line_pt: float = 1.4) -> None:
    """设置段落前后间距 + 行距。"""
    pf = paragraph.paragraph_format
    pf.space_before = Pt(before_pt)
    pf.space_after = Pt(after_pt)
    pf.line_spacing = line_pt


# ---------------------------------------------------------------------------
# 内部：风险等级卡片
# ---------------------------------------------------------------------------


def _render_grade_card(
    doc: Document,
    grade: str,
    overall_score: float,
    modality: str,
    vendor_version: str,
    timestamp: str,
) -> None:
    """顶部风险等级卡片：彩色色块 + 中文等级 + 综合评分大字 + 副信息。

    用一个 1×2 的 docx 表格实现，左侧填色块，右侧填文字。
    """
    color_hex = _GRADE_HEX.get(grade, "424242")
    label_zh = _GRADE_LABELS_ZH.get(grade, grade)

    tbl = doc.add_table(rows=1, cols=2)
    tbl.autofit = False
    tbl.allow_autofit = False
    # 列宽：左色块 2.2cm，右文字 15.5cm
    tbl.columns[0].width = Cm(2.2)
    tbl.columns[1].width = Cm(15.5)
    tbl.rows[0].cells[0].width = Cm(2.2)
    tbl.rows[0].cells[1].width = Cm(15.5)

    left_cell = tbl.rows[0].cells[0]
    right_cell = tbl.rows[0].cells[1]

    # 左色块：底纹填色 + 高 2.6cm
    _set_cell_shading(left_cell, color_hex)
    tr = tbl.rows[0]._tr
    trPr = tr.find(qn("w:trPr"))
    if trPr is None:
        trPr = OxmlElement("w:trPr")
        tr.insert(0, trPr)
    trHeight = OxmlElement("w:trHeight")
    trHeight.set(qn("w:val"), str(int(2.6 * 567)))  # 567 = 1cm in twentieths
    trHeight.set(qn("w:hRule"), "atLeast")
    trPr.append(trHeight)
    left_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    # 色块内留空（也可放一个空白段落）
    p_blank = left_cell.paragraphs[0]
    _add_run_with_font(p_blank, " ", size_pt=12)

    # 右侧：等级中文 + 综合评分大字 + 副信息
    p_label = right_cell.paragraphs[0]
    p_label.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_paragraph_spacing(p_label, before_pt=4, after_pt=2, line_pt=1.2)
    _add_run_with_font(p_label, label_zh, bold=True, size_pt=14,
                       color=_hex_to_rgb(color_hex))

    score_str = f"{float(overall_score):.1f}"
    p_score = right_cell.add_paragraph()
    _set_paragraph_spacing(p_score, before_pt=2, after_pt=4, line_pt=1.1)
    _add_run_with_font(p_score, f"综合评分 {score_str}", bold=True, size_pt=20,
                       color=_hex_to_rgb("212121"))

    p_meta = right_cell.add_paragraph()
    _set_paragraph_spacing(p_meta, before_pt=2, after_pt=4, line_pt=1.3)
    meta_text = (
        f"模态：{modality}　|　厂商版本：{vendor_version}　|　"
        f"时间戳：{timestamp}"
    )
    _add_run_with_font(p_meta, meta_text, size_pt=9, color=_hex_to_rgb("555555"))

    # 整张表的边框（浅灰包围）
    _set_cell_border(left_cell, top=True, bottom=True, left=True, right=True,
                     size=4, color="BDBDBD")
    _set_cell_border(right_cell, top=True, bottom=True, left=True, right=True,
                     size=4, color="BDBDBD")


# ---------------------------------------------------------------------------
# 内部：三类分项柱状图（自绘条形）
# ---------------------------------------------------------------------------


def _bar_color_for_score(v: float) -> str:
    """按分数阈值映射条形颜色 hex。"""
    if v >= 80.0:
        return _GRADE_HEX["low"]
    if v >= 60.0:
        return _GRADE_HEX["medium"]
    if v >= 40.0:
        return _GRADE_HEX["high"]
    return _GRADE_HEX["unacceptable"]


def _render_subscore_bars(
    doc: Document,
    sub_scores: Mapping[str, float],
) -> None:
    """三类基准分项水平柱状图（自绘）。

    返回一个 ``Table``，每行 [标签 | 条形 | 数值]。
    """
    # 节标题
    p_head = doc.add_paragraph()
    _set_paragraph_spacing(p_head, before_pt=12, after_pt=4, line_pt=1.2)
    _add_run_with_font(p_head, "三类基准分项", bold=True, size_pt=13,
                       color=_hex_to_rgb("1A237E"))

    tbl = doc.add_table(rows=len(_SUB_SCORE_ROWS), cols=3)
    tbl.autofit = False
    tbl.allow_autofit = False
    tbl.columns[0].width = Cm(3.0)
    tbl.columns[1].width = Cm(11.0)
    tbl.columns[2].width = Cm(2.0)

    for idx, (key, label_zh) in enumerate(_SUB_SCORE_ROWS):
        # 兼容 'adversarial_score' / 'adversarial' 两种 key 命名
        value = sub_scores.get(key)
        if value is None:
            value = sub_scores.get(key.split("_score")[0])
        try:
            v = float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            v = 0.0
        v = max(0.0, min(100.0, v))

        bar_color = _bar_color_for_score(v)
        # 单元格：标签 | 条形（用嵌套 1×2 表填色）| 数值
        label_cell = tbl.rows[idx].cells[0]
        bar_cell = tbl.rows[idx].cells[1]
        val_cell = tbl.rows[idx].cells[2]
        label_cell.width = Cm(3.0)
        bar_cell.width = Cm(11.0)
        val_cell.width = Cm(2.0)
        for c in (label_cell, bar_cell, val_cell):
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        # 标签
        p_lab = label_cell.paragraphs[0]
        _set_paragraph_spacing(p_lab, before_pt=2, after_pt=2, line_pt=1.2)
        _add_run_with_font(p_lab, label_zh, bold=True, size_pt=10)

        # 条形：嵌套表 1×2（filled / blank）
        max_w_cm = 11.0
        bar_w_cm = max_w_cm * (v / 100.0)
        if bar_w_cm < 0.1:
            bar_w_cm = 0.1
        blank_w_cm = max(0.0, max_w_cm - bar_w_cm)
        bar_inner = bar_cell.add_table(rows=1, cols=2)
        bar_inner.autofit = False
        bar_inner.allow_autofit = False
        bar_inner.columns[0].width = Cm(bar_w_cm)
        bar_inner.columns[1].width = Cm(blank_w_cm if blank_w_cm > 0 else 0.01)
        filled = bar_inner.rows[0].cells[0]
        blank = bar_inner.rows[0].cells[1]
        _set_cell_shading(filled, bar_color)
        if blank_w_cm > 0.05:
            _set_cell_shading(blank, "ECEFF1")
        # 移除嵌套表首段默认空白段落（由 cell 占用）
        filled.paragraphs[0]._element.getparent().remove(filled.paragraphs[0]._element)
        if blank_w_cm > 0.05:
            blank.paragraphs[0]._element.getparent().remove(blank.paragraphs[0]._element)

        # 数值
        p_val = val_cell.paragraphs[0]
        p_val.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _set_paragraph_spacing(p_val, before_pt=2, after_pt=2, line_pt=1.2)
        _add_run_with_font(p_val, f"{v:.1f}", bold=True, size_pt=10)

        # 行底分隔线
        for c in (label_cell, bar_cell, val_cell):
            _set_cell_border(c, bottom=True, size=4, color="CFD8DC")
            _set_cell_border(c, top=False, left=False, right=False)


# ---------------------------------------------------------------------------
# 内部：SHAP / Integrated Gradients 归因图
# ---------------------------------------------------------------------------


def _parse_attribution_features(
    attribution: Optional[Mapping[str, Any]],
) -> Tuple[List[Tuple[str, float]], str]:
    """解析归因 dict 为 (name, value) 列表 + 方法名。

    兼容两种入参形态（与 pdf_renderer 一致）：

    * ``{"top_features": [{"name": ..., "value": ...}, ...]}``
    * ``{"features": {"name": value, ...}, "method": "shap"}``
    """
    features: List[Tuple[str, float]] = []
    method = "shap"
    if not attribution:
        return features, method
    method = str(
        attribution.get("method", attribution.get("attribution_method", "shap"))
    )
    top_list = attribution.get("top_features")
    if isinstance(top_list, list) and top_list:
        for item in top_list[:8]:
            if isinstance(item, Mapping):
                name = str(item.get("name") or item.get("feature") or "").strip()
                val_raw = item.get("value", item.get("attribution", 0.0))
                try:
                    val = float(val_raw)
                except (TypeError, ValueError):
                    val = 0.0
                if name:
                    features.append((name, val))
    else:
        feats_dict = attribution.get("features") or attribution.get("attributions")
        if isinstance(feats_dict, Mapping):
            for k, v in list(feats_dict.items())[:8]:
                try:
                    features.append((str(k), float(v)))
                except (TypeError, ValueError):
                    continue
    return features, method


def _render_attribution_block(
    doc: Document,
    attribution: Optional[Mapping[str, Any]],
    risk_explanation: Optional[str] = None,
) -> None:
    """归因图：横向条形图 + 文字说明。"""
    features, method = _parse_attribution_features(attribution)

    p_head = doc.add_paragraph()
    _set_paragraph_spacing(p_head, before_pt=12, after_pt=4, line_pt=1.2)
    _add_run_with_font(p_head, f"归因分析（方法：{method.upper()}）", bold=True,
                       size_pt=13, color=_hex_to_rgb("1A237E"))

    if not features:
        p_empty = doc.add_paragraph()
        _set_paragraph_spacing(p_empty, before_pt=2, after_pt=2, line_pt=1.3)
        _add_run_with_font(
            p_empty,
            "暂无归因数据（可能因为评分来源不足或 explainer 未运行）。",
            size_pt=9.5,
            color=_hex_to_rgb("555555"),
        )
        if risk_explanation:
            p_exp = doc.add_paragraph()
            _set_paragraph_spacing(p_exp, before_pt=4, after_pt=2, line_pt=1.3)
            _add_run_with_font(p_exp, risk_explanation, size_pt=9.5,
                               color=_hex_to_rgb("212121"))
        return

    # 横向条形图
    abs_vals = [abs(v) for _, v in features] or [1.0]
    max_abs = max(abs_vals) or 1.0
    max_w_cm = 11.0
    tbl = doc.add_table(rows=len(features), cols=3)
    tbl.autofit = False
    tbl.allow_autofit = False
    tbl.columns[0].width = Cm(5.0)
    tbl.columns[1].width = Cm(max_w_cm)
    tbl.columns[2].width = Cm(2.0)

    for idx, (name, val) in enumerate(features):
        bar_color = _GRADE_HEX["high"] if val < 0 else _GRADE_HEX["low"]
        bar_w_cm = max(0.1, max_w_cm * (abs(val) / max_abs))
        blank_w_cm = max(0.0, max_w_cm - bar_w_cm)

        label_cell = tbl.rows[idx].cells[0]
        bar_cell = tbl.rows[idx].cells[1]
        val_cell = tbl.rows[idx].cells[2]
        label_cell.width = Cm(5.0)
        bar_cell.width = Cm(max_w_cm)
        val_cell.width = Cm(2.0)
        for c in (label_cell, bar_cell, val_cell):
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        p_lab = label_cell.paragraphs[0]
        _set_paragraph_spacing(p_lab, before_pt=2, after_pt=2, line_pt=1.2)
        _add_run_with_font(p_lab, name, size_pt=9.5)

        bar_inner = bar_cell.add_table(rows=1, cols=2)
        bar_inner.autofit = False
        bar_inner.allow_autofit = False
        bar_inner.columns[0].width = Cm(bar_w_cm)
        bar_inner.columns[1].width = Cm(blank_w_cm if blank_w_cm > 0 else 0.01)
        filled = bar_inner.rows[0].cells[0]
        blank = bar_inner.rows[0].cells[1]
        _set_cell_shading(filled, bar_color)
        if blank_w_cm > 0.05:
            _set_cell_shading(blank, "ECEFF1")
        filled.paragraphs[0]._element.getparent().remove(filled.paragraphs[0]._element)
        if blank_w_cm > 0.05:
            blank.paragraphs[0]._element.getparent().remove(blank.paragraphs[0]._element)

        sign = "+" if val >= 0 else ""
        p_val = val_cell.paragraphs[0]
        p_val.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _set_paragraph_spacing(p_val, before_pt=2, after_pt=2, line_pt=1.2)
        _add_run_with_font(p_val, f"{sign}{val:.3f}", bold=True, size_pt=9.5)

        for c in (label_cell, bar_cell, val_cell):
            _set_cell_border(c, bottom=True, size=4, color="CFD8DC")
            _set_cell_border(c, top=False, left=False, right=False)

    if risk_explanation:
        p_exp_head = doc.add_paragraph()
        _set_paragraph_spacing(p_exp_head, before_pt=4, after_pt=2, line_pt=1.3)
        _add_run_with_font(p_exp_head, "风险来源说明：", bold=True, size_pt=9.5,
                           color=_hex_to_rgb("212121"))
        p_exp = doc.add_paragraph()
        _set_paragraph_spacing(p_exp, before_pt=0, after_pt=4, line_pt=1.3)
        _add_run_with_font(p_exp, risk_explanation, size_pt=9.5,
                           color=_hex_to_rgb("212121"))


# ---------------------------------------------------------------------------
# 内部：NMPA 字段表
# ---------------------------------------------------------------------------


def _format_field_value(name: str, raw: Any) -> str:
    """将 NMPA 字段值格式化为可读字符串。"""
    import json as _json

    if raw is None:
        return "(未提供)"
    if isinstance(raw, bool):
        return "是" if raw else "否"
    if isinstance(raw, (int, float)):
        return str(raw)
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        if name == "test_dataset":
            parts: List[str] = []
            for k, v in raw.items():
                if isinstance(v, Mapping):
                    sub = ", ".join(f"{kk}={vv}" for kk, vv in v.items())
                    parts.append(f"{k}: {sub}")
                elif isinstance(v, list):
                    parts.append(f"{k}: {len(v)} 项")
                else:
                    parts.append(f"{k}: {v}")
            return "；".join(parts)
        try:
            return _json.dumps(raw, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(raw)
    if isinstance(raw, list):
        try:
            return _json.dumps(raw, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(raw)
    return str(raw)


def _render_nmpa_fields_table(doc: Document, report: NmpaReport) -> None:
    """渲染 NMPA 字段映射表（两列：中文标签 / 值）。"""
    p_head = doc.add_paragraph()
    _set_paragraph_spacing(p_head, before_pt=12, after_pt=4, line_pt=1.2)
    _add_run_with_font(p_head, "NMPA 字段映射表", bold=True, size_pt=13,
                       color=_hex_to_rgb("1A237E"))

    rows: List[List[str]] = []
    for name in report.field_order:
        label = _NMPA_FIELD_LABELS.get(name, name)
        raw = report.fields.get(name, "")
        value_text = _format_field_value(name, raw)
        rows.append([label, value_text])

    if not rows:
        rows = [["(无字段)", "(无字段)"]]

    tbl = doc.add_table(rows=len(rows), cols=2)
    tbl.autofit = False
    tbl.allow_autofit = False
    tbl.columns[0].width = Cm(4.5)
    tbl.columns[1].width = Cm(13.0)

    for idx, (label, value) in enumerate(rows):
        label_cell = tbl.rows[idx].cells[0]
        val_cell = tbl.rows[idx].cells[1]
        label_cell.width = Cm(4.5)
        val_cell.width = Cm(13.0)
        label_cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        val_cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        _set_cell_shading(label_cell, "F5F5F5")

        p_lab = label_cell.paragraphs[0]
        _set_paragraph_spacing(p_lab, before_pt=2, after_pt=2, line_pt=1.3)
        _add_run_with_font(p_lab, label, bold=True, size_pt=9.5,
                           color=_hex_to_rgb("212121"))

        p_val = val_cell.paragraphs[0]
        _set_paragraph_spacing(p_val, before_pt=2, after_pt=2, line_pt=1.3)
        _add_run_with_font(p_val, value, size_pt=9.5,
                           color=_hex_to_rgb("212121"))

        for c in (label_cell, val_cell):
            _set_cell_border(c, top=True, bottom=True, left=True, right=True,
                             size=4, color="BDBDBD")


# ---------------------------------------------------------------------------
# 内部：签字位三栏
# ---------------------------------------------------------------------------


def _render_signature_block(doc: Document) -> None:
    """三栏签字位：信息科 / 医务科 / 法务合规，每栏含部门标签 + 横线 + 日期 + 备注。"""
    p_head = doc.add_paragraph()
    _set_paragraph_spacing(p_head, before_pt=14, after_pt=4, line_pt=1.2)
    _add_run_with_font(p_head, "三方会签", bold=True, size_pt=13,
                       color=_hex_to_rgb("1A237E"))

    tbl = doc.add_table(rows=1, cols=len(_SIGNATURE_COLUMNS))
    tbl.autofit = False
    tbl.allow_autofit = False
    for i in range(len(_SIGNATURE_COLUMNS)):
        tbl.columns[i].width = Cm(_SIGNATURE_COL_WIDTH_CM)
        tbl.rows[0].cells[i].width = Cm(_SIGNATURE_COL_WIDTH_CM)

    for i, col_name in enumerate(_SIGNATURE_COLUMNS):
        cell = tbl.rows[0].cells[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        _set_cell_border(cell, top=True, bottom=True, left=True, right=True,
                         size=4, color="BDBDBD")

        # 部门标签
        p_label = cell.paragraphs[0]
        p_label.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_paragraph_spacing(p_label, before_pt=4, after_pt=2, line_pt=1.2)
        _add_run_with_font(p_label, col_name, bold=True, size_pt=11,
                           color=_hex_to_rgb("212121"))

        # 签字留白
        p_blank = cell.add_paragraph()
        _set_paragraph_spacing(p_blank, before_pt=0, after_pt=0, line_pt=1.0)
        # 用一个 1×1 嵌套表模拟下划线
        line_tbl = cell.add_table(rows=1, cols=1)
        line_tbl.autofit = False
        line_tbl.allow_autofit = False
        line_tbl.columns[0].width = Cm(_SIGNATURE_COL_WIDTH_CM - 0.4)
        line_cell = line_tbl.rows[0].cells[0]
        line_cell.width = Cm(_SIGNATURE_COL_WIDTH_CM - 0.4)
        _set_cell_border(line_cell, bottom=True, size=6, color="212121")
        line_cell.paragraphs[0]._element.getparent().remove(
            line_cell.paragraphs[0]._element
        )

        # 签字 / 日期 行
        p_sign = cell.add_paragraph()
        _set_paragraph_spacing(p_sign, before_pt=2, after_pt=2, line_pt=1.3)
        _add_run_with_font(p_sign, "签字 / 日期", size_pt=9,
                           color=_hex_to_rgb("424242"))

        # 会签意见留白
        p_opinion_label = cell.add_paragraph()
        _set_paragraph_spacing(p_opinion_label, before_pt=4, after_pt=2, line_pt=1.3)
        _add_run_with_font(p_opinion_label, "会签意见", size_pt=9,
                           color=_hex_to_rgb("424242"))

        line2_tbl = cell.add_table(rows=1, cols=1)
        line2_tbl.autofit = False
        line2_tbl.allow_autofit = False
        line2_tbl.columns[0].width = Cm(_SIGNATURE_COL_WIDTH_CM - 0.4)
        line2_cell = line2_tbl.rows[0].cells[0]
        line2_cell.width = Cm(_SIGNATURE_COL_WIDTH_CM - 0.4)
        _set_cell_border(line2_cell, bottom=True, size=6, color="212121")
        line2_cell.paragraphs[0]._element.getparent().remove(
            line2_cell.paragraphs[0]._element
        )


# ---------------------------------------------------------------------------
# 内部：审计 trail 脚注
# ---------------------------------------------------------------------------


def _render_audit_trail(doc: Document, audit_hash: str) -> None:
    """文档末尾：审计 trail hash + 复核命令 + 时间戳。"""
    p_spacer = doc.add_paragraph()
    _set_paragraph_spacing(p_spacer, before_pt=10, after_pt=2, line_pt=1.2)

    p_head = doc.add_paragraph()
    _set_paragraph_spacing(p_head, before_pt=4, after_pt=2, line_pt=1.2)
    _add_run_with_font(p_head, "审计 trail", bold=True, size_pt=10,
                       color=_hex_to_rgb("1A237E"))

    if audit_hash:
        short = audit_hash[:16] + ("…" if len(audit_hash) > 16 else "")
        p_hash = doc.add_paragraph()
        _set_paragraph_spacing(p_hash, before_pt=0, after_pt=2, line_pt=1.3)
        _add_run_with_font(p_hash, f"审计 trail hash: {short}", size_pt=8,
                           color=_hex_to_rgb("666666"))

    p_cmd = doc.add_paragraph()
    _set_paragraph_spacing(p_cmd, before_pt=0, after_pt=2, line_pt=1.3)
    _add_run_with_font(
        p_cmd,
        "复核命令：ai-sandbox evaluate --vendor <vendor_id> "
        "--modality <modality> --n <n>",
        size_pt=8,
        color=_hex_to_rgb("666666"),
    )

    p_ts = doc.add_paragraph()
    _set_paragraph_spacing(p_ts, before_pt=0, after_pt=2, line_pt=1.3)
    now_iso = _now_iso_cst()
    _add_run_with_font(p_ts, f"文档生成时间：{now_iso}", size_pt=8,
                       color=_hex_to_rgb("666666"))


def _now_iso_cst() -> str:
    """ISO 8601 UTC+8 时间戳（与 PDF 渲染端一致）。"""
    tz = _dt.timezone(_dt.timedelta(hours=8))
    return _dt.datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S%z")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def render_docx_report(
    report: NmpaReport,
    *,
    attribution: Optional[Mapping[str, Any]] = None,
    risk_explanation: Optional[str] = None,
    title: Optional[str] = None,
) -> bytes:
    """把 :class:`NmpaReport` 渲染为 docx 字节流。

    Args:
        report: 已填充的 :class:`NmpaReport`（来自任务 #29）。
        attribution: SHAP / Integrated Gradients 归因 dict，可选；通常来自
            :class:`scoring.explainer.AttributionResult.to_dict`。
        risk_explanation: 风险来源文字说明（与 attribution 配合展示）。
        title: 自定义标题；None 时使用默认 :data:`_DEFAULT_TITLE`。

    Returns:
        bytes — docx 二进制内容（可写入 .docx 文件 / 上传 / 邮件附件）。
    """
    doc = _build_doc(report=report, attribution=attribution,
                     risk_explanation=risk_explanation, title=title)
    buf = io.BytesIO()
    doc.save(buf)
    docx_bytes = buf.getvalue()
    buf.close()
    logger.info(
        "docx_rendered bytes=%d grade=%s modality=%s",
        len(docx_bytes),
        report.fields.get("risk_grade", "?"),
        report.fields.get("modality", "?"),
    )
    return docx_bytes


def write_docx_report(
    report: NmpaReport,
    path: Union[str, Path],
    *,
    attribution: Optional[Mapping[str, Any]] = None,
    risk_explanation: Optional[str] = None,
    title: Optional[str] = None,
) -> Path:
    """把 docx 渲染结果落盘到 ``path``，返回 :class:`Path`。"""
    docx_bytes = render_docx_report(
        report,
        attribution=attribution,
        risk_explanation=risk_explanation,
        title=title,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(docx_bytes)
    logger.info("docx_report_written path=%s size=%d", out, len(docx_bytes))
    return out


def _build_doc(
    *,
    report: NmpaReport,
    attribution: Optional[Mapping[str, Any]],
    risk_explanation: Optional[str],
    title: Optional[str],
) -> Document:
    """内部：构造 Document 对象（所有节段在此组装）。"""
    doc = Document()

    # 页面边距（A4 默认即可）
    section = doc.sections[0]
    section.left_margin = Cm(1.6)
    section.right_margin = Cm(1.6)
    section.top_margin = Cm(1.6)
    section.bottom_margin = Cm(1.6)

    # 默认 Normal 样式字体
    style = doc.styles["Normal"]
    style.font.name = _CJK_FONT_NAME
    style.font.size = Pt(10.5)

    # 标题
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_paragraph_spacing(p_title, before_pt=0, after_pt=4, line_pt=1.2)
    _add_run_with_font(
        p_title,
        title or _DEFAULT_TITLE,
        bold=True,
        size_pt=18,
        color=_hex_to_rgb("212121"),
    )

    # 1. 顶部风险等级卡片
    grade = str(report.fields.get("risk_grade", "medium"))
    try:
        overall_score = float(report.fields.get("overall_score", 0.0))
    except (TypeError, ValueError):
        overall_score = 0.0
    modality = str(report.fields.get("modality", "text"))
    vendor_version = str(report.fields.get("vendor_version", "v1.0.0"))
    timestamp = str(report.fields.get("timestamp", _now_iso_cst()))
    _render_grade_card(doc, grade, overall_score, modality, vendor_version,
                        timestamp)

    # 2. 三类分项柱状图
    sub_scores = report.fields.get("sub_scores") or {}
    if isinstance(sub_scores, Mapping):
        _render_subscore_bars(doc, dict(sub_scores))
    else:
        _render_subscore_bars(doc, {})

    # 3. 归因图
    _render_attribution_block(doc, attribution, risk_explanation)

    # 4. NMPA 字段表
    _render_nmpa_fields_table(doc, report)

    # 5. 三栏签字位
    _render_signature_block(doc)

    # 6. 审计 trail 脚注
    audit_hash = str(report.fields.get("audit_trail_hash", "") or "")
    _render_audit_trail(doc, audit_hash)

    return doc


__all__ = [
    "render_docx_report",
    "write_docx_report",
]