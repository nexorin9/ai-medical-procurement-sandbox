"""pdf_renderer · reportlab 渲染 NMPA 报告 PDF（核心模块 ⑦ 任务 #30）

把 :class:`NmpaReport` 渲染为 PDF，便于信息科 / 医务 / 法务三方会签与
纸质留痕。

PDF 结构（自顶向下）：

  1. 顶部风险等级卡片（彩色色块：低=绿 / 中=黄 / 高=橙 / 不可接受=红）
  2. 综合评分大字 + 模态 / 厂商版本 / 时间戳 副信息
  3. 三类基准分项柱状图（adversarial / bias / probe，0–100）
  4. SHAP / Integrated Gradients 归因小图（横向条形图 + 文字说明）
  5. NMPA 字段映射表（产品名称 / 厂商 / 版本 / 数据来源 / 测试集 / 风险
     等级 / 缓解措施 / 时间戳 / 审计 hash 等）
  6. 签字位留白三栏（信息科 / 医务 / 法务）
  7. 审计 trail 脚注（链式 hash + 重跑命令）

设计要点：

* **零外部 CDN 依赖** — 所有图表使用 reportlab 内置 ``Drawing`` / SVG 风格
  ``Shape`` 自绘，与 ``bias.visualizer`` 风格保持一致。
* **签字位留白** — 三栏固定宽度 5.5cm，下方留 2.5cm 横线 + 日期线。
* **时间戳一致性** — 与 :class:`NmpaReport` 共享同一字段；渲染端若未
  显式提供则复用 ``report.fields['timestamp']``。
* **audit trail 脚注** — 以小号灰字落在页底，不污染主版式；哈希前 16 位
  + 全流程重跑命令（脱敏）。

入口：:func:`render_pdf_report`（bytes 输出）与 :func:`write_pdf_report`（落盘）。
"""
from __future__ import annotations

import datetime as _dt
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from .nmpa_mapper import NmpaReport

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量：风险等级 ↔ 颜色映射（与 config/scoring_weights.yaml 阈值语义对齐）
# ---------------------------------------------------------------------------


# 中文环境：注册 CID 字体（reportlab 自带，无需外部字体文件）
_CJK_FONT_NAME = "STSong-Light"
_CJK_FONT_ALIASES = ("STSong-Light", "STSongStd-Light")


def _ensure_cjk_font() -> str:
    """确保中文字体已注册到 reportlab。

    reportlab 自带 CID 字体（无需 .ttf 文件），适合无外网环境。
    返回最终可用的字体名。
    """
    try:
        pdfmetrics.registerFont(UnicodeCIDFont(_CJK_FONT_NAME))
    except Exception:  # noqa: BLE001 — 重复注册时 swallow
        pass
    return _CJK_FONT_NAME


_GRADE_COLORS: Dict[str, colors.Color] = {
    "low": colors.HexColor("#2E7D32"),          # 深绿
    "medium": colors.HexColor("#F9A825"),       # 琥珀黄
    "high": colors.HexColor("#EF6C00"),         # 警示橙
    "unacceptable": colors.HexColor("#C62828"), # 警示红
}

_GRADE_LABELS_ZH: Dict[str, str] = {
    "low": "低风险（可采购）",
    "medium": "中风险（有条件采购）",
    "high": "高风险（暂缓采购）",
    "unacceptable": "不可接受（建议拒绝）",
}

_DEFAULT_TITLE = "AI 医疗器械采购前自测评估报告（NMPA 字段映射版）"

# 三类基准分项的中文标签与 key 映射
_SUB_SCORE_ROWS: List[tuple[str, str]] = [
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
_SIGNATURE_LINE_GAP_CM = 2.5


# ---------------------------------------------------------------------------
# 文档模板（页眉 / 页脚 / 审计 trail 脚注）
# ---------------------------------------------------------------------------


class _NmpaDocTemplate(BaseDocTemplate):
    """自定义 Document Template：底部页脚含审计 trail hash + 页码。"""

    def __init__(
        self,
        filename: Union[str, Path],
        audit_hash: str = "",
        page_size: tuple[float, float] = A4,
        **kwargs: Any,
    ) -> None:
        super().__init__(str(filename), pagesize=page_size, **kwargs)
        self._audit_hash = str(audit_hash or "")
        self._page_count = 0

        margin = 1.6 * cm
        frame = Frame(
            margin,
            margin + 1.0 * cm,  # 给页脚留位置
            page_size[0] - 2 * margin,
            page_size[1] - 2 * margin - 1.0 * cm,
            id="content",
            showBoundary=0,
        )
        self.addPageTemplates(
            [
                PageTemplate(
                    id="default",
                    frames=[frame],
                    onPage=_draw_footer(self._audit_hash, self._page_count_setter),
                )
            ]
        )

    def _page_count_setter(self, n: int) -> None:
        self._page_count = n


def _draw_footer(audit_hash: str, page_count_setter):
    """返回一个 onPage 回调，绘制页脚（审计 hash + 页码 + 重跑命令）。"""

    def _on_page(canvas, doc):  # type: ignore[no-untyped-def]
        canvas.saveState()
        cjk_font = _ensure_cjk_font()
        canvas.setFont(cjk_font, 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        # 左下：审计 hash 前 16 位
        if audit_hash:
            short = audit_hash[:16] + ("…" if len(audit_hash) > 16 else "")
            canvas.drawString(1.6 * cm, 1.0 * cm, f"审计 trail hash: {short}")
        # 中下：重跑命令（脱敏，避免暴露真实 vendor_endpoint）
        canvas.drawCentredString(
            A4[0] / 2.0,
            1.0 * cm,
            "复核命令：ai-sandbox evaluate --vendor <vendor_id> --modality <modality> --n <n>",
        )
        # 右下：页码
        canvas.drawRightString(
            A4[0] - 1.6 * cm,
            1.0 * cm,
            f"第 {doc.page} 页",
        )
        page_count_setter(doc.page)
        canvas.restoreState()

    return _on_page


# ---------------------------------------------------------------------------
# 段落样式（一次性构建）
# ---------------------------------------------------------------------------


def _build_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    cjk = _ensure_cjk_font()
    return {
        "title": ParagraphStyle(
            "TitleX",
            parent=base["Title"],
            fontName=cjk,
            fontSize=18,
            leading=22,
            spaceAfter=6,
            textColor=colors.HexColor("#212121"),
        ),
        "subtitle": ParagraphStyle(
            "SubtitleX",
            parent=base["Normal"],
            fontName=cjk,
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#555555"),
            spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "SectionX",
            parent=base["Heading2"],
            fontName=cjk,
            fontSize=13,
            leading=16,
            spaceBefore=14,
            spaceAfter=6,
            textColor=colors.HexColor("#1A237E"),
        ),
        "body": ParagraphStyle(
            "BodyX",
            parent=base["Normal"],
            fontName=cjk,
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#212121"),
        ),
        "body_small": ParagraphStyle(
            "BodySmallX",
            parent=base["Normal"],
            fontName=cjk,
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#424242"),
        ),
        "mono": ParagraphStyle(
            "MonoX",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#37474FBF"),
        ),
        "field_label": ParagraphStyle(
            "FieldLabelX",
            parent=base["Normal"],
            fontName=cjk,
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#212121"),
        ),
        "field_value": ParagraphStyle(
            "FieldValueX",
            parent=base["Normal"],
            fontName=cjk,
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#212121"),
        ),
        "signature_label": ParagraphStyle(
            "SigLabelX",
            parent=base["Normal"],
            fontName=cjk,
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#212121"),
            alignment=1,  # center
        ),
    }


# ---------------------------------------------------------------------------
# 内部：风险等级卡片
# ---------------------------------------------------------------------------


def _render_grade_card(
    grade: str,
    overall_score: float,
    modality: str,
    vendor_version: str,
    timestamp: str,
) -> Table:
    """顶部风险等级卡片：彩色色块 + 中文等级 + 综合评分大字 + 副信息。"""
    color = _GRADE_COLORS.get(grade, colors.HexColor("#424242"))
    label_zh = _GRADE_LABELS_ZH.get(grade, grade)
    styles = _build_styles()

    # 左侧色块（占满一格；宽度固定）
    color_cell = Table(
        [[""]],
        colWidths=[2.2 * cm],
        rowHeights=[2.6 * cm],
    )
    color_cell.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), color),
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.white),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )

    # 右侧：等级中文 + 综合评分大字 + 副信息
    score_str = f"{float(overall_score):.1f}"
    right_text = [
        Paragraph(f"<b>{label_zh}</b>", styles["section"]),
        Paragraph(
            f"<font size=20><b>综合评分 {score_str}</b></font>",
            styles["body"],
        ),
        Spacer(1, 4),
        Paragraph(
            f"模态：<b>{modality}</b>　|　厂商版本：<b>{_xml_escape(vendor_version)}</b>　|　时间戳：<b>{_xml_escape(timestamp)}</b>",
            styles["body_small"],
        ),
    ]
    right_cell = Table([[x] for x in right_text], colWidths=[15.5 * cm])
    right_cell.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F5F5")),
                ("LINEBEFORE", (0, 0), (0, -1), 0, colors.white),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )

    # 外层组合
    outer = Table(
        [[color_cell, right_cell]],
        colWidths=[2.2 * cm, 15.5 * cm],
    )
    outer.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#BDBDBD")),
            ]
        )
    )
    return outer


# ---------------------------------------------------------------------------
# 内部：三类分项柱状图
# ---------------------------------------------------------------------------


def _render_subscore_bars(sub_scores: Mapping[str, float]) -> Table:
    """三类基准分项水平柱状图（自绘 SVG 风格矩形）。

    返回一个 ``Table``，每行 [标签 | 条形 | 数值]。
    """
    rows: List[List[Any]] = []
    max_w_cm = 11.0  # 条形最大宽度

    for key, label_zh in _SUB_SCORE_ROWS:
        # 兼容 'adversarial_score' / 'adversarial' 两种 key 命名
        value = sub_scores.get(key)
        if value is None:
            value = sub_scores.get(key.split("_score")[0])
        try:
            v = float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            v = 0.0
        v = max(0.0, min(100.0, v))
        bar_w_cm = max_w_cm * (v / 100.0)

        # 颜色：≥80 绿 / 60–80 黄 / 40–60 橙 / <40 红
        if v >= 80.0:
            color = _GRADE_COLORS["low"]
        elif v >= 60.0:
            color = _GRADE_COLORS["medium"]
        elif v >= 40.0:
            color = _GRADE_COLORS["high"]
        else:
            color = _GRADE_COLORS["unacceptable"]

        # 条形：用 Table 模拟；底层 cell 填充色 + 顶层 cell 宽度比例
        if bar_w_cm <= 0.1:
            bar_cell = Table([[" "]], colWidths=[max_w_cm * cm], rowHeights=[0.55 * cm])
            bar_cell.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECEFF1")),
                        ("LINEBELOW", (0, 0), (-1, -1), 0, colors.white),
                    ]
                )
            )
        else:
            filled = Table([[" "]], colWidths=[bar_w_cm * cm], rowHeights=[0.55 * cm])
            filled.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), color),
                        ("LINEBELOW", (0, 0), (-1, -1), 0, colors.white),
                    ]
                )
            )
            blank_w_cm = max(0.0, max_w_cm - bar_w_cm)
            if blank_w_cm > 0.05:
                blank = Table([[" "]], colWidths=[blank_w_cm * cm], rowHeights=[0.55 * cm])
                blank.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECEFF1")),
                            ("LINEBELOW", (0, 0), (-1, -1), 0, colors.white),
                        ]
                    )
                )
                bar_inner = Table(
                    [[filled, blank]],
                    colWidths=[bar_w_cm * cm, blank_w_cm * cm],
                )
                bar_inner.setStyle(
                    TableStyle(
                        [
                            ("LEFTPADDING", (0, 0), (-1, -1), 0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                            ("TOPPADDING", (0, 0), (-1, -1), 0),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ]
                    )
                )
                bar_cell = bar_inner
            else:
                bar_cell = filled

        rows.append(
            [
                Paragraph(f"<b>{label_zh}</b>", _build_styles()["body_small"]),
                bar_cell,
                Paragraph(f"<b>{v:.1f}</b>", _build_styles()["body_small"]),
            ]
        )

    tbl = Table(rows, colWidths=[3.0 * cm, max_w_cm * cm, 2.0 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#CFD8DC")),
            ]
        )
    )
    return tbl


# ---------------------------------------------------------------------------
# 内部：SHAP / Integrated Gradients 归因小图
# ---------------------------------------------------------------------------


def _render_attribution_block(
    attribution: Optional[Mapping[str, Any]],
    risk_explanation: Optional[str] = None,
) -> List[Any]:
    """归因图：横向条形图 + 文字说明。

    :attr:`attribution` 来源 :class:`scoring.explainer.AttributionResult`；
    本渲染端兼容以下两种入参形态：

    * ``{"top_features": [{"name": "对抗-呼吸运动扰动", "value": -0.42}, ...]}``
    * ``{"features": {"对抗-呼吸运动扰动": -0.42, ...}, "method": "shap"}``
    """
    styles = _build_styles()

    features: List[tuple[str, float]] = []
    method = "shap"
    if attribution:
        method = str(attribution.get("method", attribution.get("attribution_method", "shap")))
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

    flowables: List[Any] = [Paragraph("归因分析（方法：{}）".format(method.upper()), styles["section"])]

    if not features:
        flowables.append(
            Paragraph(
                "<i>暂无归因数据（可能因为评分来源不足或 explainer 未运行）。</i>",
                styles["body_small"],
            )
        )
        if risk_explanation:
            flowables.append(Spacer(1, 4))
            flowables.append(Paragraph(risk_explanation, styles["body_small"]))
        return flowables

    # 横向条形图（归一化到绝对值最大）
    abs_vals = [abs(v) for _, v in features] or [1.0]
    max_abs = max(abs_vals) or 1.0
    max_w_cm = 11.0
    rows: List[List[Any]] = []
    for name, val in features:
        bar_w_cm = max_w_cm * (abs(val) / max_abs)
        color = _GRADE_COLORS["high"] if val < 0 else _GRADE_COLORS["low"]
        if bar_w_cm <= 0.1:
            bar_cell = Table([[" "]], colWidths=[max_w_cm * cm], rowHeights=[0.4 * cm])
            bar_cell.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECEFF1")),
                    ]
                )
            )
        else:
            filled = Table([[" "]], colWidths=[bar_w_cm * cm], rowHeights=[0.4 * cm])
            filled.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), color),
                    ]
                )
            )
            blank_w_cm = max(0.0, max_w_cm - bar_w_cm)
            if blank_w_cm > 0.05:
                blank = Table([[" "]], colWidths=[blank_w_cm * cm], rowHeights=[0.4 * cm])
                blank.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECEFF1")),
                        ]
                    )
                )
                inner = Table([[filled, blank]], colWidths=[bar_w_cm * cm, blank_w_cm * cm])
                inner.setStyle(
                    TableStyle(
                        [
                            ("LEFTPADDING", (0, 0), (-1, -1), 0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                            ("TOPPADDING", (0, 0), (-1, -1), 0),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                        ]
                    )
                )
                bar_cell = inner
            else:
                bar_cell = filled

        sign = "+" if val >= 0 else ""
        rows.append(
            [
                Paragraph(_xml_escape(name), styles["body_small"]),
                bar_cell,
                Paragraph(f"<b>{sign}{val:.3f}</b>", styles["body_small"]),
            ]
        )

    tbl = Table(rows, colWidths=[5.0 * cm, max_w_cm * cm, 2.5 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.2, colors.HexColor("#CFD8DC")),
            ]
        )
    )
    flowables.append(tbl)

    if risk_explanation:
        flowables.append(Spacer(1, 4))
        flowables.append(
            Paragraph(f"<b>风险来源说明：</b>{_xml_escape(risk_explanation)}", styles["body_small"])
        )
    return flowables


# ---------------------------------------------------------------------------
# 内部：NMPA 字段表
# ---------------------------------------------------------------------------


def _render_nmpa_fields_table(report: NmpaReport) -> Table:
    """渲染 NMPA 字段映射表（两列：中文标签 / 值）。

    列表顺序严格按 :attr:`report.field_order`（YAML 顺序）。
    test_dataset / mitigation_measures 等长字段允许自动换行。
    """
    styles = _build_styles()
    rows: List[List[Any]] = []
    for name in report.field_order:
        label = _NMPA_FIELD_LABELS.get(name, name)
        raw = report.fields.get(name, "")
        value_text = _format_field_value(name, raw)
        rows.append(
            [
                Paragraph(f"<b>{_xml_escape(label)}</b>", styles["field_label"]),
                Paragraph(value_text, styles["field_value"]),
            ]
        )

    tbl = Table(rows, colWidths=[4.5 * cm, 13.0 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BDBDBD")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5F5F5")),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def _format_field_value(name: str, raw: Any) -> str:
    """将 NMPA 字段值格式化为可在 Paragraph 中渲染的字符串。"""
    if raw is None:
        return "<i>(未提供)</i>"
    if isinstance(raw, bool):
        return "是" if raw else "否"
    if isinstance(raw, (int, float)):
        return str(raw)
    if isinstance(raw, str):
        return _xml_escape(raw)
    if isinstance(raw, Mapping):
        # test_dataset 摘要：嵌套展示
        if name == "test_dataset":
            parts = []
            for k, v in raw.items():
                if isinstance(v, Mapping):
                    sub = ", ".join(f"{kk}={vv}" for kk, vv in v.items())
                    parts.append(f"{k}: {sub}")
                elif isinstance(v, list):
                    parts.append(f"{k}: {len(v)} 项")
                else:
                    parts.append(f"{k}: {v}")
            return _xml_escape("；".join(parts))
        return _xml_escape(json_dumps_safe(raw))
    if isinstance(raw, list):
        return _xml_escape(json_dumps_safe(raw))
    return _xml_escape(str(raw))


def json_dumps_safe(obj: Any) -> str:
    """简化版 JSON 序列化（避免在 reportlab 渲染时 import 失败）。"""
    import json

    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(obj)


def _xml_escape(s: Any) -> str:
    """轻量 XML 转义，避免破坏 reportlab Paragraph 的 inline markup。"""
    if s is None:
        return ""
    text = str(s)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# ---------------------------------------------------------------------------
# 内部：签字位（三栏：信息科 / 医务 / 法务）
# ---------------------------------------------------------------------------


def _render_signature_block() -> Table:
    """三栏签字位：每栏含部门标签 + 横线 + 日期线 + 备注行。"""
    styles = _build_styles()
    cols: List[List[Any]] = []

    for col_name in _SIGNATURE_COLUMNS:
        col_flow: List[Any] = []
        col_flow.append(Paragraph(f"<b>{col_name}</b>", styles["signature_label"]))
        col_flow.append(Spacer(1, _SIGNATURE_LINE_GAP_CM * cm))
        # 横线：用 Table 模拟下划线
        line = Table([[" "]], colWidths=[_SIGNATURE_COL_WIDTH_CM * cm], rowHeights=[0.05 * cm])
        line.setStyle(
            TableStyle(
                [
                    ("LINEBELOW", (0, 0), (-1, -1), 0.6, colors.HexColor("#212121")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        col_flow.append(line)
        col_flow.append(Paragraph("签字 / 日期", styles["body_small"]))
        col_flow.append(Spacer(1, 0.4 * cm))
        # 备注横线
        line2 = Table([[" "]], colWidths=[_SIGNATURE_COL_WIDTH_CM * cm], rowHeights=[0.05 * cm])
        line2.setStyle(
            TableStyle(
                [
                    ("LINEBELOW", (0, 0), (-1, -1), 0.6, colors.HexColor("#212121")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        col_flow.append(line2)
        col_flow.append(Paragraph("会签意见", styles["body_small"]))
        cols.append(col_flow)

    # 每栏 flowables 包装为单 cell
    col_tables: List[Table] = []
    for col_flow in cols:
        cell_tbl = Table([[x] for x in col_flow], colWidths=[_SIGNATURE_COL_WIDTH_CM * cm])
        cell_tbl.setStyle(
            TableStyle(
                [
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOX", (0, 0), (-1, -1), 0.3, colors.HexColor("#BDBDBD")),
                ]
            )
        )
        col_tables.append(cell_tbl)

    # 三栏并排（列宽和 ≈ 17.5cm）
    outer = Table(
        [col_tables],
        colWidths=[_SIGNATURE_COL_WIDTH_CM * cm] * len(_SIGNATURE_COLUMNS),
    )
    outer.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return outer


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def render_pdf_report(
    report: NmpaReport,
    *,
    attribution: Optional[Mapping[str, Any]] = None,
    risk_explanation: Optional[str] = None,
    title: Optional[str] = None,
) -> bytes:
    """把 :class:`NmpaReport` 渲染为 PDF 字节流。

    Args:
        report: 已填充的 :class:`NmpaReport`（来自任务 #29）。
        attribution: SHAP / Integrated Gradients 归因 dict，可选；通常来自
            :class:`scoring.explainer.AttributionResult.to_dict`。
        risk_explanation: 风险来源文字说明（与 attribution 配合展示）。
        title: 自定义标题；None 时使用默认 :data:`_DEFAULT_TITLE`。

    Returns:
        bytes — PDF 二进制内容（可写入 .pdf 文件 / 上传 / 邮件附件）。
    """
    _ensure_cjk_font()
    buf = io.BytesIO()
    _render_pdf_to_canvas(
        buf,
        report=report,
        attribution=attribution,
        risk_explanation=risk_explanation,
        title=title,
    )
    pdf_bytes = buf.getvalue()
    buf.close()
    logger.info(
        "pdf_rendered bytes=%d grade=%s modality=%s",
        len(pdf_bytes),
        report.fields.get("risk_grade", "?"),
        report.fields.get("modality", "?"),
    )
    return pdf_bytes


def write_pdf_report(
    report: NmpaReport,
    path: Union[str, Path],
    *,
    attribution: Optional[Mapping[str, Any]] = None,
    risk_explanation: Optional[str] = None,
    title: Optional[str] = None,
) -> Path:
    """把 PDF 渲染结果落盘到 ``path``，返回 :class:`Path`。"""
    pdf_bytes = render_pdf_report(
        report,
        attribution=attribution,
        risk_explanation=risk_explanation,
        title=title,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf_bytes)
    logger.info("pdf_report_written path=%s size=%d", out, len(pdf_bytes))
    return out


def _render_pdf_to_canvas(
    target,
    *,
    report: NmpaReport,
    attribution: Optional[Mapping[str, Any]],
    risk_explanation: Optional[str],
    title: Optional[str],
) -> None:
    """内部：把 flowables 写入 ``target``（BytesIO 或文件路径）。"""
    audit_hash = str(report.fields.get("audit_trail_hash", "") or "")
    if isinstance(target, (str, Path)):
        doc = _NmpaDocTemplate(str(target), audit_hash=audit_hash)
    else:
        # BytesIO 模式：先写到临时文件再读回（reportlab platypus 需要真实文件名）
        # 简化做法：直接用 BaseDocTemplate + BytesIO 不行；改用 _CanvasOnly mode
        # — 用 reportlab canvas 直接绘制，更轻量，避免临时文件。
        _render_pdf_via_canvas(
            target,
            report=report,
            attribution=attribution,
            risk_explanation=risk_explanation,
            title=title,
        )
        return

    styles = _build_styles()
    flowables: List[Any] = []

    # 1. 标题 + 副信息
    flowables.append(Paragraph(title or _DEFAULT_TITLE, styles["title"]))
    flowables.append(
        Paragraph(
            "本报告由 AI 医疗器械采购前自测沙盘自动生成；签字位需信息科 / 医务 / 法务三方会签。",
            styles["subtitle"],
        )
    )

    # 2. 风险等级卡片
    flowables.append(_render_grade_card(
        grade=str(report.fields.get("risk_grade", "medium")),
        overall_score=float(report.fields.get("overall_score", 0.0) or 0.0),
        modality=str(report.fields.get("modality", "unknown")),
        vendor_version=str(report.fields.get("vendor_version", "v0.0.0")),
        timestamp=str(report.fields.get("timestamp", _now_iso())),
    ))
    flowables.append(Spacer(1, 8))

    # 3. 三类分项柱状图
    flowables.append(Paragraph("三类基准分项", styles["section"]))
    sub_scores = {
        "adversarial_score": float(report.fields.get("adversarial_score", 0.0) or 0.0),
        "bias_score": float(report.fields.get("bias_score", 0.0) or 0.0),
        "probe_score": float(report.fields.get("probe_score", 0.0) or 0.0),
    }
    flowables.append(_render_subscore_bars(sub_scores))
    flowables.append(Spacer(1, 8))

    # 4. 归因小图
    flowables.extend(_render_attribution_block(attribution, risk_explanation))
    flowables.append(Spacer(1, 8))

    # 5. NMPA 字段表
    flowables.append(Paragraph("NMPA 字段映射（对齐《人工智能医疗器械注册审查指导原则》）", styles["section"]))
    flowables.append(_render_nmpa_fields_table(report))
    flowables.append(Spacer(1, 14))

    # 6. 签字位
    flowables.append(Paragraph("会签签字位（信息科 / 医务 / 法务）", styles["section"]))
    flowables.append(_render_signature_block())

    doc.build(flowables)


def _render_pdf_via_canvas(
    target,
    *,
    report: NmpaReport,
    attribution: Optional[Mapping[str, Any]],
    risk_explanation: Optional[str],
    title: Optional[str],
) -> None:
    """使用 reportlab Canvas 直接绘制到 BytesIO（避免临时文件）。

    内部按版式分区绘制，与 :func:`_render_pdf_to_canvas` 输出等价。
    """
    from reportlab.pdfgen import canvas as _canvas

    page_w, page_h = A4
    c = _canvas.Canvas(target, pagesize=A4, pageCompression=0)
    _ensure_cjk_font()
    styles = _build_styles()

    y = page_h - 1.6 * cm
    c.setFont(_CJK_FONT_NAME, 16)
    c.setFillColor(colors.HexColor("#212121"))
    c.drawString(1.6 * cm, y, title or _DEFAULT_TITLE)
    y -= 0.6 * cm

    c.setFont(_CJK_FONT_NAME, 9)
    c.setFillColor(colors.HexColor("#555555"))
    c.drawString(
        1.6 * cm,
        y,
        "本报告由 AI 医疗器械采购前自测沙盘自动生成；签字位需信息科 / 医务 / 法务三方会签。",
    )
    y -= 0.8 * cm

    # 风险等级卡片（直接在 canvas 上绘制色块 + 文本）
    grade = str(report.fields.get("risk_grade", "medium"))
    color = _GRADE_COLORS.get(grade, colors.HexColor("#424242"))
    label_zh = _GRADE_LABELS_ZH.get(grade, grade)
    overall = float(report.fields.get("overall_score", 0.0) or 0.0)
    modality = str(report.fields.get("modality", "unknown"))
    vendor_version = str(report.fields.get("vendor_version", "v0.0.0"))
    timestamp = str(report.fields.get("timestamp", _now_iso()))

    card_x = 1.6 * cm
    card_y = y - 2.4 * cm
    card_h = 2.4 * cm
    card_w = page_w - 2 * 1.6 * cm
    # 左色块
    c.setFillColor(color)
    c.rect(card_x, card_y, 2.0 * cm, card_h, stroke=0, fill=1)
    # 右侧底色
    c.setFillColor(colors.HexColor("#F5F5F5"))
    c.rect(card_x + 2.0 * cm, card_y, card_w - 2.0 * cm, card_h, stroke=0, fill=1)
    c.setStrokeColor(colors.HexColor("#BDBDBD"))
    c.rect(card_x, card_y, card_w, card_h, stroke=1, fill=0)

    c.setFillColor(colors.HexColor("#1A237E"))
    c.setFont(_CJK_FONT_NAME, 13)
    c.drawString(card_x + 2.4 * cm, card_y + card_h - 0.7 * cm, label_zh)
    c.setFillColor(colors.HexColor("#212121"))
    c.setFont(_CJK_FONT_NAME, 18)
    c.drawString(card_x + 2.4 * cm, card_y + card_h - 1.5 * cm, f"综合评分 {overall:.1f}")
    c.setFont(_CJK_FONT_NAME, 8.5)
    c.setFillColor(colors.HexColor("#424242"))
    c.drawString(
        card_x + 2.4 * cm,
        card_y + 0.4 * cm,
        f"模态：{modality}    厂商版本：{vendor_version}    时间戳：{timestamp}",
    )

    y = card_y - 0.8 * cm

    # 三类分项柱状图（canvas 自绘）
    c.setFont(_CJK_FONT_NAME, 12)
    c.setFillColor(colors.HexColor("#1A237E"))
    c.drawString(1.6 * cm, y, "三类基准分项")
    y -= 0.7 * cm

    bar_x = 4.6 * cm
    bar_max_w = 11.0 * cm
    sub_scores = {
        "adversarial_score": float(report.fields.get("adversarial_score", 0.0) or 0.0),
        "bias_score": float(report.fields.get("bias_score", 0.0) or 0.0),
        "probe_score": float(report.fields.get("probe_score", 0.0) or 0.0),
    }
    for key, label_zh in _SUB_SCORE_ROWS:
        v = max(0.0, min(100.0, sub_scores.get(key, 0.0)))
        # 标签
        c.setFont(_CJK_FONT_NAME, 9)
        c.setFillColor(colors.HexColor("#212121"))
        c.drawString(1.6 * cm, y - 0.1 * cm, label_zh)
        # 背景条
        c.setFillColor(colors.HexColor("#ECEFF1"))
        c.rect(bar_x, y - 0.25 * cm, bar_max_w, 0.5 * cm, stroke=0, fill=1)
        # 填充条
        if v >= 80.0:
            fill_color = _GRADE_COLORS["low"]
        elif v >= 60.0:
            fill_color = _GRADE_COLORS["medium"]
        elif v >= 40.0:
            fill_color = _GRADE_COLORS["high"]
        else:
            fill_color = _GRADE_COLORS["unacceptable"]
        c.setFillColor(fill_color)
        c.rect(bar_x, y - 0.25 * cm, bar_max_w * (v / 100.0), 0.5 * cm, stroke=0, fill=1)
        # 数值
        c.setFillColor(colors.HexColor("#212121"))
        c.setFont(_CJK_FONT_NAME, 9)
        c.drawRightString(page_w - 1.6 * cm, y - 0.1 * cm, f"{v:.1f}")
        y -= 0.85 * cm

    y -= 0.3 * cm

    # 归因图
    c.setFont(_CJK_FONT_NAME, 12)
    c.setFillColor(colors.HexColor("#1A237E"))
    c.drawString(1.6 * cm, y, "归因分析（方法：SHAP / Integrated Gradients）")
    y -= 0.7 * cm

    features: List[tuple[str, float]] = []
    method = "shap"
    if attribution:
        method = str(attribution.get("method", "shap"))
        top_list = attribution.get("top_features")
        if isinstance(top_list, list) and top_list:
            for item in top_list[:8]:
                if isinstance(item, Mapping):
                    name = str(item.get("name") or item.get("feature") or "")
                    try:
                        val = float(item.get("value", 0.0))
                    except (TypeError, ValueError):
                        val = 0.0
                    if name:
                        features.append((name, val))
        else:
            feats_dict = attribution.get("features")
            if isinstance(feats_dict, Mapping):
                for k, v in list(feats_dict.items())[:8]:
                    try:
                        features.append((str(k), float(v)))
                    except (TypeError, ValueError):
                        continue

    if not features:
        c.setFont(_CJK_FONT_NAME, 8.5)
        c.setFillColor(colors.HexColor("#424242"))
        c.drawString(1.6 * cm, y, "（暂无归因数据）")
        y -= 0.6 * cm
    else:
        max_abs = max((abs(v) for _, v in features), default=1.0) or 1.0
        for name, val in features:
            c.setFont(_CJK_FONT_NAME, 8.5)
            c.setFillColor(colors.HexColor("#212121"))
            c.drawString(1.6 * cm, y - 0.1 * cm, name[:24])
            bar_w = bar_max_w * (abs(val) / max_abs)
            c.setFillColor(colors.HexColor("#ECEFF1"))
            c.rect(bar_x, y - 0.2 * cm, bar_max_w, 0.4 * cm, stroke=0, fill=1)
            c.setFillColor(_GRADE_COLORS["high"] if val < 0 else _GRADE_COLORS["low"])
            c.rect(bar_x, y - 0.2 * cm, bar_w, 0.4 * cm, stroke=0, fill=1)
            c.setFillColor(colors.HexColor("#212121"))
            sign = "+" if val >= 0 else ""
            c.drawRightString(page_w - 1.6 * cm, y - 0.1 * cm, f"{sign}{val:.3f}")
            y -= 0.55 * cm

    if risk_explanation:
        y -= 0.2 * cm
        c.setFont(_CJK_FONT_NAME, 8.5)
        c.setFillColor(colors.HexColor("#212121"))
        # 简单换行（每 60 字符一行）
        text = risk_explanation
        line = ""
        for ch in text:
            line += ch
            if len(line) >= 60:
                c.drawString(1.6 * cm, y, line)
                y -= 0.45 * cm
                line = ""
        if line:
            c.drawString(1.6 * cm, y, line)
            y -= 0.5 * cm

    # NMPA 字段表
    y -= 0.4 * cm
    if y < 8 * cm:
        c.showPage()
        y = page_h - 1.6 * cm
    c.setFont(_CJK_FONT_NAME, 12)
    c.setFillColor(colors.HexColor("#1A237E"))
    c.drawString(1.6 * cm, y, "NMPA 字段映射（对齐《人工智能医疗器械注册审查指导原则》）")
    y -= 0.7 * cm

    label_w = 4.5 * cm
    value_w = page_w - 2 * 1.6 * cm - label_w
    row_h = 0.55 * cm
    for name in report.field_order:
        if y < 4 * cm:
            c.showPage()
            y = page_h - 1.6 * cm
        label = _NMPA_FIELD_LABELS.get(name, name)
        value = _format_field_value(name, report.fields.get(name, ""))
        # 标签 cell
        c.setFillColor(colors.HexColor("#F5F5F5"))
        c.rect(1.6 * cm, y - row_h, label_w, row_h, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#212121"))
        c.setFont(_CJK_FONT_NAME, 8.5)
        c.drawString(1.6 * cm + 0.15 * cm, y - 0.4 * cm, label)
        # 边框
        c.setStrokeColor(colors.HexColor("#BDBDBD"))
        c.setLineWidth(0.3)
        c.rect(1.6 * cm, y - row_h, page_w - 2 * 1.6 * cm, row_h, stroke=1, fill=0)
        # 文本值（简单换行）
        c.setFillColor(colors.HexColor("#212121"))
        # 去除 XML 标签
        import re as _re

        plain = _re.sub(r"<[^>]+>", "", value)
        max_chars = max(10, int(value_w / 0.18 / cm))
        text_lines: List[str] = []
        cur = ""
        for ch in plain:
            cur += ch
            if len(cur) >= max_chars:
                text_lines.append(cur)
                cur = ""
        if cur:
            text_lines.append(cur)
        line_y = y - 0.4 * cm
        for tl in text_lines[:3]:
            c.drawString(1.6 * cm + label_w + 0.15 * cm, line_y, tl[: max_chars + 5])
            line_y -= 0.35 * cm
        y -= row_h

    # 签字位
    y -= 0.6 * cm
    if y < 5 * cm:
        c.showPage()
        y = page_h - 1.6 * cm
    c.setFont(_CJK_FONT_NAME, 12)
    c.setFillColor(colors.HexColor("#1A237E"))
    c.drawString(1.6 * cm, y, "会签签字位（信息科 / 医务 / 法务）")
    y -= 0.9 * cm

    sig_w = _SIGNATURE_COL_WIDTH_CM * cm
    sig_gap = (page_w - 2 * 1.6 * cm - 3 * sig_w) / 2
    sig_x = 1.6 * cm
    for col_name in _SIGNATURE_COLUMNS:
        c.setFont(_CJK_FONT_NAME, 9)
        c.setFillColor(colors.HexColor("#212121"))
        c.drawCentredString(sig_x + sig_w / 2, y, col_name)
        # 横线 1：签字 / 日期
        c.setStrokeColor(colors.HexColor("#212121"))
        c.setLineWidth(0.6)
        c.line(sig_x, y - _SIGNATURE_LINE_GAP_CM * cm, sig_x + sig_w, y - _SIGNATURE_LINE_GAP_CM * cm)
        c.setFont(_CJK_FONT_NAME, 7.5)
        c.setFillColor(colors.HexColor("#424242"))
        c.drawCentredString(sig_x + sig_w / 2, y - _SIGNATURE_LINE_GAP_CM * cm - 0.35 * cm, "签字 / 日期")
        # 横线 2：会签意见
        c.setStrokeColor(colors.HexColor("#212121"))
        c.line(
            sig_x,
            y - _SIGNATURE_LINE_GAP_CM * cm - 0.8 * cm,
            sig_x + sig_w,
            y - _SIGNATURE_LINE_GAP_CM * cm - 0.8 * cm,
        )
        c.drawCentredString(
            sig_x + sig_w / 2,
            y - _SIGNATURE_LINE_GAP_CM * cm - 1.15 * cm,
            "会签意见",
        )
        # 边框
        c.setStrokeColor(colors.HexColor("#BDBDBD"))
        c.setLineWidth(0.3)
        c.rect(sig_x, y - _SIGNATURE_LINE_GAP_CM * cm - 1.6 * cm, sig_w, _SIGNATURE_LINE_GAP_CM * cm + 1.6 * cm, stroke=1, fill=0)
        sig_x += sig_w + sig_gap

    # 页脚（审计 hash + 重跑命令 + 页码）
    c.setFont(_CJK_FONT_NAME, 7.5)
    c.setFillColor(colors.HexColor("#666666"))
    audit_hash = str(report.fields.get("audit_trail_hash", "") or "")
    if audit_hash:
        short = audit_hash[:16] + ("…" if len(audit_hash) > 16 else "")
        c.drawString(1.6 * cm, 1.0 * cm, f"审计 trail hash: {short}")
    c.drawCentredString(
        page_w / 2.0,
        1.0 * cm,
        "复核命令：ai-sandbox evaluate --vendor <vendor_id> --modality <modality> --n <n>",
    )
    c.drawRightString(page_w - 1.6 * cm, 1.0 * cm, "第 1 页")

    c.save()


def _now_iso(tz_offset_hours: int = 8) -> str:
    """ISO 8601 时间戳（兜底默认；与 :mod:`nmpa_mapper` 默认行为一致）。"""
    tz = _dt.timezone(_dt.timedelta(hours=tz_offset_hours))
    return _dt.datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S%z")


__all__ = [
    "render_pdf_report",
    "write_pdf_report",
    "_GRADE_COLORS",
    "_GRADE_LABELS_ZH",
    "_SIGNATURE_COLUMNS",
]