"""renderer · 一页差异说明渲染（模块 ⑨-2）

把 :class:`DiffResult` / :class:`RiskDeltaResult` 渲染为「一页式」差异说明，
供采购评估会签单附件使用：

- **HTML** — Web UI 显示用，单文件自包含（含内嵌 SVG / CSS，无外部 CDN）。
- **docx** — 信息科 / 医务可在 Word 中编辑后归档或打印。

设计要点：

1. **一页式** — 输出控制在单屏可视范围：HTML body 高度自适配；
   docx 单一章节、不分页，便于采购评估委快速对照。
2. **关键字段一目了然** — 顶部风险等级对比 + 中部 per-field diff 表格 +
   底部「v2 新风险维度」卡片区。
3. **新风险维度卡片** — :class:`NewRiskDimension` 按严重度分档（high 红 /
   medium 橙 / low 黄），标题 / 证据 / 源字段 / 建议 全部留痕。
4. **零外部依赖** — HTML 仅内联 SVG / CSS；docx 走 python-docx。
5. **不引入 LLM** — 措辞固定模板，仅做中文字符串拼接；可被审计回溯。
6. **可复现** — 同 DiffResult / RiskDeltaResult 两次渲染字节级一致。

入口：

- :func:`render_diff_html` — 渲染 HTML 字符串。
- :func:`render_diff_docx` — 渲染 docx 字节。
- :func:`write_diff_html` / :func:`write_diff_docx` — 落盘便捷。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .diff_engine import DiffResult, FieldDiff
from .risk_delta import NewRiskDimension, RiskDeltaResult


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 中文标签映射（与 compare 模块 diff_engine / risk_delta 字段对齐）
_FIELD_LABEL_ZH: Dict[str, str] = {
    "overall_score": "综合评分",
    "adversarial_score": "对抗扰动分",
    "bias_score": "公平性分",
    "probe_score": "探针分",
    "vendor_version": "厂商版本",
    "modality": "数据模态",
    "risk_grade": "风险等级",
    "test_sample_size": "测试样本量",
    "audit_trail_hash": "审计 trail 哈希",
    "demographic_parity": "人口统计均等差",
    "equalized_odds": "机会均等差",
    "disparate_impact": "差异影响比",
}

_KIND_LABEL_ZH: Dict[str, str] = {
    "score": "评分",
    "grade": "等级",
    "fairness": "公平性",
    "string": "字符串",
    "other": "其他",
}

_DIRECTION_LABEL_ZH: Dict[str, str] = {
    "higher": "↑ 上升",
    "lower": "↓ 下降",
    "equal": "持平",
    "unchanged": "不变",
    "changed": "变化",
    "unknown": "未知",
}

_SEVERITY_LABEL_ZH: Dict[str, str] = {
    "high": "高",
    "medium": "中",
    "low": "低",
}

_SEVERITY_COLOR: Dict[str, str] = {
    "high": "#C62828",      # 深红
    "medium": "#EF6C00",    # 橙
    "low": "#F9A825",       # 琥珀黄
    "unknown": "#9E9E9E",   # 灰
}

_CATEGORY_LABEL_ZH: Dict[str, str] = {
    "sub_score_collapse": "子分项崩塌",
    "fairness_worsened": "公平性恶化",
    "grade_escalation": "风险等级升级",
    "failure_mode_emerged": "新失败模式",
    "new_edge_flag": "新审计 flag",
    "new_degradation_note": "新降级提示",
    "nmpa_field_change": "NMPA 字段变化",
}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _summary_hash(payload: Mapping[str, Any]) -> str:
    """稳定指纹：sorted-keys JSON → SHA256 截 16 位。"""
    blob = __import__("json").dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _format_value(v: Any) -> str:
    if v is None:
        return "<缺失>"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _format_delta(delta: Optional[float], within: bool) -> str:
    if delta is None:
        return "—"
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.4f}".rstrip("0").rstrip(".") if delta != int(delta) else f"{sign}{int(delta)}"


def _coerce_inputs(
    diff: Optional[DiffResult],
    risk_delta: Optional[RiskDeltaResult],
) -> tuple:
    """宽容接受 dict / dataclass 输入，便于上游 pipeline 串联。"""
    if diff is None:
        return None, risk_delta
    if isinstance(diff, Mapping):
        # 已是 dict：重建不可行（DiffResult frozen），直接返回 None
        return None, risk_delta
    return diff, risk_delta


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------


def _render_html_header(title: str, subtitle: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  --fg: #1f2937;
  --fg-muted: #6b7280;
  --bg: #ffffff;
  --bg-soft: #f8fafc;
  --border: #e5e7eb;
  --accent: #2563eb;
  --grade-low: #2E7D32;
  --grade-medium: #F9A825;
  --grade-high: #EF6C00;
  --grade-unacceptable: #C62828;
}}
* {{ box-sizing: border-box; }}
body {{
  font-family: -apple-system, "PingFang SC", "Microsoft YaHei", "Helvetica Neue", Arial, sans-serif;
  margin: 0;
  padding: 24px;
  color: var(--fg);
  background: var(--bg);
  line-height: 1.5;
}}
.page {{ max-width: 980px; margin: 0 auto; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
h2 {{ font-size: 16px; margin: 24px 0 8px; padding-bottom: 4px; border-bottom: 2px solid var(--accent); }}
h3 {{ font-size: 14px; margin: 16px 0 6px; }}
.subtitle {{ color: var(--fg-muted); font-size: 12px; margin-bottom: 16px; }}
.summary-grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
  margin-bottom: 16px;
}}
.summary-card {{
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 12px;
  background: var(--bg-soft);
}}
.summary-card .lbl {{ font-size: 11px; color: var(--fg-muted); }}
.summary-card .val {{ font-size: 20px; font-weight: 600; margin-top: 4px; }}
table.diff {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
table.diff th, table.diff td {{
  border: 1px solid var(--border);
  padding: 6px 10px;
  text-align: left;
  vertical-align: top;
}}
table.diff th {{ background: var(--bg-soft); font-weight: 600; }}
.tag {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 3px;
  font-size: 11px;
  font-weight: 600;
  color: #fff;
}}
.tag.grade-low {{ background: var(--grade-low); }}
.tag.grade-medium {{ background: var(--grade-medium); color: #1f2937; }}
.tag.grade-high {{ background: var(--grade-high); }}
.tag.grade-unacceptable {{ background: var(--grade-unacceptable); }}
.tag.sev-high {{ background: #C62828; }}
.tag.sev-medium {{ background: #EF6C00; }}
.tag.sev-low {{ background: #F9A825; color: #1f2937; }}
.risk-card {{
  border: 1px solid var(--border);
  border-left: 4px solid #9E9E9E;
  border-radius: 4px;
  padding: 10px 12px;
  margin-bottom: 8px;
  background: var(--bg-soft);
}}
.risk-card.sev-high {{ border-left-color: #C62828; }}
.risk-card.sev-medium {{ border-left-color: #EF6C00; }}
.risk-card.sev-low {{ border-left-color: #F9A825; }}
.risk-card .meta {{ color: var(--fg-muted); font-size: 11px; margin-top: 4px; }}
.empty {{ padding: 16px; text-align: center; color: var(--fg-muted); border: 1px dashed var(--border); border-radius: 4px; }}
footer {{ margin-top: 24px; padding-top: 12px; border-top: 1px solid var(--border); color: var(--fg-muted); font-size: 11px; }}
</style>
</head>
<body>
<div class="page">
"""


def _render_html_footer(summary_hash: str, timestamp: str) -> str:
    return f"""<footer>
<span data-testid="summary-hash">指纹：{summary_hash}</span> ·
<span data-testid="timestamp">生成时间：{timestamp}</span> ·
本报告由 AI 医疗采购前自测沙盘（ai-medical-procurement-sandbox）自动生成
</footer>
</div>
</body>
</html>
"""


def _render_summary_cards(diff: DiffResult) -> str:
    grade_v1 = diff.v1_grade or "—"
    grade_v2 = diff.v2_grade or "—"
    grade_class_v1 = f"grade-{grade_v1}" if grade_v1 in ("low", "medium", "high", "unacceptable") else "grade-medium"
    grade_class_v2 = f"grade-{grade_v2}" if grade_v2 in ("low", "medium", "high", "unacceptable") else "grade-medium"
    delta = diff.score_delta
    if delta is None:
        delta_str = "—"
    elif float(delta).is_integer():
        delta_str = f"{int(delta):+d}"
    else:
        delta_str = f"{delta:+.2f}"
    return f"""
<div class="summary-grid">
  <div class="summary-card">
    <div class="lbl">{diff.v1_label} 风险等级</div>
    <div class="val"><span class="tag {grade_class_v1}">{grade_v1}</span></div>
  </div>
  <div class="summary-card">
    <div class="lbl">{diff.v2_label} 风险等级</div>
    <div class="val"><span class="tag {grade_class_v2}">{grade_v2}</span></div>
  </div>
  <div class="summary-card">
    <div class="lbl">综合评分变化</div>
    <div class="val" data-testid="score-delta">{delta_str}</div>
  </div>
  <div class="summary-card">
    <div class="lbl">等级是否升级</div>
    <div class="val" data-testid="grade-changed">{"是" if diff.grade_changed else "否"}</div>
  </div>
</div>
"""


def _render_diff_table(diff: DiffResult) -> str:
    rows: List[str] = []
    for fd in diff.per_field:
        label = _FIELD_LABEL_ZH.get(fd.field, fd.field)
        kind_label = _KIND_LABEL_ZH.get(fd.kind, fd.kind)
        direction_label = _DIRECTION_LABEL_ZH.get(fd.direction, fd.direction)
        within_class = "ok" if fd.within_tolerance else "bad"
        within_label = "✓ 在容差内" if fd.within_tolerance else "✗ 超出容差"
        v1_str = _format_value(fd.v1_value)
        v2_str = _format_value(fd.v2_value)
        delta_str = _format_delta(fd.delta, fd.within_tolerance)
        rows.append(
            f'<tr data-testid="row-{fd.field}">'
            f"<td>{label}</td>"
            f"<td>{kind_label}</td>"
            f"<td>{v1_str}</td>"
            f"<td>{v2_str}</td>"
            f"<td>{delta_str}</td>"
            f"<td>{direction_label}</td>"
            f"<td class='{within_class}'>{within_label}</td>"
            f"</tr>"
        )
    table = "\n".join(rows) if rows else "<tr><td colspan='7' class='empty'>无可比对字段</td></tr>"
    return f"""
<h2>字段差异（{len(diff.per_field)} 项）</h2>
<table class="diff" data-testid="diff-table">
  <thead>
    <tr>
      <th>字段</th>
      <th>类型</th>
      <th>{diff.v1_label}</th>
      <th>{diff.v2_label}</th>
      <th>变化量</th>
      <th>方向</th>
      <th>判定</th>
    </tr>
  </thead>
  <tbody>{table}</tbody>
</table>
"""


def _render_risk_cards(risk_delta: Optional[RiskDeltaResult]) -> str:
    if risk_delta is None:
        return """
<h2>v2 新风险维度</h2>
<div class="empty" data-testid="risk-empty">未提供新风险维度检测结果（risk_delta=None）</div>
"""
    if risk_delta.n_total == 0:
        return f"""
<h2>v2 新风险维度（0 项）</h2>
<div class="empty" data-testid="risk-empty">v1 → v2 未检测到新增风险维度</div>
"""
    cards: List[str] = []
    for d in risk_delta.new_dimensions:
        sev = d.severity
        sev_label = _SEVERITY_LABEL_ZH.get(sev, sev)
        cat_label = _CATEGORY_LABEL_ZH.get(d.category, d.category)
        evidence_str = "；".join(f"{k}={v}" for k, v in d.evidence.items())
        cards.append(
            f'<div class="risk-card sev-{sev}" data-testid="risk-card-{d.category}">'
            f"<strong>{d.title}</strong> "
            f"<span class='tag sev-{sev}'>严重度：{sev_label}</span> "
            f"<span class='tag sev-{sev}'>类别：{cat_label}</span>"
            f"<div class='meta'>证据：{evidence_str}</div>"
            f"<div class='meta'>源字段：{d.source_field}</div>"
            + (f"<div class='meta'>建议：{d.recommendation}</div>" if d.recommendation else "")
            + "</div>"
        )
    return f"""
<h2>v2 新风险维度（{risk_delta.n_total} 项；高 {risk_delta.n_high_severity} / 中 {risk_delta.n_medium_severity} / 低 {risk_delta.n_low_severity}）</h2>
<div data-testid="risk-cards">
{''.join(cards)}
</div>
"""


def render_diff_html(
    diff: DiffResult,
    risk_delta: Optional[RiskDeltaResult] = None,
    *,
    title: str = "AI 模型版本差异说明",
    subtitle: Optional[str] = None,
) -> str:
    """渲染一页式差异说明 HTML。

    Args:
        diff: :class:`DiffResult` 实例（任务 #41 输出）。
        risk_delta: :class:`RiskDeltaResult` 可选（任务 #41 输出）；为 None 时
            仅显示字段 diff 表格。
        title: 页面标题。
        subtitle: 副标题；None 时自动生成 ``"{v1_label} → {v2_label}"``。

    Returns:
        自包含 HTML 字符串（含内嵌 SVG/CSS，无外部 CDN）。
    """
    sub = subtitle or f"{diff.v1_label} → {diff.v2_label}"
    payload = {
        "v1": diff.v1_label,
        "v2": diff.v2_label,
        "n_changed": diff.n_changed,
        "grade_changed": diff.grade_changed,
        "score_delta": diff.score_delta,
    }
    if risk_delta is not None:
        payload["n_risk_dimensions"] = risk_delta.n_total
    s_hash = diff.summary_hash or _summary_hash(payload)
    timestamp = diff.timestamp or _now_iso()

    html = _render_html_header(title, sub)
    html += f'<h1 data-testid="page-title">{title}</h1>'
    html += f'<div class="subtitle" data-testid="page-subtitle">{sub}</div>'
    html += _render_summary_cards(diff)
    html += _render_diff_table(diff)
    html += _render_risk_cards(risk_delta)
    html += _render_html_footer(s_hash, timestamp)
    return html


def write_diff_html(
    diff: DiffResult,
    output_path: str,
    risk_delta: Optional[RiskDeltaResult] = None,
    *,
    title: str = "AI 模型版本差异说明",
) -> Dict[str, Any]:
    """落盘 HTML 差异说明。返回 ``{path, bytes_written, summary_hash}``。"""
    from pathlib import Path
    html = render_diff_html(diff, risk_delta, title=title)
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return {
        "path": str(p),
        "bytes_written": len(html.encode("utf-8")),
        "summary_hash": diff.summary_hash or "",
    }


# ---------------------------------------------------------------------------
# docx 渲染
# ---------------------------------------------------------------------------


def _hex_to_rgb(hex_color: str):
    from docx.shared import RGBColor
    h = hex_color.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _set_cell_shading(cell, hex_color: str) -> None:
    """OOXML w:shd 单元格底纹。"""
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    tc_pr.append(shd)


def _add_run_with_font(paragraph, text: str, *, bold: bool = False, color_hex: Optional[str] = None) -> None:
    """带中文字体（eastAsia）的 run。"""
    from docx.oxml.ns import qn as _qn
    from docx.oxml import OxmlElement
    run = paragraph.add_run(text)
    run.bold = bold
    if color_hex:
        run.font.color.rgb = _hex_to_rgb(color_hex)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(_qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(_qn("w:eastAsia"), "宋体")


def render_diff_docx(
    diff: DiffResult,
    risk_delta: Optional[RiskDeltaResult] = None,
    *,
    title: str = "AI 模型版本差异说明",
) -> bytes:
    """渲染一页式差异说明 docx。

    Args:
        diff: :class:`DiffResult` 实例。
        risk_delta: :class:`RiskDeltaResult` 可选。
        title: 文档标题。

    Returns:
        docx 二进制字节（OOXML zip）。
    """
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # 顶部：标题 + 副标题
    h = doc.add_heading(level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _add_run_with_font(h, title, bold=True)

    sub_p = doc.add_paragraph()
    _add_run_with_font(sub_p, f"{diff.v1_label} → {diff.v2_label}", bold=False)

    # 元信息段：综合评分 / 等级 / 时间戳
    meta_table = doc.add_table(rows=2, cols=4)
    meta_table.style = "Light Grid Accent 1"
    headers = [
        f"{diff.v1_label} 等级",
        f"{diff.v2_label} 等级",
        "评分变化",
        "等级升级",
    ]
    for i, h_text in enumerate(headers):
        cell = meta_table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        _add_run_with_font(p, h_text, bold=True)
        _set_cell_shading(cell, "F5F5F5")
    grade_v1 = diff.v1_grade or "—"
    grade_v2 = diff.v2_grade or "—"
    delta = diff.score_delta
    if delta is None:
        delta_str = "—"
    elif float(delta).is_integer():
        delta_str = f"{int(delta):+d}"
    else:
        delta_str = f"{delta:+.2f}"
    vals = [
        (grade_v1, _SEVERITY_COLOR.get(grade_v1, "#9E9E9E")),
        (grade_v2, _SEVERITY_COLOR.get(grade_v2, "#9E9E9E")),
        (delta_str, None),
        ("是" if diff.grade_changed else "否", None),
    ]
    for i, (val, color) in enumerate(vals):
        cell = meta_table.rows[1].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        _add_run_with_font(p, val, bold=True, color_hex=color)

    # 字段差异表
    doc.add_heading(level=2)
    _add_run_with_font(doc.paragraphs[-1], f"字段差异（{len(diff.per_field)} 项）", bold=True)

    diff_table = doc.add_table(rows=1 + len(diff.per_field), cols=6)
    diff_table.style = "Light Grid Accent 1"
    diff_headers = ["字段", "类型", diff.v1_label, diff.v2_label, "变化量", "判定"]
    for i, h_text in enumerate(diff_headers):
        cell = diff_table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        _add_run_with_font(p, h_text, bold=True)
        _set_cell_shading(cell, "F5F5F5")
    for i, fd in enumerate(diff.per_field, start=1):
        row_cells = diff_table.rows[i].cells
        label = _FIELD_LABEL_ZH.get(fd.field, fd.field)
        kind_label = _KIND_LABEL_ZH.get(fd.kind, fd.kind)
        direction_label = _DIRECTION_LABEL_ZH.get(fd.direction, fd.direction)
        within_label = "✓ 在容差内" if fd.within_tolerance else "✗ 超出容差"
        v1_str = _format_value(fd.v1_value)
        v2_str = _format_value(fd.v2_value)
        delta_str = _format_delta(fd.delta, fd.within_tolerance)
        cell_vals = [label, kind_label, v1_str, v2_str, f"{delta_str} {direction_label}", within_label]
        for j, cv in enumerate(cell_vals):
            row_cells[j].text = ""
            _add_run_with_font(row_cells[j].paragraphs[0], cv, bold=(j == 5))

    # 新风险维度
    doc.add_heading(level=2)
    rd_title = (
        f"v2 新风险维度（{risk_delta.n_total} 项；高 {risk_delta.n_high_severity} / "
        f"中 {risk_delta.n_medium_severity} / 低 {risk_delta.n_low_severity}）"
        if risk_delta is not None
        else "v2 新风险维度"
    )
    _add_run_with_font(doc.paragraphs[-1], rd_title, bold=True)

    if risk_delta is None:
        p = doc.add_paragraph()
        _add_run_with_font(p, "未提供新风险维度检测结果（risk_delta=None）")
    elif risk_delta.n_total == 0:
        p = doc.add_paragraph()
        _add_run_with_font(p, "v1 → v2 未检测到新增风险维度")
    else:
        for d in risk_delta.new_dimensions:
            sev = d.severity
            color = _SEVERITY_COLOR.get(sev, "#9E9E9E")
            sev_label = _SEVERITY_LABEL_ZH.get(sev, sev)
            cat_label = _CATEGORY_LABEL_ZH.get(d.category, d.category)

            # 卡片：1x2 表格（左侧色块 + 右侧内容）
            card = doc.add_table(rows=1, cols=2)
            card.autofit = False
            card.columns[0].width = Cm(0.6)
            card.columns[1].width = Cm(15.0)
            _set_cell_shading(card.rows[0].cells[0], color.lstrip("#"))
            card.rows[0].cells[0].text = ""

            content_cell = card.rows[0].cells[1]
            content_cell.text = ""
            p1 = content_cell.paragraphs[0]
            _add_run_with_font(p1, d.title, bold=True, color_hex=color)
            p2 = content_cell.add_paragraph()
            _add_run_with_font(
                p2,
                f"类别：{cat_label}    严重度：{sev_label}    源字段：{d.source_field}",
                bold=False,
            )
            if d.evidence:
                ev_str = "；".join(f"{k}={v}" for k, v in d.evidence.items())
                p3 = content_cell.add_paragraph()
                _add_run_with_font(p3, f"证据：{ev_str}", bold=False)
            if d.recommendation:
                p4 = content_cell.add_paragraph()
                _add_run_with_font(p4, f"建议：{d.recommendation}", bold=False)

    # 页脚：审计 hash + 时间戳
    fp = doc.add_paragraph()
    _add_run_with_font(
        fp,
        f"指纹：{diff.summary_hash or '—'}    生成时间：{diff.timestamp or _now_iso()}    "
        "本报告由 AI 医疗采购前自测沙盘（ai-medical-procurement-sandbox）自动生成",
        bold=False,
    )

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def write_diff_docx(
    diff: DiffResult,
    output_path: str,
    risk_delta: Optional[RiskDeltaResult] = None,
    *,
    title: str = "AI 模型版本差异说明",
) -> Dict[str, Any]:
    """落盘 docx 差异说明。返回 ``{path, bytes_written, summary_hash}``。"""
    from pathlib import Path
    blob = render_diff_docx(diff, risk_delta, title=title)
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(blob)
    return {
        "path": str(p),
        "bytes_written": len(blob),
        "summary_hash": diff.summary_hash or "",
    }


__all__ = [
    "render_diff_html",
    "render_diff_docx",
    "write_diff_html",
    "write_diff_docx",
]