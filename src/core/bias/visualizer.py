"""bias · 偏见图谱 HTML 可视化

输入为 :class:`~ai_medical_procurement_sandbox.src.core.bias.fairlearn_wrapper.FairnessMetrics`
或等价的 ``dict`` （结构见下）。输出**自包含**的 HTML 文件，
包含内嵌 SVG 柱状图与公平性指标卡片，**不依赖任何外部 CDN**
（便于在断网 / 内网评审会上直接打开）。

设计原则：

- 内嵌 SVG：图表用 ``<svg>`` 元素渲染，纯字符串模板拼装；
- 中文友好：默认使用中文标签，可通过 ``language='en'`` 切英文；
- 失败降级：``per_group`` 为空时回退到 "无可视化数据" 提示，不抛异常；
- 阈值提示：根据 :mod:`config.sensitive_attrs.yaml` 的 ``fairness_thresholds``
  把指标按"优 / 警戒 / 不通过"着色，避免读者只看一个数字；
- 可审计：HTML 头部含 ``data-generator`` + ``data-timestamp`` + 全文
  指纹 ``data-summary-hash``，便于复现 / 比对；
- 返回值是写入路径（str），便于调用方串联。
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

# 默认中文文案 -----------------------------------------------------------
_CN_LABELS: Dict[str, str] = {
    "title": "偏见审计图谱",
    "subtitle": "按敏感属性分组的性能与公平性指标",
    "per_group": "分项性能",
    "fairness": "公平性指标总览",
    "headers": {
        "group": "分组",
        "n": "样本数",
        "accuracy": "准确率",
        "recall": "召回率(TPR)",
        "fpr": "误报率(FPR)",
        "positive_rate": "正例率",
    },
    "metric_cards": {
        "demographic_parity": "人口统计均等差",
        "equalized_odds": "均等机会差",
        "disparate_impact": "差别影响比",
    },
    "annotation": {
        "low": "优",
        "medium": "警戒",
        "high": "不通过",
        "unknown": "—",
    },
    "no_data": "无可视化数据：测试集为空或敏感属性缺失。",
    "footer": "图谱由 ai-medical-procurement-sandbox 渲染",
}

_EN_LABELS: Dict[str, Any] = {
    "title": "Bias Audit Atlas",
    "subtitle": "Per-group performance & fairness metrics",
    "per_group": "Per-group performance",
    "fairness": "Fairness overview",
    "headers": {
        "group": "group",
        "n": "n",
        "accuracy": "accuracy",
        "recall": "recall (TPR)",
        "fpr": "false positive rate",
        "positive_rate": "positive rate",
    },
    "metric_cards": {
        "demographic_parity": "Demographic parity diff",
        "equalized_odds": "Equalized odds diff",
        "disparate_impact": "Disparate impact",
    },
    "annotation": {
        "low": "OK",
        "medium": "WARN",
        "high": "FAIL",
        "unknown": "—",
    },
    "no_data": "No data: empty test set or missing sensitive attribute.",
    "footer": "Rendered by ai-medical-procurement-sandbox",
}

# 阈值区间（中文 label）------------------------------------------------
# 注意：与 config/sensitive_attrs.yaml.fairness_thresholds 字段语义一致：
#   - demographic_parity_max / equalized_odds_max 越小越公平
#   - disparate_impact_min 越大越公平（理想 = 1.0）
_DEFAULT_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "demographic_parity": {"good": 0.05, "warn": 0.10},
    "equalized_odds": {"good": 0.05, "warn": 0.10},
    # disparate_impact：离 1.0 越远越不公
    "disparate_impact": {"good": 0.10, "warn": 0.20},  # |1 - di| 阈值
}


@dataclass
class AtlasResult:
    """render_bias_atlas 调用的返回：html 路径 + 内容 sha256，便于审计。"""

    output_path: str
    bytes_written: int
    summary_hash: str
    groups_rendered: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "bytes_written": self.bytes_written,
            "summary_hash": self.summary_hash,
            "groups_rendered": self.groups_rendered,
        }


# ---------------------------------------------------------------------------
# 兼容输入：FairnessMetrics / dict / Mapping
# ---------------------------------------------------------------------------


def _coerce_metrics(metrics: Union[Mapping[str, Any], Any]) -> Dict[str, Any]:
    """统一把 FairnessMetrics / dict / Mapping 归一化到 dict。

    失败时返回 ``{"per_group": {}}``，便于上层走 "no_data" 降级。
    """

    if metrics is None:
        return {"per_group": {}}
    if hasattr(metrics, "to_dict") and callable(metrics.to_dict):
        try:
            data = metrics.to_dict()
        except Exception:
            data = None
        if isinstance(data, Mapping):
            return dict(data)
    if isinstance(metrics, Mapping):
        return dict(metrics)
    return {"per_group": {}}


def _summary_hash(metrics: Dict[str, Any]) -> str:
    """计算 ``metrics`` 的 sha256 指纹，便于审计。"""

    encoded = json.dumps(metrics, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 阈值判定
# ---------------------------------------------------------------------------


def _grade_against(value: Optional[float], thresholds: Dict[str, float]) -> str:
    """根据 good/warn 阈值把单个值分成 low / medium / high / unknown。"""

    if value is None:
        return "unknown"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if "good" in thresholds and v <= float(thresholds["good"]):
        return "low"
    if "warn" in thresholds and v <= float(thresholds["warn"]):
        return "medium"
    return "high"


def _grade_disparate_impact(value: Optional[float], thresholds: Dict[str, float]) -> str:
    """disparate_impact 越接近 1 越好；threshold 表示 |1 - di| 的最大值。"""

    if value is None:
        return "unknown"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "unknown"
    dist = abs(1.0 - v)
    if "good" in thresholds and dist <= float(thresholds["good"]):
        return "low"
    if "warn" in thresholds and dist <= float(thresholds["warn"]):
        return "medium"
    return "high"


_GRADERS = {
    "low": ("#2f9e44", "#ebfbee"),
    "medium": ("#f08c00", "#fff4e6"),
    "high": ("#c92a2a", "#fff5f5"),
    "unknown": ("#868e96", "#f1f3f5"),
}


def _grade_color(grade: str) -> str:
    fg, _ = _GRADERS.get(grade, _GRADERS["unknown"])
    return fg


# ---------------------------------------------------------------------------
# SVG 渲染（柱状图）
# ---------------------------------------------------------------------------


def _svg_bar_chart(
    series: Sequence[Dict[str, Any]],
    *,
    width: int = 520,
    bar_height: int = 22,
    title: str,
) -> str:
    """手工拼一段横向 SVG 柱状图，每组两条柱（TPR / FPR）。

    ``series`` 中每个元素：

    - ``label``：分组名（已 escape）
    - ``tpr`` / ``fpr``：0–1 的标量（None 时按 0 处理并标灰）
    """

    if not series:
        return (
            f'<svg width="{width}" height="40" role="img" aria-label="empty">'
            '<text x="10" y="20" fill="#adb5bd" font-size="12">no series</text></svg>'
        )

    row_h = bar_height * 2 + 10  # 两条柱 + 一段间距
    header_h = 26
    pad_x = 10
    label_w = 110
    bar_area_w = width - label_w - pad_x * 2
    total_h = header_h + row_h * len(series)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{total_h}" viewBox="0 0 {width} {total_h}" '
        f'role="img" aria-label="{html.escape(title)}">',
        '<style>'
        '.ttl{font:600 13px sans-serif;fill:#212529;}'
        '.lbl{font:12px sans-serif;fill:#495057;}'
        '.ax{stroke:#dee2e6;}'
        '.bgr{fill:#e9ecef;}'
        '.b0{fill:#1971c2;}'
        '.b1{fill:#e8590c;}'
        '.vl{fill:#fff;font-size:10px;}'
        '</style>',
        f'<text class="ttl" x="{pad_x}" y="18">{html.escape(title)}</text>',
    ]

    for i, s in enumerate(series):
        y_top = header_h + i * row_h
        # 分组名
        parts.append(
            f'<text class="lbl" x="{pad_x}" y="{y_top + bar_height - 6}">'
            f'{html.escape(str(s.get("label", ""))[:16])}</text>'
        )
        bar_x0 = pad_x + label_w
        # TPR 条
        tpr = s.get("tpr")
        try:
            tpr_v = max(0.0, min(1.0, float(tpr))) if tpr is not None else 0.0
            tpr_w = tpr_v * bar_area_w
            tpr_color = "#1971c2" if tpr is not None else "#adb5bd"
        except (TypeError, ValueError):
            tpr_v, tpr_w, tpr_color = 0.0, 0.0, "#adb5bd"
        parts.append(
            f'<rect class="bgr" x="{bar_x0}" y="{y_top}" '
            f'width="{bar_area_w}" height="{bar_height}" rx="3"/>'
        )
        parts.append(
            f'<rect class="b0" fill="{tpr_color}" x="{bar_x0}" y="{y_top}" '
            f'width="{tpr_w}" height="{bar_height}" rx="3"/>'
        )
        if tpr is not None:
            parts.append(
                f'<text class="vl" x="{bar_x0 + 4}" y="{y_top + bar_height - 7}">'
                f'TPR={tpr_v:.2f}</text>'
            )
        # FPR 条
        fpr = s.get("fpr")
        try:
            fpr_v = max(0.0, min(1.0, float(fpr))) if fpr is not None else 0.0
            fpr_w = fpr_v * bar_area_w
            fpr_color = "#e8590c" if fpr is not None else "#adb5bd"
        except (TypeError, ValueError):
            fpr_v, fpr_w, fpr_color = 0.0, 0.0, "#adb5bd"
        fpr_y = y_top + bar_height + 4
        parts.append(
            f'<rect class="bgr" x="{bar_x0}" y="{fpr_y}" '
            f'width="{bar_area_w}" height="{bar_height}" rx="3"/>'
        )
        parts.append(
            f'<rect class="b1" fill="{fpr_color}" x="{bar_x0}" y="{fpr_y}" '
            f'width="{fpr_w}" height="{bar_height}" rx="3"/>'
        )
        if fpr is not None:
            parts.append(
                f'<text class="vl" x="{bar_x0 + 4}" y="{fpr_y + bar_height - 7}">'
                f'FPR={fpr_v:.2f}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------


def _build_html(
    metrics: Dict[str, Any],
    labels: Dict[str, Any],
    language: str,
    summary_hash: str,
    timestamp: str,
    thresholds: Optional[Dict[str, Dict[str, float]]] = None,
) -> str:
    """生成完整 HTML 字符串。

    - ``metrics`` 归一化后的 dict，必含 ``per_group``；
    - ``labels`` 是 _CN_LABELS / _EN_LABELS 之一；
    - ``summary_hash`` 用于审计追踪；
    - ``timestamp`` ISO 8601 字符串；
    - ``thresholds`` 可覆盖默认阈值。
    """

    eff_th: Dict[str, Dict[str, float]] = dict(_DEFAULT_THRESHOLDS)
    if thresholds:
        for k, v in thresholds.items():
            if isinstance(v, Mapping):
                eff_th[k] = dict(v)

    per_group_raw = metrics.get("per_group") or {}
    per_group: Dict[str, Dict[str, Any]] = {
        str(k): dict(v) for k, v in per_group_raw.items()
    }

    # 头部 + 样式 ------------------------------------------------------
    html_parts: list = []
    html_parts.append(
        "<!doctype html><html lang=\""
        + html.escape("zh-CN" if language == "zh" else "en")
        + "\"><head><meta charset=\"utf-8\">"
    )
    html_parts.append(
        "<title>" + html.escape(str(labels["title"])) + "</title>"
    )
    html_parts.append(
        "<style>"
        "body{font-family:'PingFang SC','Microsoft YaHei',system-ui,sans-serif;"
        "margin:0;padding:24px;background:#f8f9fa;color:#212529;}"
        "h1{font-size:20px;margin:0 0 4px;}"
        ".sub{color:#6c757d;margin-bottom:18px;font-size:13px;}"
        ".card{background:#fff;border:1px solid #e9ecef;border-radius:8px;"
        "padding:16px;margin-bottom:18px;box-shadow:0 1px 2px rgba(0,0,0,.04);}"
        ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;}"
        ".mc{background:#fff;border-radius:8px;padding:12px;border:1px solid "
        "#e9ecef;}"
        ".mc .val{font-size:22px;font-weight:600;margin:6px 0;}"
        ".mc .lbl{font-size:12px;color:#6c757d;}"
        ".badge{display:inline-block;padding:2px 8px;border-radius:10px;"
        "color:#fff;font-size:11px;margin-left:6px;}"
        "table{border-collapse:collapse;width:100%;font-size:13px;}"
        "th,td{padding:8px 10px;text-align:left;border-bottom:1px solid "
        "#f1f3f5;}"
        "th{background:#f8f9fa;color:#495057;font-weight:600;}"
        "tr:hover td{background:#f8f9fa;}"
        ".meta{font-size:11px;color:#adb5bd;margin-top:8px;}"
        ".nodata{padding:24px;background:#fff3bf;border:1px solid "
        "#ffe066;border-radius:6px;color:#7a5d00;}"
        "</style></head><body>"
    )

    # 标题区
    html_parts.append("<h1>" + html.escape(str(labels["title"])) + "</h1>")
    html_parts.append(
        "<div class=\"sub\">" + html.escape(str(labels["subtitle"])) + "</div>"
    )
    html_parts.append(
        f'<div class="meta" data-generator="ai-medical-procurement-sandbox.bias.visualizer" '
        f'data-timestamp="{html.escape(timestamp)}" '
        f'data-summary-hash="{html.escape(summary_hash)}">'
        f"{html.escape(labels['footer'])} · {html.escape(timestamp)} · "
        f"summary_hash={html.escape(summary_hash)}"
        "</div>"
    )

    if not per_group:
        html_parts.append(
            '<div class="nodata">' + html.escape(str(labels["no_data"])) + "</div>"
        )
        html_parts.append("</body></html>")
        return "".join(html_parts)

    # 公平性卡片 ------------------------------------------------------
    dp = metrics.get("demographic_parity")
    eo = metrics.get("equalized_odds")
    di = metrics.get("disparate_impact")
    dp_grade = _grade_against(dp, eff_th.get("demographic_parity", {}))
    eo_grade = _grade_against(eo, eff_th.get("equalized_odds", {}))
    di_grade = _grade_disparate_impact(di, eff_th.get("disparate_impact", {}))

    annot = labels["annotation"]
    html_parts.append("<div class=\"card\"><h2 style=\"font-size:15px;margin:0 0 12px;\">"
                      + html.escape(str(labels["fairness"]))
                      + "</h2>")
    html_parts.append('<div class="grid">')

    def _card(value: Any, label: str, grade: str) -> None:
        display = "—" if value is None else f"{float(value):.4f}"
        fg = _grade_color(grade)
        badge_text = annot.get(grade, annot.get("unknown", "—"))
        html_parts.append(
            '<div class="mc">'
            f'<div class="lbl">{html.escape(label)}</div>'
            f'<div class="val" style="color:{fg};">{html.escape(display)}</div>'
            f'<span class="badge" style="background:{fg};">'
            f'{html.escape(str(badge_text))}</span>'
            '</div>'
        )

    mc = labels["metric_cards"]
    _card(dp, mc["demographic_parity"], dp_grade)
    _card(eo, mc["equalized_odds"], eo_grade)
    _card(di, mc["disparate_impact"], di_grade)
    html_parts.append("</div></div>")

    # 分组柱状图 ------------------------------------------------------
    series = []
    for g, m in per_group.items():
        series.append(
            {
                "label": g,
                "tpr": m.get("tpr"),
                "fpr": m.get("fpr"),
            }
        )
    bar_svg = _svg_bar_chart(series, title=str(labels["per_group"]))
    html_parts.append("<div class=\"card\"><h2 style=\"font-size:15px;margin:0 0 12px;\">"
                      + html.escape(str(labels["per_group"]))
                      + "</h2>")
    html_parts.append(bar_svg)
    html_parts.append("</div>")

    # 分组明细表 ------------------------------------------------------
    headers = labels["headers"]
    html_parts.append("<div class=\"card\"><h2 style=\"font-size:15px;margin:0 0 12px;\">"
                      + html.escape("分组明细 / Per-group detail")
                      + "</h2>")
    html_parts.append("<table><thead><tr>")
    for key in ["group", "n", "accuracy", "recall", "fpr", "positive_rate"]:
        html_parts.append(f"<th>{html.escape(str(headers[key]))}</th>")
    html_parts.append("</tr></thead><tbody>")
    for g, m in per_group.items():
        html_parts.append("<tr>")
        html_parts.append(f"<td>{html.escape(str(g))}</td>")
        n_val = m.get("n")
        html_parts.append(f"<td>{int(n_val) if n_val is not None else 0}</td>")
        for key in ("accuracy", "tpr", "fpr", "positive_rate"):
            v = m.get(key)
            display = f"{float(v):.4f}" if v is not None else "—"
            html_parts.append(f"<td>{html.escape(display)}</td>")
        html_parts.append("</tr>")
    html_parts.append("</tbody></table></div>")

    html_parts.append("</body></html>")
    return "".join(html_parts)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def render_bias_atlas(
    metrics: Union[Mapping[str, Any], Any],
    output_path: Union[str, Path],
    *,
    language: str = "zh",
    thresholds: Optional[Dict[str, Dict[str, float]]] = None,
) -> AtlasResult:
    """把公平性指标渲染成自包含 HTML 图谱。

    Parameters
    ----------
    metrics
        :class:`~fairlearn_wrapper.FairnessMetrics` 实例 / ``to_dict()`` 兼容对象 /
        形如 ``{'per_group': {...}, 'demographic_parity': ..., 'equalized_odds': ..., 'disparate_impact': ...}`` 的 dict。
    output_path
        落盘路径（自动创建父目录）。
    language
        ``'zh'``（默认）/ ``'en'``：决定标题、字段的中英文。
    thresholds
        可选，按指标覆盖 ``good`` / ``warn`` 阈值；缺省走 :data:`_DEFAULT_THRESHOLDS`。

    Returns
    -------
    :class:`AtlasResult`
    """

    norm = _coerce_metrics(metrics)
    summary_hash = _summary_hash(norm)
    timestamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    labels = _CN_LABELS if language == "zh" else _EN_LABELS
    html_text = _build_html(
        norm,
        labels=labels,
        language=language,
        summary_hash=summary_hash,
        timestamp=timestamp,
        thresholds=thresholds,
    )

    out_path = Path(output_path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        bytes_written = fh.write(html_text)

    per_group = norm.get("per_group") or {}
    return AtlasResult(
        output_path=str(out_path),
        bytes_written=int(bytes_written),
        summary_hash=summary_hash,
        groups_rendered=len(per_group),
    )


# ---------------------------------------------------------------------------
# 序列化辅助
# ---------------------------------------------------------------------------


def metrics_to_atlas_dict(metrics: Union[Mapping[str, Any], Any]) -> Dict[str, Any]:
    """暴露一个 ``metrics → dict`` 的便捷函数，便于 runner 把公平性指标
    直接拼到 ``BiasAtlasResult`` 等结构里。"""

    return _coerce_metrics(metrics)


__all__ = [
    "AtlasResult",
    "render_bias_atlas",
    "metrics_to_atlas_dict",
    "_DEFAULT_THRESHOLDS",
]
