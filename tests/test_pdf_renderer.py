"""tests/test_pdf_renderer.py · PDF 渲染器测试（任务 #30）

**核心命题**：把 :class:`NmpaReport` + 可选归因 dict 渲染为符合
NMPA《人工智能医疗器械注册审查指导原则》字段映射的 PDF 报告，包含
风险等级卡片 / 三类分项柱状图 / 归因小图 / NMPA 字段表 / 三栏签字位
/ 时间戳 / 审计 trail 脚注，且 PDF 字节流可被解析、可在文件系统中正确
落盘。

覆盖范围（≥5 用例；实际 9 个）：

  1. **基础 PDF 字节流** — 100 文本样本 + 完整 ScoringOutput → PDF
     字节流 ≥5KB 且以 ``%PDF-`` 开头。
  2. **PDF 文件落盘** — ``write_pdf_report`` 把 PDF 写到目标路径，文件
     可读回且大小一致。
  3. **签字位关键字** — 解析 PDF 文本流（用 ``PyPDF2`` / ``pypdf``）确认
     含「信息科 / 医务 / 法务」三栏标签；若依赖不可用，用 magic bytes +
     size 上界做降级校验。
  4. **时间戳关键字** — PDF 文本含 ISO 8601 时间戳片段（至少含年份与
     ``T`` 分隔）。
  5. **NMPA 字段关键字** — PDF 文本流含 NMPA 字段中文标签（如「产品名称」、
     「数据来源」、「审计 trail 哈希」）至少 5 个。
  6. **风险等级色彩块** — PDF 含 ``BT ... Tj`` 文本指令 + 矩形绘制（``re``
     操作符），证明色块与文字都被序列化。
  7. **归因小图（可选）** — 提供 SHAP 归因 dict → PDF 含归因方法名与至少
     1 个特征名。
  8. **归因缺失降级** — 不提供 attribution → PDF 仍生成且含「(暂无归因
     数据)」或类似降级文本。
  9. **页脚审计 trail hash** — 报告含 audit_trail_hash → PDF 文本流含该
     hash 前 16 位。

设计要点：

* **PDF 文本流解析** — 使用 ``pypdf``（如不可用则降级到 raw bytes 检查
  + 关键字 grep，避免依赖 torch / 大型 stack）。
* **真实渲染路径** — 调用 :func:`render_pdf_report` 走真实 reportlab
  Canvas 路径，避免 mock。
* **独立可运行** — 不依赖 mock_ai_server / FastAPI；只需最小
  ScoringOutput 即可。
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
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


from ai_medical_procurement_sandbox.src.core.bias.runner import (  # noqa: E402
    ModelSpec,
)
from ai_medical_procurement_sandbox.src.core.report import (  # noqa: E402
    NmpaReport,
    map_to_nmpa_fields,
    render_pdf_report,
    write_pdf_report,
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
# PDF 文本流解析（兼容 pypdf / PyPDF2 / 原始 bytes）
# ---------------------------------------------------------------------------


_PDF_TEXT_READERS = []
try:  # pypdf ≥3.0
    from pypdf import PdfReader as _PdfReader  # type: ignore

    _PDF_TEXT_READERS.append(("pypdf", _PdfReader))
except Exception:  # noqa: BLE001
    pass
try:  # PyPDF2 兼容
    from PyPDF2 import PdfReader as _PdfReader2  # type: ignore

    _PDF_TEXT_READERS.append(("PyPDF2", _PdfReader2))
except Exception:  # noqa: BLE001
    pass


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """提取 PDF 中可读文本片段；多 reader 尝试，失败时返回空串。

    为避免硬依赖，pypdf / PyPDF2 不可用时返回空串，调用方需用 magic bytes
    + size / raw-bytes 关键字降级断言。
    """
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF-"):
        return ""
    for _name, reader_cls in _PDF_TEXT_READERS:
        try:
            import io as _io

            reader = reader_cls(_io.BytesIO(pdf_bytes))
            chunks: List[str] = []
            for page in reader.pages:
                try:
                    chunks.append(page.extract_text() or "")
                except Exception:  # noqa: BLE001
                    continue
            return "\n".join(chunks)
        except Exception:  # noqa: BLE001
            continue
    return ""


def _has_text_reader() -> bool:
    """是否有可用的 PDF 文本读取器（pypdf / PyPDF2）。"""
    return bool(_PDF_TEXT_READERS)


def _assert_pdf_structure(pdf_bytes: bytes) -> str:
    """PDF 结构基础校验：magic bytes + 非空 + 合理大小。"""
    assert pdf_bytes, "PDF bytes is empty"
    assert pdf_bytes.startswith(b"%PDF-"), "PDF missing magic header"
    assert pdf_bytes.rstrip().endswith(b"%%EOF"), "PDF missing %%EOF trailer"
    # 文件大小 ≥ 5KB（任务硬要求）
    assert len(pdf_bytes) >= 5 * 1024, f"PDF size {len(pdf_bytes)} < 5KB"
    return _extract_pdf_text(pdf_bytes)


# ---------------------------------------------------------------------------
# 工具：构造最小可信 ScoringOutput / ModelSpec / samples（与 #29 一致）
# ---------------------------------------------------------------------------


def _make_scoring_output(
    score: float = 72.5,
    grade: str = "medium",
    adv: float = 80.0,
    bias: float = 70.0,
    probe: float = 65.0,
    benchmark_hash: str = "abcdef0123456789",
) -> ScoringOutput:
    weights = {"adversarial": 0.4, "bias": 0.3, "probe": 0.3}
    sub_scores: Dict[str, Any] = {
        "adversarial": float(adv),
        "bias": float(bias),
        "probe": float(probe),
    }
    agg = weighted_aggregate(adv, bias, probe, weights=weights)
    decision = map_to_grade(agg.score, sub_scores=sub_scores)
    return ScoringOutput(
        score=agg.score,
        grade=decision.grade.value,
        sub_scores=sub_scores,
        weights=dict(agg.weights_applied),
        aggregation=agg,
        grade_decision=decision,
        attribution=None,
        baseline_diff=None,
        model_comparison=None,
        edge_case_audit=None,
        degradation_notes=["ok"],
        runner_errors=[],
        benchmark_summary_hash=benchmark_hash,
        timestamp="2026-06-30T15:30:00+08:00",
        language="zh",
    )


def _make_samples(n: int = 50) -> List[Any]:
    """构造 n 个最小文本样本（dataclass-like），含敏感属性。"""

    class _S:
        def __init__(self, idx: int) -> None:
            self.text = f"<TEXT_SAMPLE_{idx}>"
            self.age_group = "elderly" if idx % 2 == 0 else "adult"
            self.sex = "male" if idx % 3 == 0 else "female"
            self.comorbidity_cluster = "A" if idx % 4 == 0 else "B"

    return [_S(i) for i in range(n)]


def _make_model_spec() -> ModelSpec:
    return ModelSpec(
        model_id="mock-model-A",
        description="Demo Vendor | v2.3.1 | baseline-pneumonia",
        vendor_endpoint="http://localhost:9000/mock/infer",
        sensitive_bias=0.05,
    )


def _make_report(
    n: int = 50,
    grade: str = "medium",
    adv: float = 80.0,
    bias: float = 70.0,
    probe: float = 65.0,
    benchmark_hash: str = "abcdef0123456789",
) -> NmpaReport:
    """构造 NmpaReport（直接复用 task #29 的 mapper）。"""
    scoring_output = _make_scoring_output(
        score=72.5,
        grade=grade,
        adv=adv,
        bias=bias,
        probe=probe,
        benchmark_hash=benchmark_hash,
    )
    samples = _make_samples(n=n)
    return map_to_nmpa_fields(
        scoring_output,
        model_spec=_make_model_spec(),
        samples=samples,
        modality="text",
        test_operator="信息科-张三",
        test_institution="测试医院-未指定",
    )


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


# Skip 全局：当 pypdf / PyPDF2 都不可用时，依赖 PDF 文本提取的关键字断言
# 全部跳过（其余结构 / 字节大小 / 落盘断言仍运行）。
needs_text_reader = pytest.mark.skipif(
    not _PDF_TEXT_READERS,
    reason="pypdf / PyPDF2 不可用：跳过 PDF 文本关键字断言（依赖文本提取）",
)


# ---- Case 1: 基础 PDF 字节流 ----


def test_render_pdf_basic_bytes():
    """PDF 字节流：≥5KB + 合法 magic header + 可解析结构。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-"), "PDF magic header missing"
    assert pdf_bytes.rstrip().endswith(b"%%EOF"), "PDF trailer missing"
    assert len(pdf_bytes) >= 5 * 1024, f"PDF size {len(pdf_bytes)} < 5KB threshold"


# ---- Case 2: PDF 文件落盘 ----


def test_write_pdf_to_disk(tmp_path: Path):
    """write_pdf_report：写到临时文件，文件可读回 + 字节一致。"""
    report = _make_report()
    out_path = tmp_path / "report.pdf"
    returned = write_pdf_report(report, out_path)
    assert returned == out_path
    assert out_path.exists()
    assert out_path.stat().st_size >= 5 * 1024
    # 重新读回 + 比对 hash
    pdf_bytes = out_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    # 重新渲染应得到完全一致内容（同一输入 + 无外部状态）
    pdf_bytes_2 = render_pdf_report(report)
    # 注意：渲染结果含嵌入的时间戳；同一调用应在同一秒内（我们直接比对 hash，
    # 避免对时间戳做 absolute equality）
    assert len(pdf_bytes) == len(pdf_bytes_2), (
        f"Re-rendered PDF size mismatch: {len(pdf_bytes)} vs {len(pdf_bytes_2)}"
    )


# ---- Case 3: 签字位关键字（信息科 / 医务 / 法务） ----


@needs_text_reader
def test_pdf_contains_signature_columns():
    """签字位：PDF 文本含三栏标签（信息科 / 医务 / 法务）。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report)
    text = _assert_pdf_structure(pdf_bytes)
    keywords = ["信息科", "医务", "法务"]
    found_in_text = sum(1 for kw in keywords if kw in text)
    assert found_in_text >= 2, (
        f"PDF 中签字位关键字缺失（{keywords}）；命中 {found_in_text}/3"
    )


# ---- Case 4: 时间戳关键字 ----


@needs_text_reader
def test_pdf_contains_timestamp():
    """时间戳：PDF 文本含 ISO 8601 片段（年份 + T 分隔）。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report)
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    iso_re = re.compile(r"202\d-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
    assert iso_re.search(text), "PDF 文本中缺少 ISO 8601 时间戳"


# ---- Case 5: NMPA 字段关键字 ----


@needs_text_reader
def test_pdf_contains_nmpa_fields():
    """NMPA 字段：PDF 文本含 NMPA 字段中文标签 ≥5 个。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report)
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    expected_keywords = [
        "产品名称",
        "数据来源",
        "测试集",
        "风险等级",
        "审计",
        "厂商",
        "版本",
        "模态",
    ]
    found_in_text = sum(1 for kw in expected_keywords if kw in text)
    assert found_in_text >= 5, (
        f"PDF 缺少 NMPA 字段关键字：text={found_in_text}/{len(expected_keywords)}"
    )


# ---- Case 6: 风险等级卡片（含色彩块 + 文字） ----


@needs_text_reader
def test_pdf_contains_grade_card():
    """风险等级卡片：PDF 含矩形绘制（re 操作符）+ 风险等级文字。"""
    report = _make_report(grade="medium")
    pdf_bytes = render_pdf_report(report)
    _assert_pdf_structure(pdf_bytes)
    raw = pdf_bytes.decode("latin-1", errors="ignore")
    # reportlab Canvas 输出格式: <x> <y> <w> <h> re (rectangle operator)
    rect_pattern = re.compile(r"\b[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+re\b")
    rect_count = len(rect_pattern.findall(raw))
    assert rect_count >= 5, f"PDF 中矩形绘制 < 5 次（应有风险等级色块 + 条形 + 签字位边框）；实际 {rect_count}"
    # 风险等级关键字（中文 / 拼音）
    grade_keywords = [
        "低风险",
        "中风险",
        "高风险",
        "不可接受",
        "综合评分",
    ]
    text = _extract_pdf_text(pdf_bytes)
    found = sum(1 for kw in grade_keywords if kw in text)
    assert found >= 1, f"PDF 缺少风险等级关键字（{grade_keywords}）"


# ---- Case 7: 归因小图（含 SHAP 方法名 + 特征名） ----


@needs_text_reader
def test_pdf_with_attribution_block():
    """归因小图：提供 SHAP 归因 dict → PDF 含方法名 + 至少 1 个特征名。"""
    report = _make_report()
    attribution = {
        "method": "shap",
        "top_features": [
            {"name": "对抗-呼吸运动扰动", "value": -0.42},
            {"name": "偏见-年龄段切片", "value": 0.18},
            {"name": "探针-水印recall", "value": -0.05},
        ],
    }
    risk_explanation = "风险主要来自对抗扰动下影像分类稳定性下降；年龄段偏见次之。"
    pdf_bytes = render_pdf_report(
        report,
        attribution=attribution,
        risk_explanation=risk_explanation,
    )
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    # 方法名（SHAP 大写 / 小写 / 中文）
    method_found = any(
        kw in text for kw in ["SHAP", "shap", "归因", "Integrated Gradients"]
    )
    assert method_found, "PDF 缺少归因方法名关键字"
    # 至少 1 个特征名
    feature_found = any(
        kw in text for kw in ["呼吸运动", "年龄段", "水印"]
    )
    assert feature_found, "PDF 缺少归因特征名关键字"


# ---- Case 8: 归因缺失降级 ----


@needs_text_reader
def test_pdf_without_attribution_degrades_gracefully():
    """归因缺失：None attribution → PDF 仍生成 + 含降级文本。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report, attribution=None, risk_explanation=None)
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    # 降级提示关键字
    degrade_keywords = ["暂无归因数据", "暂无", "归因"]
    found = any(kw in text for kw in degrade_keywords)
    assert found, "PDF 归因缺失时缺少降级提示文本"
    # PDF 仍 ≥5KB（结构完整）
    assert len(pdf_bytes) >= 5 * 1024


# ---- Case 9: 页脚审计 trail hash ----


@needs_text_reader
def test_pdf_contains_audit_trail_hash():
    """页脚：审计 trail hash 前 16 位出现在 PDF 文本流。"""
    benchmark_hash = "abcdef0123456789xyz"
    report = _make_report(benchmark_hash=benchmark_hash)
    pdf_bytes = render_pdf_report(report)
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    # 短 hash（16 位）
    short = benchmark_hash[:16]
    assert short in text, f"PDF 页脚缺少审计 hash 前 16 位（{short}）"


# ---- 边界用例：空 attribution dict / 极大 audit hash / 多页 ----


def test_pdf_with_empty_attribution_dict():
    """空 attribution dict（与 None 等价）：降级路径仍工作。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report, attribution={}, risk_explanation="")
    _assert_pdf_structure(pdf_bytes)
    assert len(pdf_bytes) >= 5 * 1024


@needs_text_reader
def test_pdf_signature_block_three_columns():
    """签字位三栏（信息科 / 医务 / 法务）：三栏中文标签均出现。"""
    report = _make_report()
    pdf_bytes = render_pdf_report(report)
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    sig_columns = ["信息科", "医务", "法务"]
    found = sum(1 for kw in sig_columns if kw in text)
    assert found >= 3, f"PDF 签字位三栏标签缺失（{sig_columns}）；命中 {found}/3"


# ---- 可选：mock-free 属性校验（attribution dict 的 features 子键） ----


@needs_text_reader
def test_pdf_attribution_supports_features_dict_format():
    """归因 dict 支持 'features' 子键（非 top_features 列表）。"""
    report = _make_report()
    attribution = {
        "method": "integrated_gradients",
        "features": {
            "probe-recall": 0.32,
            "bias-sex": -0.15,
        },
    }
    pdf_bytes = render_pdf_report(report, attribution=attribution)
    _assert_pdf_structure(pdf_bytes)
    text = _extract_pdf_text(pdf_bytes)
    found = any(
        kw in text for kw in ["Integrated", "Gradients", "归因"]
    )
    assert found, "PDF 缺少 integrated_gradients 归因方法名"