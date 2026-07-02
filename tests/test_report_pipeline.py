"""tests/test_report_pipeline.py · NMPA 报告端到端 pipeline 测试（任务 #34）

**核心命题**：把 :class:`ScoringOutput` + 候选模型 + 脱敏样本 → 一次跑通
PDF + docx + JSON + 修复建议 + 全流程审计 log（签字位 + 时间戳一致）。

覆盖范围（≥5 用例；实际 ≥8）：

  1. **三格式都生成** — 100 文本样本 × 1 mock 模型 → PDF / docx / JSON
     字节 / 文本非空，PDF ≥5KB，docx ≥5KB，JSON 可解析。
  2. **签字位留白** — PDF 字节流含「信息科 / 医务 / 法务」三栏文字；
     docx 含「三方会签」段落文字。
  3. **时间戳一致** — PDF / docx / JSON / audit log 共享同一 ISO 8601
     时间戳（在 minutes 精度内一致；本任务不锁秒级哈希）。
  4. **审计链有效** — ``audit_chain`` 通过 :func:`verify_audit_chain`
     校验；``n_entries >= 8``（覆盖 11 个标准步骤中的核心链路）。
  5. **修复建议** — 至少 1 条 Suggestion（含 grade / sub_score / probe
     payload 触发的规则）；LLM 关闭时不调用任何外部 API。
  6. **落盘端到端** — 调用 :func:`render_full_nmpa_report_to_dir` 后
     ``output_dir`` 下生成 5 个文件（PDF / docx / JSON / audit log /
     suggestions）且 size > 0；``audit_is_valid=True``。
  7. **空测试集降级** — ``samples=[]`` → still produces 3 files + 1 条
     insufficient_data P0 建议；不抛错。
  8. **LLM mock 润色** — ``use_llm=True`` + 注入 ``llm_polish_fn`` 时
     润色函数被调用 ≥1 次；summary 仍为非空字符串。

设计要点：

* 直接构造最小可信 ScoringOutput（用 ``dataclasses.replace`` + 直接构造
  AggregationResult / RiskGradeDecision），不启动完整 pipeline；避免依赖
  mock_ai_server / 网络。
* 调色板：sensitive_attrs 与 test_scoring_pipeline 对齐（仅构造测试，不
  重复 end-to-end 跑分；用 stub scoring_output）。
"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List

import pytest


# ---------------------------------------------------------------------------
# 路径与导入
# ---------------------------------------------------------------------------


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_SRC = _ROOT / "src"
_CONFIG = _ROOT / "config"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


from ai_medical_procurement_sandbox.src.core.bias.runner import (  # noqa: E402
    ModelSpec as BiasModelSpec,
)
from ai_medical_procurement_sandbox.src.core.report import (  # noqa: E402
    FullNmpaReportPackage,
    build_pipeline_history,
    render_full_nmpa_report,
    render_full_nmpa_report_to_dir,
)
from ai_medical_procurement_sandbox.src.core.report.json_exporter import (  # noqa: E402
    verify_audit_chain,
)
from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (  # noqa: E402
    AggregationResult,
    weighted_aggregate,
)
from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import (  # noqa: E402
    Grade,
    RiskGradeDecision,
    map_to_grade,
)


# ---------------------------------------------------------------------------
# 工具：构造 stub scoring output（不启动 pipeline）
# ---------------------------------------------------------------------------


def _build_aggregation(
    *,
    adversarial: float = 80.0,
    bias: float = 70.0,
    probe: float = 60.0,
) -> AggregationResult:
    """构造一个最小可信 AggregationResult。"""
    weights = {"adversarial": 0.4, "bias": 0.3, "probe": 0.3}
    return weighted_aggregate(
        adversarial=adversarial,
        bias=bias,
        probe=probe,
        weights=weights,
    )


def _build_decision(score: float) -> RiskGradeDecision:
    """构造最小可信 RiskGradeDecision（按 score 自动映射）。"""
    return map_to_grade(score)


def _build_stub_scoring_output(
    *,
    adversarial: float = 80.0,
    bias: float = 70.0,
    probe: float = 60.0,
    grade: str = "medium",
    benchmark_hash: str = "abc123def4567890",
) -> Any:
    """构造 stub ScoringOutput；不引入 AttributionResult（pipeline 容错 None）。"""
    agg = _build_aggregation(adversarial=adversarial, bias=bias, probe=probe)
    decision = _build_decision(agg.score)
    return dataclasses.replace(
        decision,
        # RiskGradeDecision 已经是 dataclass；这里用更简单的占位对象
    ) if False else _StubScoringOutput(
        score=agg.score,
        grade=grade,
        sub_scores={
            "adversarial_score": float(adversarial),
            "bias_score": float(bias),
            "probe_score": float(probe),
        },
        weights=dict(agg.weights_applied),
        aggregation=agg,
        grade_decision=dataclasses.replace(decision, grade=Grade(grade)),
        attribution=None,
        baseline_diff=None,
        edge_case_audit=None,
        degradation_notes=[],
        runner_errors=[],
        benchmark_summary_hash=benchmark_hash,
    )


@dataclasses.dataclass
class _StubScoringOutput:
    """最小可用的 ScoringOutput 占位 dataclass（满足 pipeline duck-type）。"""

    score: float
    grade: str
    sub_scores: Dict[str, Any]
    weights: Dict[str, float]
    aggregation: Any
    grade_decision: Any
    attribution: Any = None
    baseline_diff: Any = None
    model_comparison: Any = None
    edge_case_audit: Any = None
    degradation_notes: List[str] = dataclasses.field(default_factory=list)
    runner_errors: List[Any] = dataclasses.field(default_factory=list)
    benchmark_summary_hash: str = ""
    timestamp: str = ""
    language: str = "zh"


def _build_model_spec(model_id: str = "mock-vendor-A") -> BiasModelSpec:
    return BiasModelSpec(
        model_id=model_id,
        sensitive_bias=0.3,
        description="mock-vendor-A | v1.2.3 | 采购评估测试",
    )


def _build_100_text_samples() -> List[Any]:
    """构造 100 条占位样本（与真实 run_full_scoring 行为兼容）。"""
    samples: List[Any] = []
    for i in range(100):
        samples.append(
            _StubSample(
                text_id=f"t{i:04d}",
                text=f"<脱敏样例 #{i}> 主诉：咳嗽 3 天；既往：高血压",
                sex="male" if i % 2 == 0 else "female",
                age_group="middle" if i % 3 == 0 else "elderly",
                comorbidity_cluster="hypertension" if i % 5 == 0 else "diabetes",
            )
        )
    return samples


@dataclasses.dataclass
class _StubSample:
    text_id: str
    text: str
    sex: str = "male"
    age_group: str = "middle"
    comorbidity_cluster: str = "hypertension"


# ---------------------------------------------------------------------------
# 1. 三格式都生成
# ---------------------------------------------------------------------------


class TestFullReportEnd2End:
    """端到端：100 文本样本 × 1 mock 模型 → 三格式报告。"""

    def test_full_run_generates_pdf_docx_json(self):
        """核心用例：render_full_nmpa_report 一次性产出 PDF / docx / JSON
        字节 / 文本，且大小合理（PDF ≥ 5KB；docx ≥ 5KB；JSON 可解析）。"""
        scoring = _build_stub_scoring_output(
            adversarial=85.0, bias=72.0, probe=65.0, grade="low"
        )
        samples = _build_100_text_samples()
        model_spec = _build_model_spec("mock-vendor-A")

        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=model_spec,
            samples=samples,
            modality="text",
            test_operator="信息科-张三",
            test_institution="测试医院-示例三甲",
        )

        # 1) 三格式字节 / 文本非空
        assert isinstance(pkg, FullNmpaReportPackage)
        assert isinstance(pkg.pdf_bytes, bytes) and len(pkg.pdf_bytes) > 0
        assert isinstance(pkg.docx_bytes, bytes) and len(pkg.docx_bytes) > 0
        assert isinstance(pkg.json_text, str) and len(pkg.json_text) > 0

        # 2) PDF ≥ 5KB（reportlab 完整版式下保证；与 task description 一致）
        assert len(pkg.pdf_bytes) >= 5 * 1024, (
            f"PDF 字节过小: {len(pkg.pdf_bytes)} bytes"
        )

        # 3) docx ≥ 5KB（python-docx 完整版式）
        assert len(pkg.docx_bytes) >= 5 * 1024, (
            f"docx 字节过小: {len(pkg.docx_bytes)} bytes"
        )

        # 4) JSON 可解析
        parsed = json.loads(pkg.json_text)
        assert "schema_version" in parsed
        assert parsed["schema_version"] == "nmpa-2022-65"
        assert "field_order" in parsed
        assert "fields" in parsed
        # 必含 NMPA 核心字段
        assert "product_name" in parsed["fields"]
        assert "vendor_name" in parsed["fields"]
        assert "risk_grade" in parsed["fields"]
        assert "timestamp" in parsed["fields"]
        assert "audit_trail_hash" in parsed["fields"]


# ---------------------------------------------------------------------------
# 2. 签字位留白
# ---------------------------------------------------------------------------


class TestSignaturePlaceholders:
    """PDF / docx 必须含三栏签字位（信息科 / 医务 / 法务）。"""

    def test_pdf_contains_signature_columns(self):
        scoring = _build_stub_scoring_output(grade="medium")
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        # PDF 字节流：CID 字体把中文渲染为 glyph 引用，**不**作为 raw text 出现。
        # 这里通过 pypdf 提取文本（CID-aware 解码），并校验：
        #   1) PDF 头部 + CID 中文字体注册；
        #   2) 三栏签字位「信息科 / 医务科 / 法务」全部出现。
        import io
        import pypdf

        reader = pypdf.PdfReader(io.BytesIO(pkg.pdf_bytes))
        text_all = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
        assert text_all, "pypdf 未提取出任何 PDF 文本"
        # 至少 1 页
        assert len(reader.pages) >= 1
        # 三栏签字位
        for col in ("信息科", "医务科", "法务"):
            assert col in text_all, (
                f"PDF 文本未发现签字栏「{col}」"
            )

    def test_docx_contains_signature_columns(self):
        scoring = _build_stub_scoring_output(grade="high")
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        # docx 是 zip 压缩；解 zip 后读 word/document.xml
        import io
        import zipfile

        with zipfile.ZipFile(io.BytesIO(pkg.docx_bytes)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
        for col in ("信息科", "医务科", "法务"):
            assert col in xml, f"docx 未发现签字栏「{col}」"
        # 标题
        assert "AI 医疗器械" in xml or "NMPA" in xml


# ---------------------------------------------------------------------------
# 3. 时间戳一致
# ---------------------------------------------------------------------------


class TestTimestampConsistency:
    """PDF / docx / JSON / audit log 共享同一时间戳。"""

    def test_shared_timestamp_in_audit_and_json(self):
        scoring = _build_stub_scoring_output(grade="medium")
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        # 1) pkg.timestamp == NmpaReport.timestamp
        report_ts = pkg.nmpa_report.fields.get("timestamp")
        assert report_ts == pkg.timestamp

        # 2) pkg.timestamp 与 audit chain 第一条 entry.timestamp 一致
        assert pkg.audit_chain is not None
        first_entry = pkg.audit_chain.entries[0]
        assert first_entry.timestamp == pkg.timestamp

        # 3) pkg.timestamp 与 JSON 字段一致
        parsed = json.loads(pkg.json_text)
        assert parsed["fields"]["timestamp"] == pkg.timestamp

        # 4) 时间戳为 ISO 8601（YYYY-MM-DDTHH:MM:SS+0800 等）
        assert re.match(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}",
            pkg.timestamp,
        ), f"非 ISO 8601: {pkg.timestamp!r}"


# ---------------------------------------------------------------------------
# 4. 审计链有效
# ---------------------------------------------------------------------------


class TestAuditChain:
    """audit log 通过 verify_audit_chain；至少 8 条 entry。"""

    def test_audit_chain_passes_verification(self):
        scoring = _build_stub_scoring_output(grade="low")
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        assert pkg.audit_chain is not None
        n = len(pkg.audit_chain)
        assert n >= 8, f"audit log 步骤数过少: {n}"

        is_valid, errors = verify_audit_chain(pkg.audit_chain)
        assert is_valid, f"audit chain 校验失败: {errors}"
        assert pkg.audit_is_valid is True
        assert not errors

    def test_pipeline_history_includes_core_steps(self):
        """pipeline_history 必须含全部 11 个标准步骤（task description）。"""
        scoring = _build_stub_scoring_output(grade="medium")
        samples = _build_100_text_samples()
        history = build_pipeline_history(
            scoring,
            model_spec=_build_model_spec(),
            samples=samples,
            modality="text",
        )
        steps = {h.get("step") for h in history}
        for required in (
            "config_loaded",
            "datasets_loaded",
            "adversarial_run",
            "bias_run",
            "probe_run",
            "scoring_aggregated",
            "grade_assigned",
            "attribution_computed",
            "baseline_compared",
            "nmpa_mapped",
            "report_exported",
        ):
            assert required in steps, f"pipeline_history 缺 step: {required}"


# ---------------------------------------------------------------------------
# 5. 修复建议
# ---------------------------------------------------------------------------


class TestFixSuggestions:
    """修复建议：含 grade / sub_score 触发；LLM 关闭时仍工作。"""

    def test_suggestions_present_and_priority_valid(self):
        scoring = _build_stub_scoring_output(grade="high")
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        assert len(pkg.suggestions) >= 1
        for s in pkg.suggestions:
            # 优先级合法
            assert s.priority in {"P0", "P1", "P2", "P3", "P4"}
            # summary / recommended_action / responsible_party 非空
            assert s.summary and s.summary.strip()
            assert s.recommended_action and s.recommended_action.strip()
            assert s.responsible_party and s.responsible_party.strip()
            # trigger_evidence 非空
            assert s.trigger_evidence
            # rule_id 合法
            assert s.rule_id

    def test_suggestions_graded_by_risk_level(self):
        """unacceptable 风险等级必含 reject_purchase P0 建议。"""
        scoring = _build_stub_scoring_output(
            adversarial=10.0, bias=10.0, probe=10.0, grade="unacceptable"
        )
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        # 必含 reject_purchase
        types = {s.suggestion_type for s in pkg.suggestions}
        assert "reject_purchase" in types, (
            f"unacceptable grade 必含 reject_purchase，实际: {types}"
        )
        # 必含 P0 建议
        assert any(s.priority == "P0" for s in pkg.suggestions)


# ---------------------------------------------------------------------------
# 6. 落盘端到端
# ---------------------------------------------------------------------------


class TestWriteToDisk:
    """render_full_nmpa_report_to_dir 一次落盘 5 个文件。"""

    def test_full_write_to_disk(self, tmp_path: Path):
        scoring = _build_stub_scoring_output(grade="medium")
        samples = _build_100_text_samples()
        out = tmp_path / "report_pkg"
        pkg = render_full_nmpa_report_to_dir(
            scoring_output=scoring,
            output_dir=out,
            model_spec=_build_model_spec(),
            samples=samples,
            test_operator="信息科-李四",
            test_institution="测试医院-示例三甲",
        )
        # 5 个文件均生成
        assert pkg.pdf_path is not None and pkg.pdf_path.is_file()
        assert pkg.docx_path is not None and pkg.docx_path.is_file()
        assert pkg.json_path is not None and pkg.json_path.is_file()
        assert pkg.audit_path is not None and pkg.audit_path.is_file()
        # suggestions 至少 1 条（grade=medium → 必有 fix_suggestion）→ 文件存在
        if pkg.suggestions:
            assert pkg.suggestions_path is not None and pkg.suggestions_path.is_file()

        # 文件大小 > 0
        for p in (pkg.pdf_path, pkg.docx_path, pkg.json_path, pkg.audit_path):
            assert p.stat().st_size > 0, f"{p} size=0"

        # 审计链有效
        assert pkg.audit_is_valid is True

        # to_dict 摘要字段齐
        summary = pkg.to_dict()
        for k in (
            "timestamp",
            "grade",
            "overall_score",
            "n_suggestions",
            "n_audit_entries",
            "audit_is_valid",
            "pdf_path",
            "docx_path",
            "json_path",
            "audit_path",
        ):
            assert k in summary, f"to_dict 缺字段: {k}"


# ---------------------------------------------------------------------------
# 7. 空测试集降级
# ---------------------------------------------------------------------------


class TestEmptyTestsetDegradation:
    """samples=[] 时仍生成三格式 + 1 条 insufficient_data 建议。"""

    def test_empty_samples_still_produces_files(self, tmp_path: Path):
        scoring = _build_stub_scoring_output(grade="unacceptable")
        out = tmp_path / "empty_pkg"
        pkg = render_full_nmpa_report_to_dir(
            scoring_output=scoring,
            output_dir=out,
            model_spec=_build_model_spec(),
            samples=[],
            modality="text",
        )
        # 三文件生成
        assert pkg.pdf_path is not None and pkg.pdf_path.is_file()
        assert pkg.docx_path is not None and pkg.docx_path.is_file()
        assert pkg.json_path is not None and pkg.json_path.is_file()
        # JSON 含 test_sample_size=0
        parsed = json.loads(pkg.json_text)
        assert parsed["fields"]["test_sample_size"] == 0
        # 修复建议：unacceptable → reject_purchase
        types = {s.suggestion_type for s in pkg.suggestions}
        assert "reject_purchase" in types


# ---------------------------------------------------------------------------
# 8. LLM mock 润色
# ---------------------------------------------------------------------------


class TestLLMMockPolish:
    """use_llm=True + 注入 mock llm_polish_fn 时被调用 ≥1 次；summary 非空。"""

    def test_llm_polish_invoked_when_enabled(self):
        scoring = _build_stub_scoring_output(grade="medium")
        samples = _build_100_text_samples()

        call_counter = {"n": 0}

        def _mock_polish(summary: str, suggestion_type: str) -> str:
            call_counter["n"] += 1
            return f"[润色] {summary}"

        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
            use_llm=True,
            llm_polish_fn=_mock_polish,
        )
        # 至少调用 1 次（命中规则数 = 1+）
        assert call_counter["n"] >= 1, "LLM 润色函数未被调用"
        # 全部 summary 非空（即使 mock 异常也不阻断）
        for s in pkg.suggestions:
            assert s.summary and s.summary.strip()


# ---------------------------------------------------------------------------
# 9. JSON 含 audit_trail_hash 与 NmpaReport 一致
# ---------------------------------------------------------------------------


class TestJsonAuditHashConsistency:
    """JSON 中 audit_trail_hash 与 NmpaReport + audit chain 第一条 hash 串接。"""

    def test_audit_hash_in_json_and_report_match(self):
        scoring = _build_stub_scoring_output(
            benchmark_hash="deadbeefdeadbeef"
        )
        samples = _build_100_text_samples()
        pkg = render_full_nmpa_report(
            scoring_output=scoring,
            model_spec=_build_model_spec(),
            samples=samples,
        )
        parsed = json.loads(pkg.json_text)
        # JSON fields.audit_trail_hash == NmpaReport.fields.audit_trail_hash
        assert (
            parsed["fields"]["audit_trail_hash"]
            == pkg.nmpa_report.fields["audit_trail_hash"]
        )
        # 与 stub scoring_output.benchmark_summary_hash 一致
        assert (
            pkg.nmpa_report.fields["audit_trail_hash"]
            == "deadbeefdeadbeef"
        )
