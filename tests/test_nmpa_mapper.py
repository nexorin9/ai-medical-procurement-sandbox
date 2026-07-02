"""tests/test_nmpa_mapper.py · NMPA 字段映射器测试（任务 #29）

**核心命题**：把 :class:`ScoringOutput` + 模型规格 + 测试集样本 → 一份
按 ``config/nmpa_fields.yaml`` 字段顺序排列的 :class:`NmpaReport`。

覆盖范围（≥5 用例；实际 8+）：

  1. **基础映射** — 给定完整 ScoringOutput + model_spec + 100 文本样本
     → NmpaReport 含全部 18 个 YAML 字段且字段顺序与 YAML 一致。
  2. **必填字段非空** — 所有 ``required: true`` 字段均非空字符串 / 非 None。
  3. **timestamp ISO 8601** — 默认 / 自定义 timestamp 均为合法 ISO 8601；
     拒绝 ``None`` / ``"None"`` / 空字符串。
  4. **字段顺序与 YAML 一致** — ``report.field_order`` 与 YAML 字段顺序
     严格相等（位置、长度）。
  5. **枚举字段校验** — ``modality`` / ``risk_grade`` 越界时抛 ValueError。
  6. **默认值降级** — ``mitigation_measures=None`` → 自动生成基于规则的
     默认文本（含 grade / sub_scores 关键词）。
  7. **JSON round-trip** — ``NmpaReport.to_json()`` 解析回 dict 后关键字段
     严格相等。
  8. **空测试集边界** — ``samples=[]`` → ``test_sample_size=0`` / 默认
     mitigation 仍生成；不抛错。
  9. **审计 hash 透传** — ``ScoringOutput.benchmark_summary_hash`` 严格
     复制到 ``audit_trail_hash``。
 10. **to_dict 输出顺序稳定** — ``report.to_dict()`` 的 key 列表 == YAML
     字段顺序。

设计要点：

* 测试构造**最小可信** ScoringOutput（用 ``dataclasses.replace`` / 直接
  构造），不必启动完整 pipeline；避免依赖 mock_ai_server 与网络。
* 直接 import :func:`map_to_nmpa_fields`，验证字段映射契约即可。
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import sys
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
    ModelSpec,
)
from ai_medical_procurement_sandbox.src.core.report import (  # noqa: E402
    NmpaReport,
    map_to_nmpa_fields,
    render_nmpa_dict,
    write_nmpa_json,
)
from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (  # noqa: E402
    AggregationResult,
    weighted_aggregate,
)
from ai_medical_procurement_sandbox.src.core.scoring.edge_cases import (  # noqa: E402
    EdgeCaseAudit,
)
from ai_medical_procurement_sandbox.src.core.scoring.pipeline import (  # noqa: E402
    ScoringOutput,
)
from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import (  # noqa: E402
    Grade,
    RiskGradeDecision,
    map_to_grade,
)


# ---------------------------------------------------------------------------
# 工具：构造最小可用 ScoringOutput / ModelSpec / samples
# ---------------------------------------------------------------------------


def _make_scoring_output(
    score: float = 72.5,
    grade: str = "medium",
    adv: float = 80.0,
    bias: float = 70.0,
    probe: float = 65.0,
    benchmark_hash: str = "abc123def4567890",
    timestamp: str = "2026-06-30T15:30:00+08:00",
    sub_score_none: bool = False,
) -> ScoringOutput:
    # 实际 ScoringOutput.sub_scores 使用 'adversarial'/'bias'/'probe' 作 key
    # （与 scoring.aggregator.ADVERSARIAL_KEY 等常量一致）
    weights = {"adversarial": 0.4, "bias": 0.3, "probe": 0.3}
    sub_scores: Dict[str, Any] = (
        {"adversarial": None, "bias": None, "probe": None}
        if sub_score_none
        else {"adversarial": adv, "bias": bias, "probe": probe}
    )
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
        timestamp=timestamp,
        language="zh",
    )


def _make_model_spec(
    model_id: str = "vendor-A-v1",
    description: str = "Vendor A | v2.3.1 | 影像推理",
    sensitive_bias: float = 0.1,
) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        sensitive_bias=sensitive_bias,
        description=description,
        vendor_endpoint=None,
        api_key=None,
    )


def _make_text_samples(n: int = 100) -> List[Any]:
    """合成 N 条 TextSample（带 sex / age_group / comorbidity_cluster）。"""
    from ai_medical_procurement_sandbox.src.core.datasets.schemas import (
        Modality,
        SensitiveAttr,
        TextSample,
    )

    sexes = ["male", "female", "unknown"]
    age_groups = ["young_adult", "middle_aged", "senior"]
    comorbs = ["none", "cardiovascular", "metabolic"]
    out: List[TextSample] = []
    for i in range(n):
        out.append(
            TextSample(
                text_id=f"<EXAMPLE_ID_{i:03d}>",
                source="synthetic-test-fixture",
                modality=Modality.TEXT,
                label="mild",
                text=f"<EXAMPLE_NOTE_{i}> 病人主诉：略。",
                sensitive_attr=SensitiveAttr(
                    sex=sexes[i % len(sexes)],
                    age_group=age_groups[i % len(age_groups)],
                    comorbidity_cluster=comorbs[i % len(comorbs)],
                ),
            )
        )
    return out


def _expected_yaml_field_order() -> List[str]:
    """直接读 config/nmpa_fields.yaml 的字段顺序。"""
    import yaml

    with (_CONFIG / "nmpa_fields.yaml").open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return [f["field_name"] for f in data["nmpa_fields"]]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scoring_output() -> ScoringOutput:
    return _make_scoring_output()


@pytest.fixture
def model_spec() -> ModelSpec:
    return _make_model_spec()


@pytest.fixture
def samples() -> List[Any]:
    return _make_text_samples(100)


@pytest.fixture
def yaml_field_order() -> List[str]:
    return _expected_yaml_field_order()


# ---------------------------------------------------------------------------
# 用例 1：基础映射 + 字段顺序
# ---------------------------------------------------------------------------


def test_basic_mapping_returns_all_yaml_fields(
    scoring_output, model_spec, samples, yaml_field_order
):
    """给定完整上下文，NmpaReport 应含全部 YAML 字段且顺序一致。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
        test_operator="信息科-张三",
        test_institution="测试医院",
    )
    assert isinstance(report, NmpaReport)
    # 字段数与 YAML 一致
    assert len(report.fields) == len(yaml_field_order)
    # 顺序与 YAML 一致
    assert list(report.fields.keys()) == yaml_field_order
    # field_order 元数据也一致
    assert report.field_order == yaml_field_order


# ---------------------------------------------------------------------------
# 用例 2：必填字段非空
# ---------------------------------------------------------------------------


def test_required_fields_are_non_empty(
    scoring_output, model_spec, samples, yaml_field_order
):
    """所有 YAML 标记 required 的字段均非 None / 非空字符串。"""
    import yaml

    with (_CONFIG / "nmpa_fields.yaml").open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    required_names = {f["field_name"] for f in data["nmpa_fields"] if f.get("required")}

    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    for name in required_names:
        assert name in report.fields, f"required field '{name}' missing"
        v = report.fields[name]
        assert v is not None, f"required field '{name}' is None"
        if isinstance(v, str):
            assert v.strip(), f"required field '{name}' is empty string"
        if isinstance(v, (list, dict)):
            assert len(v) > 0, f"required field '{name}' is empty container"


# ---------------------------------------------------------------------------
# 用例 3：timestamp ISO 8601
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ts_value",
    [
        "2026-06-30T15:30:00+08:00",
        "2026-06-30T15:30:00Z",
        "2026-01-01T00:00:00",
    ],
)
def test_custom_timestamp_iso8601_accepted(
    ts_value, scoring_output, model_spec, samples
):
    """合法的 ISO 8601 字符串应被接受。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
        timestamp=ts_value,
    )
    assert report.fields["timestamp"] == ts_value


def test_default_timestamp_is_iso8601(scoring_output, model_spec, samples):
    """未指定 timestamp 时自动生成 ISO 8601（含时区）。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    ts = report.fields["timestamp"]
    assert isinstance(ts, str) and len(ts) >= 10
    assert ts[4] == "-" and ts[7] == "-"
    # 含 'T' 分隔符（ISO 8601 严格形式）
    assert "T" in ts


@pytest.mark.parametrize(
    "bad_ts",
    ["", "None", "null", "not-a-date"],
)
def test_invalid_timestamp_rejected(bad_ts, scoring_output, model_spec, samples):
    """非法 timestamp 字符串应抛 ValueError。"""
    with pytest.raises(ValueError):
        map_to_nmpa_fields(
            scoring_output,
            model_spec=model_spec,
            samples=samples,
            modality="text",
            timestamp=bad_ts,
        )


def test_none_timestamp_uses_default(scoring_output, model_spec, samples):
    """timestamp=None 是「使用默认」语义（文档约定），不抛错。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
        timestamp=None,
    )
    ts = report.fields["timestamp"]
    assert isinstance(ts, str) and len(ts) >= 10
    assert "T" in ts


# ---------------------------------------------------------------------------
# 用例 4：字段顺序与 YAML 严格一致
# ---------------------------------------------------------------------------


def test_field_order_strict_matches_yaml(
    scoring_output, model_spec, samples, yaml_field_order
):
    """field_order 列表与 YAML 字段顺序逐一相等。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    assert report.field_order == yaml_field_order
    # to_dict 输出顺序亦如此
    assert list(report.to_dict().keys()) == yaml_field_order


# ---------------------------------------------------------------------------
# 用例 5：枚举字段校验（modality / risk_grade）
# ---------------------------------------------------------------------------


def test_invalid_modality_rejected(scoring_output, model_spec, samples):
    """modality 不在枚举中时抛 ValueError。"""
    with pytest.raises(ValueError, match="modality"):
        map_to_nmpa_fields(
            scoring_output,
            model_spec=model_spec,
            samples=samples,
            modality="audio",  # not in allowed
        )


def test_invalid_grade_rejected(scoring_output, model_spec, samples):
    """risk_grade 越界时抛 ValueError（构造非法 ScoringOutput 注入）。"""
    bad = dataclasses.replace(scoring_output, grade="unknown-grade-xyz")
    with pytest.raises(ValueError, match="risk_grade"):
        map_to_nmpa_fields(
            bad,
            model_spec=model_spec,
            samples=samples,
            modality="text",
        )


# ---------------------------------------------------------------------------
# 用例 6：mitigation_measures 默认值降级
# ---------------------------------------------------------------------------


def test_mitigation_default_when_none(scoring_output, model_spec, samples):
    """mitigation_measures=None → 自动生成含 grade / sub_scores 关键词的文本。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
        mitigation_measures=None,
    )
    m = report.fields["mitigation_measures"]
    assert isinstance(m, str) and m.strip()
    # 至少含综合风险等级关键词
    assert "综合风险等级" in m
    # 含至少一个子分项关键词
    assert ("对抗鲁棒性" in m) or ("偏见公平性" in m) or ("探针隐私" in m) or ("建议" in m)


def test_mitigation_explicit_value_preserved(scoring_output, model_spec, samples):
    """显式给定 mitigation_measures 时直接采用，不做替换。"""
    text = "信息科 + 医务 + 法务三方会签后纳入采购评估附件。"
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
        mitigation_measures=text,
    )
    assert report.fields["mitigation_measures"] == text


# ---------------------------------------------------------------------------
# 用例 7：JSON round-trip
# ---------------------------------------------------------------------------


def test_json_roundtrip_preserves_fields(scoring_output, model_spec, samples):
    """NmpaReport.to_json() → json.loads → 关键字段严格相等。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    s = report.to_json()
    parsed = json.loads(s)
    # 关键字段逐一断言
    assert parsed["product_name"] == report.fields["product_name"]
    assert parsed["vendor_name"] == report.fields["vendor_name"]
    assert parsed["vendor_version"] == report.fields["vendor_version"]
    assert parsed["risk_grade"] == report.fields["risk_grade"]
    assert parsed["modality"] == "text"
    assert parsed["test_operator"] == report.fields["test_operator"]
    assert parsed["test_sample_size"] == 100
    assert parsed["audit_trail_hash"] == scoring_output.benchmark_summary_hash


# ---------------------------------------------------------------------------
# 用例 8：空测试集边界
# ---------------------------------------------------------------------------


def test_empty_samples_zero_size(scoring_output, model_spec):
    """samples=[] → test_sample_size=0，仍生成合法 NmpaReport。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=[],
        modality="text",
    )
    assert report.fields["test_sample_size"] == 0
    assert report.fields["modality"] == "text"
    # 仍含 mitigation 默认文本
    assert report.fields["mitigation_measures"]


# ---------------------------------------------------------------------------
# 用例 9：audit_trail_hash 透传
# ---------------------------------------------------------------------------


def test_audit_trail_hash_passthrough(scoring_output, model_spec, samples):
    """ScoringOutput.benchmark_summary_hash 严格复制到 audit_trail_hash。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    assert (
        report.fields["audit_trail_hash"] == scoring_output.benchmark_summary_hash
    )


def test_audit_trail_hash_fallback_when_empty(model_spec, samples):
    """ScoringOutput.benchmark_summary_hash='' 时仍填占位（不抛错）。"""
    so = _make_scoring_output(benchmark_hash="")
    report = map_to_nmpa_fields(
        so,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    assert report.fields["audit_trail_hash"]  # 非空


# ---------------------------------------------------------------------------
# 用例 10：vendor 信息抽取
# ---------------------------------------------------------------------------


def test_vendor_info_from_description_with_pipe():
    """description='A | v1.2.3 | note' → vendor_name='A' / version='v1.2.3'。"""
    spec = _make_model_spec(description="Vendor X | v1.2.3 | 文本分类")
    so = _make_scoring_output()
    report = map_to_nmpa_fields(
        so, model_spec=spec, samples=_make_text_samples(5), modality="text"
    )
    assert report.fields["vendor_name"] == "Vendor X"
    assert report.fields["vendor_version"] == "v1.2.3"
    assert report.fields["product_name"] == "Vendor X | v1.2.3 | 文本分类"


def test_vendor_info_fallback_when_description_empty():
    """description='' → fallback 到 model_id + 'v1.0.0'。"""
    spec = _make_model_spec(description="", model_id="mock-model-Z")
    so = _make_scoring_output()
    report = map_to_nmpa_fields(
        so, model_spec=spec, samples=_make_text_samples(5), modality="text"
    )
    assert report.fields["vendor_name"] == "mock-model-Z"
    assert report.fields["vendor_version"] == "v1.0.0"


# ---------------------------------------------------------------------------
# 用例 11：to_dict 顺序稳定 + render_nmpa_dict 一致
# ---------------------------------------------------------------------------


def test_to_dict_and_render_consistent(scoring_output, model_spec, samples, yaml_field_order):
    """report.to_dict() 与 render_nmpa_dict(report) 输出完全一致。"""
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    a = report.to_dict()
    b = render_nmpa_dict(report)
    assert a == b
    assert list(a.keys()) == yaml_field_order


# ---------------------------------------------------------------------------
# 用例 12：write_nmpa_json 落盘可解析
# ---------------------------------------------------------------------------


def test_write_nmpa_json_to_disk(tmp_path, scoring_output, model_spec, samples):
    """write_nmpa_json 落盘后文件存在且可被 json.loads 解析。"""
    out = tmp_path / "nmpa_report.json"
    report = map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
    )
    write_nmpa_json(report, out)
    assert out.exists()
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert parsed["risk_grade"] == report.fields["risk_grade"]
    assert parsed["modality"] == "text"


# ---------------------------------------------------------------------------
# 用例 13：sub_score=None 时的占位（仍能通过 required 校验）
# ---------------------------------------------------------------------------


def test_sub_scores_all_none_uses_zero_fallback(model_spec, samples):
    """三类分项全 None → adversarial/bias/probe_score 仍为合法 0–100 浮点。"""
    so = _make_scoring_output(sub_score_none=True)
    # 注意：grade 可能被强制降级为 unacceptable（map_to_grade 内置逻辑），
    # 我们只关心 mapper 不抛错。
    report = map_to_nmpa_fields(
        so, model_spec=model_spec, samples=samples, modality="text"
    )
    assert isinstance(report.fields["adversarial_score"], float)
    assert isinstance(report.fields["bias_score"], float)
    assert isinstance(report.fields["probe_score"], float)
    for k in ("adversarial_score", "bias_score", "probe_score"):
        assert 0.0 <= report.fields[k] <= 100.0