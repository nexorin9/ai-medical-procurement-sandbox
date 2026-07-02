"""tests/test_json_exporter.py · JSON 导出 + 全流程审计 log 测试（任务 #32）

**核心命题**：

1. :class:`NmpaReport` → 结构化 JSON 导出（schema 稳定、字段顺序与
   YAML 一致、``extra`` 透传）。
2. 全流程审计 log → JSONL 链式 hash（prev / entry / i-o hash 全部
   连续 + 自洽）。
3. 端到端落盘 + 校验：``export_full_nmpa_package`` 一次写 JSON
   + JSONL + 返回 ``is_chain_valid=True``。

覆盖范围（≥5 用例；实际 16+）：

  1. **JSON schema 完整** — 字段含 schema_version / language / field_order / fields，
     field_order 顺序与 YAML 一致。
  2. **JSON 字段顺序稳定** — to_dict 的 key 顺序 == YAML 顺序。
  3. **JSON 序列化 round-trip** — ``json.loads(text)`` 关键字段严格相等。
  4. **extra 透传** — 子分项 / 公平性 / 归因摘要 透传至 ``extra`` 字段。
  5. **审计 entry 自洽** — entry_hash = sha256(prev+step+ts+i+o+op) 一致。
  6. **审计链连续** — 多步 entry 的 prev_hash 严格衔接。
  7. **审计链校验通过** — :func:`verify_audit_chain` 返回 ``(True, [])``。
  8. **审计链断点检测** — 手动改中间 entry 的 output_hash →
     ``is_chain_valid=False`` + errors 列表非空。
  9. **时间戳 ISO 8601** — 所有 entry.timestamp 通过 ``_validate_iso8601``。
 10. **非法 step 拒绝** — 未知 step 名 → ValueError。
 11. **非法 prev_hash 拒绝** — 首条 prev_hash 非 genesis → ValueError。
 12. **空 audit log 落盘** — pipeline_history=None → audit_path 创建空文件。
 13. **端到端落盘** — ``export_full_nmpa_package`` → JSON + JSONL 全部
     存在 + is_chain_valid=True + n_audit_entries == len(history)。
 14. **hash 重算一致性** — 重新计算 entry.input_hash 应与原值相等。
 15. **payload 顺序无关** — dict key 顺序变化 → 同一 hash（sort_keys 保证）。
 16. **NmpaReport missing input 拒绝** — 非 NmpaReport 实例 → TypeError。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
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
    AuditLogChain,
    AuditLogEntry,
    NmpaReport,
    build_audit_entry,
    build_audit_log,
    export_full_nmpa_package,
    export_nmpa_json,
    map_to_nmpa_fields,
    verify_audit_chain,
    write_audit_log,
    write_nmpa_report_json,
)
from ai_medical_procurement_sandbox.src.core.report.json_exporter import (  # noqa: E402
    _AUDIT_STEP_ORDER,
    _GENESIS_PREV_HASH,
    _HASH_TRUNC,
    _json_safe,
    _stable_payload_hash,
    _validate_iso8601,
    _validate_step,
)


# ---------------------------------------------------------------------------
# 工具：构造最小可信 NmpaReport / ModelSpec / samples
# ---------------------------------------------------------------------------


def _make_model_spec() -> ModelSpec:
    return ModelSpec(
        model_id="vendor-A-v1",
        sensitive_bias=0.1,
        description="Vendor A | v2.3.1 | 影像推理",
        vendor_endpoint=None,
        api_key=None,
    )


def _make_samples(n: int = 10) -> List[Any]:
    """合成 N 条 TextSample（脱敏占位）。"""
    from ai_medical_procurement_sandbox.src.core.datasets.schemas import (
        Modality,
        SensitiveAttr,
        TextSample,
    )
    sexes = ["male", "female", "unknown"]
    age_groups = ["young_adult", "middle_aged", "senior"]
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
                    comorbidity_cluster="none",
                ),
            )
        )
    return out


@pytest.fixture
def model_spec() -> ModelSpec:
    return _make_model_spec()


@pytest.fixture
def samples() -> List[Any]:
    return _make_samples(10)


@pytest.fixture
def nmpa_report(model_spec, samples) -> NmpaReport:
    """最小可信 NmpaReport：100 文本 + 默认调参。"""
    from ai_medical_procurement_sandbox.src.core.scoring.aggregator import (
        weighted_aggregate,
    )
    from ai_medical_procurement_sandbox.src.core.scoring.edge_cases import (
        EdgeCaseAudit,
    )
    from ai_medical_procurement_sandbox.src.core.scoring.pipeline import (
        ScoringOutput,
    )
    from ai_medical_procurement_sandbox.src.core.scoring.risk_grade import (
        map_to_grade,
    )

    weights = {"adversarial": 0.4, "bias": 0.3, "probe": 0.3}
    sub_scores = {"adversarial": 80.0, "bias": 70.0, "probe": 60.0}
    agg = weighted_aggregate(80.0, 70.0, 60.0, weights=weights)
    decision = map_to_grade(agg.score, sub_scores=sub_scores)
    scoring_output = ScoringOutput(
        score=agg.score,
        grade=decision.grade.value,
        sub_scores=sub_scores,
        weights=dict(agg.weights_applied),
        aggregation=agg,
        grade_decision=decision,
        attribution=None,
        baseline_diff=None,
        model_comparison=None,
        edge_case_audit=EdgeCaseAudit(),
        degradation_notes=["ok"],
        runner_errors=[],
        benchmark_summary_hash="abc123def4567890",
        timestamp="2026-06-30T15:30:00+08:00",
        language="zh",
    )
    return map_to_nmpa_fields(
        scoring_output,
        model_spec=model_spec,
        samples=samples,
        modality="text",
        test_operator="信息科-张三",
        test_institution="测试医院",
    )


def _expected_yaml_field_order() -> List[str]:
    import yaml

    with (_CONFIG / "nmpa_fields.yaml").open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return [f["field_name"] for f in data["nmpa_fields"]]


# ---------------------------------------------------------------------------
# 用例 1：JSON schema 完整 + 字段顺序与 YAML 一致
# ---------------------------------------------------------------------------


def test_export_nmpa_json_schema_and_field_order(nmpa_report):
    """导出 JSON 含 schema_version / language / field_order / fields 四块；
    field_order 与 config/nmpa_fields.yaml 严格一致。"""
    text = export_nmpa_json(nmpa_report)
    obj = json.loads(text)
    assert set(obj.keys()) >= {"schema_version", "language", "field_order", "fields"}
    assert obj["schema_version"] == "nmpa-2022-65"
    assert obj["language"] == "zh"
    expected_order = _expected_yaml_field_order()
    assert obj["field_order"] == expected_order
    # fields 的 key 列表也严格匹配
    assert list(obj["fields"].keys()) == expected_order


# ---------------------------------------------------------------------------
# 用例 2：JSON 字段顺序稳定（to_dict 与 render_nmpa_dict 等价）
# ---------------------------------------------------------------------------


def test_json_field_order_matches_yaml_via_keys(nmpa_report):
    """JSON fields 的 key 顺序与 YAML 一致（nmpa_mapper.to_dict 已稳定）。"""
    text = export_nmpa_json(nmpa_report)
    obj = json.loads(text)
    yaml_order = _expected_yaml_field_order()
    assert list(obj["fields"].keys()) == yaml_order


# ---------------------------------------------------------------------------
# 用例 3：JSON round-trip 关键字段严格相等
# ---------------------------------------------------------------------------


def test_json_roundtrip_preserves_key_fields(nmpa_report):
    """``json.loads`` 解析后关键字段与原 NmpaReport 严格相等。"""
    text = export_nmpa_json(nmpa_report)
    obj = json.loads(text)
    f = obj["fields"]
    assert f["product_name"] == nmpa_report.fields["product_name"]
    assert f["vendor_name"] == nmpa_report.fields["vendor_name"]
    assert f["vendor_version"] == nmpa_report.fields["vendor_version"]
    assert f["risk_grade"] == nmpa_report.fields["risk_grade"]
    assert f["modality"] == nmpa_report.fields["modality"]
    assert f["test_operator"] == nmpa_report.fields["test_operator"]
    assert f["test_sample_size"] == nmpa_report.fields["test_sample_size"]
    assert f["audit_trail_hash"] == nmpa_report.fields["audit_trail_hash"]


# ---------------------------------------------------------------------------
# 用例 4：extra 透传
# ---------------------------------------------------------------------------


def test_export_nmpa_json_extra_passed_through(nmpa_report):
    """``extra`` 字段透传（sub_scores / 公平性 / 归因摘要）至顶层 extra。"""
    extra = {
        "sub_scores": {"adversarial": 80.0, "bias": 70.0, "probe": 60.0},
        "fairness": {"demographic_parity": 0.05, "equalized_odds": 0.04},
        "attribution": {"engine": "shap+ig", "top_k": 3},
    }
    text = export_nmpa_json(nmpa_report, extra=extra)
    obj = json.loads(text)
    assert "extra" in obj
    assert obj["extra"]["sub_scores"] == extra["sub_scores"]
    assert obj["extra"]["fairness"]["demographic_parity"] == 0.05
    assert obj["extra"]["attribution"]["engine"] == "shap+ig"


# ---------------------------------------------------------------------------
# 用例 5：审计 entry 自洽（entry_hash = sha256(prev+step+ts+i+o+op)）
# ---------------------------------------------------------------------------


def test_build_audit_entry_hash_self_consistent():
    """手动按相同公式重算 entry_hash，应与 build_audit_entry 返回值一致。"""
    e = build_audit_entry(
        step="adversarial_run",
        operator="信息科-测试员",
        input_payload={"n_samples": 100},
        output_payload={"hit_rate": 0.4, "flip_rate": 0.2},
        prev_hash=_GENESIS_PREV_HASH,
        timestamp="2026-06-30T15:30:00+08:00",
        notes="100 影像 × 7 扰动",
    )
    # 重算
    chain_text = (
        f"{e.prev_hash}|{e.step}|{e.timestamp}|{e.input_hash}|{e.output_hash}|{e.operator}"
    )
    expected_hash = hashlib.sha256(chain_text.encode("utf-8")).hexdigest()[:_HASH_TRUNC]
    assert e.entry_hash == expected_hash
    assert e.entry_hash != _GENESIS_PREV_HASH
    assert len(e.entry_hash) == _HASH_TRUNC


# ---------------------------------------------------------------------------
# 用例 6：审计链连续（多步 prev_hash 衔接）
# ---------------------------------------------------------------------------


def test_audit_chain_prev_hash_continuity():
    """5 步链：每一步的 prev_hash 等于上一步的 entry_hash。"""
    history = [
        {"step": "config_loaded", "input_payload": {"src": "yaml"}, "output_payload": {"ok": True}},
        {"step": "datasets_loaded", "input_payload": {"n": 100}, "output_payload": {"modality": "text"}},
        {"step": "adversarial_run", "input_payload": {"strength": 0.3}, "output_payload": {"flip_rate": 0.2}},
        {"step": "bias_run", "input_payload": {"sensitive_attr": "sex"}, "output_payload": {"dp": 0.05}},
        {"step": "scoring_aggregated", "input_payload": {"adv": 80, "bias": 70, "probe": 60}, "output_payload": {"score": 71.0}},
    ]
    chain = build_audit_log(history, operator="信息科-测试员", timestamp="2026-06-30T15:30:00+08:00")
    assert len(chain) == 5
    # 第一个 prev_hash = genesis
    assert chain.entries[0].prev_hash == _GENESIS_PREV_HASH
    # 后续 prev_hash = 上一条 entry_hash
    for i in range(1, len(chain)):
        assert chain.entries[i].prev_hash == chain.entries[i - 1].entry_hash


# ---------------------------------------------------------------------------
# 用例 7：审计链校验通过
# ---------------------------------------------------------------------------


def test_verify_audit_chain_passes_for_built_log():
    """build_audit_log 后 verify_audit_chain 返回 (True, [])。"""
    history = [
        {"step": "config_loaded", "input_payload": {"a": 1}, "output_payload": {"ok": True}},
        {"step": "datasets_loaded", "input_payload": {"n": 50}, "output_payload": {"modality": "text"}},
        {"step": "probe_run", "input_payload": {"n_replay": 10}, "output_payload": {"recall": 0.7}},
        {"step": "scoring_aggregated", "input_payload": {"x": 1}, "output_payload": {"score": 80}},
        {"step": "nmpa_mapped", "input_payload": {"fields": 18}, "output_payload": {"ok": True}},
    ]
    chain = build_audit_log(history, operator="信息科-测试员", timestamp="2026-06-30T15:30:00+08:00")
    is_valid, errors = verify_audit_chain(chain)
    assert is_valid is True
    assert errors == []


# ---------------------------------------------------------------------------
# 用例 8：审计链断点检测（手动改 output_hash）
# ---------------------------------------------------------------------------


def test_verify_audit_chain_detects_break():
    """手动改 entry 的 output_hash → verify_audit_chain 返回 (False, [...])。"""
    history = [
        {"step": "config_loaded", "input_payload": {"a": 1}, "output_payload": {"ok": True}},
        {"step": "datasets_loaded", "input_payload": {"n": 50}, "output_payload": {"modality": "text"}},
        {"step": "scoring_aggregated", "input_payload": {"x": 1}, "output_payload": {"score": 80}},
    ]
    chain = build_audit_log(history, operator="信息科-测试员", timestamp="2026-06-30T15:30:00+08:00")
    # 篡改第二条 entry 的 output_hash
    tampered_entry = chain.entries[1]
    tampered_entry.output_hash = "0" * _HASH_TRUNC
    is_valid, errors = verify_audit_chain(chain)
    assert is_valid is False
    assert any("entry_hash mismatch" in e or "output_hash mismatch" in e for e in errors)


# ---------------------------------------------------------------------------
# 用例 9：时间戳 ISO 8601 校验
# ---------------------------------------------------------------------------


def test_audit_log_timestamps_iso8601():
    """所有 entry.timestamp 均通过 _validate_iso8601（合法 ISO 8601）。"""
    history = [
        {"step": "config_loaded", "input_payload": {"a": 1}, "output_payload": {"ok": True}},
        {"step": "datasets_loaded", "input_payload": {"n": 50}, "output_payload": {"modality": "text"}},
        {"step": "scoring_aggregated", "input_payload": {"x": 1}, "output_payload": {"score": 80}},
    ]
    chain = build_audit_log(history, operator="信息科-测试员", timestamp="2026-06-30T15:30:00+08:00")
    for e in chain.entries:
        ts = _validate_iso8601(e.timestamp)
        # 应与 entry.timestamp 严格相等（不规范化）
        assert ts == e.timestamp
        # 含 'T' 分隔符 + 年-月-日头部
        assert "T" in e.timestamp
        assert e.timestamp[:4].isdigit()


def test_build_audit_entry_rejects_invalid_timestamp():
    """非法 timestamp（"None" / ""）→ ValueError。"""
    with pytest.raises(ValueError, match="timestamp is empty"):
        build_audit_entry(
            step="config_loaded",
            operator="信息科",
            input_payload={},
            output_payload={},
            timestamp="None",
        )
    with pytest.raises(ValueError, match="not ISO 8601"):
        build_audit_entry(
            step="config_loaded",
            operator="信息科",
            input_payload={},
            output_payload={},
            timestamp="not-a-date",
        )


# ---------------------------------------------------------------------------
# 用例 10：非法 step 拒绝
# ---------------------------------------------------------------------------


def test_build_audit_entry_rejects_unknown_step():
    """未知 step 名 → ValueError。"""
    with pytest.raises(ValueError, match="audit step must be one of"):
        build_audit_entry(
            step="bogus_step_xyz",
            operator="信息科",
            input_payload={},
            output_payload={},
        )


def test_build_audit_entry_accepts_standard_steps():
    """标准白名单 step 全部通过。"""
    for step in _AUDIT_STEP_ORDER:
        e = build_audit_entry(
            step=step,
            operator="信息科",
            input_payload={"a": 1},
            output_payload={"b": 2},
        )
        assert e.step == step


# ---------------------------------------------------------------------------
# 用例 11：非法 prev_hash 拒绝（首条非 genesis + 错长度）
# ---------------------------------------------------------------------------


def test_build_audit_entry_rejects_wrong_length_prev_hash():
    """prev_hash 长度错（8 位）→ build_audit_entry 自身抛 ValueError。"""
    with pytest.raises(ValueError, match="16 hex chars"):
        build_audit_entry(
            step="config_loaded",
            operator="信息科",
            input_payload={},
            output_payload={},
            prev_hash="0" * 8,  # 错长度
        )


def test_audit_chain_rejects_non_genesis_first_entry():
    """首条 prev_hash 长度合法但非 genesis → chain.append ValueError。"""
    e = build_audit_entry(
        step="config_loaded",
        operator="信息科",
        input_payload={},
        output_payload={},
        prev_hash="1" * _HASH_TRUNC,  # 非 genesis（16 位 hex）
    )
    chain = AuditLogChain()
    with pytest.raises(ValueError, match="first entry must have prev_hash"):
        chain.append(e)


def test_audit_chain_rejects_non_genesis_first_entry():
    """首条 prev_hash 非 genesis → chain.append ValueError。"""
    e = build_audit_entry(
        step="config_loaded",
        operator="信息科",
        input_payload={},
        output_payload={},
        prev_hash="1" * _HASH_TRUNC,  # 非 genesis
    )
    chain = AuditLogChain()
    with pytest.raises(ValueError, match="first entry must have prev_hash"):
        chain.append(e)


# ---------------------------------------------------------------------------
# 用例 12：空 audit log 落盘
# ---------------------------------------------------------------------------


def test_export_full_nmpa_package_with_no_pipeline_history(tmp_path, nmpa_report):
    """pipeline_history=None → audit_path 创建空文件，is_chain_valid=True。"""
    out = tmp_path / "empty_pipeline"
    result = export_full_nmpa_package(
        nmpa_report,
        out,
        pipeline_history=None,
        operator="信息科-测试员",
    )
    assert Path(result["json_path"]).is_file()
    assert Path(result["audit_path"]).is_file()
    assert result["n_audit_entries"] == 0
    assert result["is_chain_valid"] is True
    # JSON 仍可解析
    obj = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    assert obj["schema_version"] == "nmpa-2022-65"


# ---------------------------------------------------------------------------
# 用例 13：端到端落盘
# ---------------------------------------------------------------------------


def test_export_full_nmpa_package_end_to_end(tmp_path, nmpa_report):
    """完整端到端：JSON + JSONL 均生成；is_chain_valid=True。"""
    history = [
        {"step": "config_loaded", "input_payload": {"scoring_weights": "0.4/0.3/0.3"}, "output_payload": {"ok": True}},
        {"step": "datasets_loaded", "input_payload": {"n": 10}, "output_payload": {"modality": "text"}},
        {"step": "adversarial_run", "input_payload": {"kinds": 7}, "output_payload": {"flip_rate": 0.2}},
        {"step": "bias_run", "input_payload": {"sensitive_attr": "sex"}, "output_payload": {"dp": 0.05}},
        {"step": "probe_run", "input_payload": {"n_replay": 5}, "output_payload": {"recall": 0.7}},
        {"step": "scoring_aggregated", "input_payload": {"adv": 80, "bias": 70, "probe": 60}, "output_payload": {"score": 71.0}},
        {"step": "grade_assigned", "input_payload": {"score": 71.0}, "output_payload": {"grade": "medium"}},
        {"step": "nmpa_mapped", "input_payload": {"scoring_output": "ok"}, "output_payload": {"fields": 18}},
        {"step": "report_exported", "input_payload": {"formats": ["pdf", "docx", "json"]}, "output_payload": {"ok": True}},
    ]
    out = tmp_path / "full_pkg"
    result = export_full_nmpa_package(
        nmpa_report,
        out,
        pipeline_history=history,
        operator="信息科-测试员",
        extra={"sub_scores": {"adversarial": 80.0, "bias": 70.0, "probe": 60.0}},
    )
    # JSON 落盘
    assert Path(result["json_path"]).is_file()
    obj = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    assert "extra" in obj
    # JSONL 落盘
    assert Path(result["audit_path"]).is_file()
    lines = Path(result["audit_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(history)
    assert result["n_audit_entries"] == len(history)
    assert result["is_chain_valid"] is True
    # 每行均为合法 JSON
    for ln in lines:
        parsed = json.loads(ln)
        assert "step" in parsed and "entry_hash" in parsed


# ---------------------------------------------------------------------------
# 用例 14：hash 重算一致性（input_hash / output_hash 与 payload 一致）
# ---------------------------------------------------------------------------


def test_entry_io_hashes_match_payloads():
    """AuditLogEntry.input_hash / output_hash 与 _stable_payload_hash(payload) 一致。"""
    inp = {"n": 100, "modality": "text"}
    out = {"score": 71.0, "grade": "medium"}
    e = build_audit_entry(
        step="scoring_aggregated",
        operator="信息科-测试员",
        input_payload=inp,
        output_payload=out,
    )
    assert e.input_hash == _stable_payload_hash(inp)
    assert e.output_hash == _stable_payload_hash(out)


# ---------------------------------------------------------------------------
# 用例 15：payload 顺序无关（sort_keys 保证同内容同 hash）
# ---------------------------------------------------------------------------


def test_payload_hash_key_order_invariant():
    """dict key 顺序变化 → 同一 hash。"""
    a = {"b": 2, "a": 1, "c": 3}
    b = {"c": 3, "a": 1, "b": 2}
    assert _stable_payload_hash(a) == _stable_payload_hash(b)


# ---------------------------------------------------------------------------
# 用例 16：非 NmpaReport 实例 → TypeError
# ---------------------------------------------------------------------------


def test_export_nmpa_json_rejects_non_nmpa_report():
    """非 NmpaReport 实例 → TypeError。"""
    with pytest.raises(TypeError, match="report must be NmpaReport"):
        export_nmpa_json({"fields": {}})


# ---------------------------------------------------------------------------
# 用例 17：write_nmpa_report_json 落盘 + write_audit_log 落盘
# ---------------------------------------------------------------------------


def test_write_nmpa_report_json_and_audit_log(tmp_path, nmpa_report):
    """落盘便捷函数：write_nmpa_report_json + write_audit_log 各生成一个文件。"""
    json_path = write_nmpa_report_json(nmpa_report, tmp_path / "report.json")
    assert json_path.is_file()
    assert json_path.stat().st_size > 200
    # JSONL 落盘
    chain = build_audit_log(
        [
            {"step": "config_loaded", "input_payload": {"a": 1}, "output_payload": {"ok": True}},
            {"step": "datasets_loaded", "input_payload": {"n": 10}, "output_payload": {"modality": "text"}},
            {"step": "scoring_aggregated", "input_payload": {"x": 1}, "output_payload": {"score": 80}},
        ],
        operator="信息科-测试员",
    )
    audit_path = write_audit_log(chain, tmp_path / "audit.jsonl")
    assert audit_path.is_file()
    content = audit_path.read_text(encoding="utf-8")
    assert content.count("\n") == 3


# ---------------------------------------------------------------------------
# 用例 18：build_audit_log 空 history 拒绝
# ---------------------------------------------------------------------------


def test_build_audit_log_rejects_empty():
    """空 pipeline_history → ValueError。"""
    with pytest.raises(ValueError, match="at least one step"):
        build_audit_log([], operator="信息科-测试员")


def test_build_audit_log_rejects_missing_step():
    """条目缺 step 字段 → ValueError。"""
    with pytest.raises(ValueError, match="step is required"):
        build_audit_log(
            [{"input_payload": {}, "output_payload": {}}],
            operator="信息科-测试员",
        )


def test_build_audit_log_rejects_empty_operator():
    """operator 为空 → ValueError。"""
    with pytest.raises(ValueError, match="operator must be a non-empty"):
        build_audit_log(
            [{"step": "config_loaded", "input_payload": {}, "output_payload": {}}],
            operator="",
        )


# ---------------------------------------------------------------------------
# 用例 19：_json_safe 归一化（datetime / Path / set / bytes / dataclass）
# ---------------------------------------------------------------------------


def test_json_safe_normalizes_complex_objects():
    """_json_safe 应把 datetime / Path / set / bytes 归一化为 JSON 友好类型。"""
    payload = {
        "dt": _dt.datetime(2026, 6, 30, 15, 30, 0),
        "path": Path("/tmp/x.json"),
        "items": {1, 2, 3},
        "raw": b"hello",
        "d": _dt.date(2026, 6, 30),
    }
    safe = _json_safe(payload)
    # datetime 不带 tzinfo → 自动加 UTC+8
    assert safe["dt"] == "2026-06-30T15:30:00+08:00"
    assert safe["path"] == "/tmp/x.json"
    assert sorted(safe["items"]) == [1, 2, 3]
    assert safe["raw"] == "hello"
    assert safe["d"] == "2026-06-30"
    # 整体仍可 json.dumps
    json.dumps(safe)


def test_json_safe_handles_bytes_with_invalid_utf8():
    """bytes 不可 utf-8 解码 → 走 hex 路径（兜底）。"""
    payload = {"raw": b"\xff\xfe\xfd"}
    safe = _json_safe(payload)
    # b"\xff\xfe\xfd".hex() == "fffefd"
    assert safe["raw"] == "fffefd"
    # 验证是 hex 字符串（不是 utf-8 decode 后的内容）
    assert isinstance(safe["raw"], str) and len(safe["raw"]) == 6
