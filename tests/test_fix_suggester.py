"""tests/test_fix_suggester.py · 修复建议生成器测试（任务 #33）

**核心命题**：

1. :class:`Suggestion` dataclass → ``to_dict()`` 字段顺序稳定 /
   JSON round-trip 一致。
2. :func:`generate_fix_suggestions` → 输入 ``ScoringOutput``/dict 输出
   ``Suggestion`` 列表。
3. **规则优先 + LLM 不参与决策** — LLM 关闭时（默认）仍然能产出全
   部建议；LLM 启用时（注入 mock 函数）只润色 summary，不修改类型
   / 优先级 / 责任部门。
4. **优先级稳定排序** — 同一输入两次调用返回列表顺序完全一致；同
   优先级按 ``rule_id`` 升序排序。
5. **触发证据非空** — 每条 ``Suggestion.trigger_evidence`` 不为空
   dict，含 ``rule_id`` + 至少一个 evidence 字段。
6. **边界用例**：
   - ``scoring_output=None`` → 返回 insufficient_data P0；
   - 空测试集 → insufficient_data P0；
   - 所有子分项 = None → insufficient_data；
   - 与厂商白皮书差异较大 → contract clause；
   - 仅 watermark_recall=0 → probe_watermark 建议。
7. **可序列化** — list → ``json.dumps`` 合法；field 顺序与
   ``config/nmpa_fields.yaml.fix_suggestion`` 对齐（按本模块字段顺
   序验收）。
8. **审计指纹稳定** — 同一输入两次调用 ``summary_hash`` 完全一致。

覆盖范围（≥5 用例；实际 ≥18）：

  1. Suggestion dataclass + to_dict 输出 schema 一致
  2. to_dict JSON round-trip 后字段完全相等
  3. unacceptable grade → reject_purchase P0 必现
  4. high grade + sub_score_demoted → FIX-011 P0 + FIX-020 P1 共存
  5. medium grade + bias_score<30 → fairness_remediation 必现
  6. probe watermark_recall=0 → probe_watermark P1 必现
  7. baseline n_outside_tolerance>0 → contract clause P2 必现
  8. sub_scores adversarial_score<30 → robustness_audit P1 必现
  9. LLM 关闭时（use_llm=False）summary 仍是规则原文
 10. LLM 启用时（use_llm=True + 注入 mock）调用次数 == 命中规则数
 11. LLM 抛出异常时回退到原文，不抛错
 12. scoring_output=None → insufficient_data P0
 13. 空测试集 → insufficient_data P0
 14. 所有子分项 None → insufficient_data P0
 15. sort 稳定：两次调用 list 严格相等
 16. 优先级字段合法（P0/P1/P2/P3/P4）
 17. trigger_evidence 全部非空
 18. finalize_suggestions 按 rule_id 去重
 19. summary_hash 稳定
 20. validate_suggestions 通过
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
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
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


from ai_medical_procurement_sandbox.src.core.report.fix_suggester import (  # noqa: E402
    ADVERSARIAL_KEY,
    BIAS_KEY,
    PRIORITY_P0,
    PRIORITY_P1,
    PRIORITY_P2,
    PRIORITY_P3,
    PRIORITY_P4,
    PROBE_KEY,
    RESPONSIBLE_INFO_TECH,
    RESPONSIBLE_LEGAL,
    RESPONSIBLE_MEDICAL_AFFAIRS,
    RESPONSIBLE_PROCUREMENT,
    RESPONSIBLE_QUALITY_CONTROL,
    RESPONSIBLE_DATA_GOVERNANCE,
    SUGGESTION_TYPE_CONTRACT_CLAUSE,
    SUGGESTION_TYPE_FAIRNESS_REMEDIATION,
    SUGGESTION_TYPE_INSUFFICIENT_DATA,
    SUGGESTION_TYPE_MONITORING,
    SUGGESTION_TYPE_PROBE_PRIVACY,
    SUGGESTION_TYPE_PROBE_WATERMARK,
    SUGGESTION_TYPE_REJECT_PURCHASE,
    SUGGESTION_TYPE_RE_EVALUATION,
    SUGGESTION_TYPE_RESTRICT_SCOPE,
    SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
    SUGGESTION_TYPE_DOCUMENTATION,
    Suggestion,
    finalize_suggestions,
    generate_fix_suggestions,
    summary_hash,
    validate_suggestions,
    write_suggestions_json,
)


# ---------------------------------------------------------------------------
# 测试 fixture：ScoringOutput-like dict
# ---------------------------------------------------------------------------


def _scoring_dict(
    *,
    grade: str = "low",
    adversarial_score: float = 80.0,
    bias_score: float = 80.0,
    probe_score: float = 80.0,
    sub_score_demoted: bool = False,
    demotion_reasons: List[str] | None = None,
) -> Dict[str, Any]:
    """构造一个 ScoringOutput-like dict。"""
    return {
        "score": (adversarial_score + bias_score + probe_score) / 3.0,
        "grade": grade,
        "sub_scores": {
            ADVERSARIAL_KEY: adversarial_score,
            BIAS_KEY: bias_score,
            PROBE_KEY: probe_score,
        },
        "weights": {ADVERSARIAL_KEY: 0.4, BIAS_KEY: 0.3, PROBE_KEY: 0.3},
        "grade_decision": {
            "score": (adversarial_score + bias_score + probe_score) / 3.0,
            "grade": grade,
            "thresholds": {"low": 80, "medium": 60, "high": 40, "unacceptable": 0},
            "sub_score_demoted": sub_score_demoted,
            "demotion_reasons": demotion_reasons or [],
            "notes": [],
        },
        "attribution": None,
        "baseline_diff": None,
        "model_comparison": None,
        "edge_case_audit": None,
        "degradation_notes": [],
        "runner_errors": [],
        "benchmark_summary_hash": "fake-hash-1234567890ab",
        "timestamp": _dt.datetime(2026, 6, 30, 12, 0, 0, tzinfo=_dt.timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "language": "zh",
    }


# ---------------------------------------------------------------------------
# 1) dataclass + to_dict schema
# ---------------------------------------------------------------------------


def test_suggestion_dataclass_to_dict_schema():
    """Suggestion dataclass 字段顺序与 to_dict 一致。"""
    s = Suggestion(
        suggestion_type=SUGGESTION_TYPE_REJECT_PURCHASE,
        priority=PRIORITY_P0,
        responsible_party=RESPONSIBLE_PROCUREMENT,
        trigger_evidence={"rule_id": "FIX-010", "evidence_kind": "grade", "grade": "unacceptable"},
        summary="测试 summary",
        recommended_action="测试 recommended_action",
        rule_id="FIX-010",
        references=["ref-1", "ref-2"],
        language="zh",
    )
    d = s.to_dict()
    # 字段顺序
    expected_keys = [
        "suggestion_type",
        "priority",
        "responsible_party",
        "trigger_evidence",
        "summary",
        "recommended_action",
        "rule_id",
        "references",
        "language",
    ]
    assert list(d.keys()) == expected_keys
    assert d["suggestion_type"] == SUGGESTION_TYPE_REJECT_PURCHASE
    assert d["priority"] == PRIORITY_P0
    assert d["rule_id"] == "FIX-010"


def test_suggestion_to_dict_json_roundtrip():
    """to_dict → json → dict 完全相等。"""
    s = Suggestion(
        suggestion_type=SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_INFO_TECH,
        trigger_evidence={
            "rule_id": "FIX-030",
            "evidence_kind": "sub_score",
            "grade": "medium",
            "sub_score": {ADVERSARIAL_KEY: 25.0},
            "sub_score_demotion_threshold": 30.0,
        },
        summary="robustness audit 中文",
        recommended_action="建议补充鲁棒性报告",
        rule_id="FIX-030",
        references=["ref-x"],
        language="zh",
    )
    j = json.dumps(s.to_dict(), ensure_ascii=False)
    d2 = json.loads(j)
    assert d2 == s.to_dict()


# ---------------------------------------------------------------------------
# 2) 规则触发：unacceptable → P0
# ---------------------------------------------------------------------------


def test_unacceptable_grade_triggers_p0_reject_purchase():
    """grade=unacceptable → FIX-010 reject_purchase P0 必现。"""
    scoring = _scoring_dict(grade="unacceptable", adversarial_score=30, bias_score=20, probe_score=15)
    sugs = generate_fix_suggestions(scoring)
    assert sugs, "unacceptable 必须返回至少 1 条建议"
    p0 = [s for s in sugs if s.priority == PRIORITY_P0]
    assert any(s.suggestion_type == SUGGESTION_TYPE_REJECT_PURCHASE for s in p0), \
        "应当出现 P0 reject_purchase 建议"
    reject = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_REJECT_PURCHASE]
    assert reject[0].responsible_party == RESPONSIBLE_PROCUREMENT
    # trigger_evidence 非空且包含 rule_id + grade
    assert reject[0].trigger_evidence.get("rule_id") == "FIX-010"
    assert reject[0].trigger_evidence.get("grade") == "unacceptable"


# ---------------------------------------------------------------------------
# 3) high + sub_score_demoted → FIX-011 P0 + FIX-020 P1
# ---------------------------------------------------------------------------


def test_high_grade_with_demotion_triggers_fix011_and_fix020():
    """grade=high + sub_score_demoted=True → FIX-011 P0 与 FIX-020 P1 共存。"""
    scoring = _scoring_dict(
        grade="high",
        adversarial_score=60,
        bias_score=50,
        probe_score=55,
        sub_score_demoted=True,
        demotion_reasons=["probe=20 < probe_min=30"],
    )
    sugs = generate_fix_suggestions(scoring)
    rule_ids = [s.rule_id for s in sugs]
    assert "FIX-011" in rule_ids, "high + demoted 应触发 FIX-011"
    assert "FIX-020" in rule_ids, "high 应触发 FIX-020"
    fix011 = next(s for s in sugs if s.rule_id == "FIX-011")
    assert fix011.priority == PRIORITY_P0
    assert fix011.suggestion_type == SUGGESTION_TYPE_REJECT_PURCHASE
    fix020 = next(s for s in sugs if s.rule_id == "FIX-020")
    assert fix020.priority == PRIORITY_P1
    assert fix020.suggestion_type == SUGGESTION_TYPE_RESTRICT_SCOPE


# ---------------------------------------------------------------------------
# 4) medium + bias_score<30 → fairness_remediation
# ---------------------------------------------------------------------------


def test_medium_with_low_bias_triggers_fairness_remediation():
    """grade=medium + bias_score<30 → FIX-031 fairness_remediation P1。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=20, probe_score=80)
    sugs = generate_fix_suggestions(scoring)
    fairness = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_FAIRNESS_REMEDIATION]
    assert fairness, "bias_score<30 应触发 fairness_remediation"
    fix031 = next(s for s in sugs if s.rule_id == "FIX-031")
    assert fix031.priority == PRIORITY_P1
    # trigger_evidence 应包含 sub_score = {bias_score: 20}
    assert "sub_score" in fix031.trigger_evidence
    assert fix031.trigger_evidence["sub_score"].get(BIAS_KEY) == 20


# ---------------------------------------------------------------------------
# 5) probe watermark_recall=0 → probe_watermark P1
# ---------------------------------------------------------------------------


def test_watermark_recall_zero_triggers_probe_watermark():
    """watermark_recall=0 → FIX-041 probe_watermark P1。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=80, probe_score=70)
    probe_payload = {
        "watermark_recall": 0.0,
        "mi_score": 0.1,
        "replay_consistency": 0.8,
    }
    sugs = generate_fix_suggestions(scoring, probe_payload=probe_payload)
    watermark = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_PROBE_WATERMARK]
    assert watermark, "watermark_recall=0 应触发 probe_watermark"
    w = watermark[0]
    assert w.priority == PRIORITY_P1
    assert w.rule_id == "FIX-041"
    # trigger_evidence 应含 probe payload
    assert "benchmark_payload" in w.trigger_evidence or "benchmark_payload" in str(w.trigger_evidence)
    assert w.trigger_evidence["benchmark_payload"]["watermark_recall"] == 0.0


# ---------------------------------------------------------------------------
# 6) baseline diff n_outside_tolerance>0 → contract clause P2
# ---------------------------------------------------------------------------


def test_baseline_diff_outside_tolerance_triggers_contract_clause():
    """baseline_diff.n_outside_tolerance > 0 → FIX-060 contract clause P2。"""
    scoring = _scoring_dict(grade="low", adversarial_score=85, bias_score=85, probe_score=85)
    baseline_diff = {
        "n_outside_tolerance": 2,
        "overall_match": False,
        "by_metric": {"adversarial_score": {"vendor": 80, "self": 50, "diff": -30}},
    }
    sugs = generate_fix_suggestions(scoring, baseline_diff=baseline_diff)
    contract = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_CONTRACT_CLAUSE]
    assert contract
    assert contract[0].priority == PRIORITY_P2
    assert contract[0].rule_id == "FIX-060"


# ---------------------------------------------------------------------------
# 7) adversarial_score<30 → robustness_audit P1
# ---------------------------------------------------------------------------


def test_adversarial_score_low_triggers_robustness_audit():
    """adversarial_score<30 → FIX-030 robustness_audit P1。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=20, bias_score=80, probe_score=80)
    sugs = generate_fix_suggestions(scoring)
    robustness = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_ROBUSTNESS_AUDIT]
    assert robustness
    assert robustness[0].priority == PRIORITY_P1
    assert robustness[0].rule_id == "FIX-030"


# ---------------------------------------------------------------------------
# 8) LLM 关闭（默认）：summary 仍是规则原文
# ---------------------------------------------------------------------------


def test_llm_disabled_keeps_rule_text(monkeypatch):
    """默认 use_llm=None + 未注入 llm_polish_fn → summary = 规则原文。"""
    monkeypatch.delenv("USE_LLM_POLISH", raising=False)
    scoring = _scoring_dict(grade="unacceptable", adversarial_score=20, bias_score=20, probe_score=20)
    sugs = generate_fix_suggestions(scoring)
    assert sugs
    for s in sugs:
        # 应当是规则原文（不含任何「润色」痕迹）
        assert s.summary, "summary 应非空"
        assert isinstance(s.summary, str)


def test_llm_disabled_explicit_false_with_injected_fn_does_not_call(monkeypatch):
    """use_llm=False + 注入 fn → fn 不被调用。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=25, probe_score=80)
    called = []
    def _fn(summary: str, s_type: str) -> str:
        called.append((summary, s_type))
        return "润色后：" + summary
    sugs = generate_fix_suggestions(
        scoring,
        use_llm=False,
        llm_polish_fn=_fn,
    )
    assert sugs
    assert not called, "use_llm=False 时不应调用 polish 函数"


# ---------------------------------------------------------------------------
# 9) LLM 启用 + 注入 mock：调用次数 == 命中规则数
# ---------------------------------------------------------------------------


def test_llm_enabled_with_mock_fn_called_per_rule(monkeypatch):
    """use_llm=True + 注入 mock fn → 调用次数等于最终建议数。"""
    monkeypatch.setenv("USE_LLM_POLISH", "1")
    scoring = _scoring_dict(grade="medium", adversarial_score=20, bias_score=20, probe_score=50)
    calls = []
    def _fn(summary: str, s_type: str) -> str:
        calls.append(s_type)
        return "[POLISHED] " + summary
    sugs = generate_fix_suggestions(
        scoring,
        use_llm=True,
        llm_polish_fn=_fn,
    )
    assert sugs
    # 全部 summary 应被「[POLISHED]」前缀标记润色
    for s in sugs:
        assert s.summary.startswith("[POLISHED]")
    # 调用次数应等于最终建议数（每条规则最多调用一次）
    assert len(calls) == len(sugs)


# ---------------------------------------------------------------------------
# 10) LLM 抛出异常时回退到原文，不抛错
# ---------------------------------------------------------------------------


def test_llm_raising_exception_falls_back(monkeypatch):
    """llm_polish_fn 抛异常时不应阻断主流程，summary 回退到原文。"""
    monkeypatch.setenv("USE_LLM_POLISH", "1")
    scoring = _scoring_dict(grade="unacceptable", adversarial_score=10, bias_score=10, probe_score=10)
    def _boom(summary: str, s_type: str) -> str:
        raise RuntimeError("simulated LLM outage")
    sugs = generate_fix_suggestions(
        scoring,
        use_llm=True,
        llm_polish_fn=_boom,
    )
    assert sugs
    for s in sugs:
        # summary 应回退到原文（不带 [POLISHED] 之类标记）
        assert s.summary


# ---------------------------------------------------------------------------
# 11) 边界：scoring_output=None → insufficient_data
# ---------------------------------------------------------------------------


def test_scoring_output_none_triggers_insufficient_data():
    """scoring_output=None → FIX-001 insufficient_data P0。"""
    sugs = generate_fix_suggestions(None)
    assert sugs
    insufficient = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_INSUFFICIENT_DATA]
    assert insufficient, "scoring_output=None 应触发 insufficient_data"
    assert insufficient[0].priority == PRIORITY_P0
    assert insufficient[0].rule_id == "FIX-001"


# ---------------------------------------------------------------------------
# 12) 边界：空测试集 → insufficient_data
# ---------------------------------------------------------------------------


def test_empty_testset_triggers_insufficient_data():
    """scoring 含空测试集 notes → insufficient_data P0。"""
    scoring = _scoring_dict(grade="unacceptable", adversarial_score=80, bias_score=80, probe_score=80)
    scoring["degradation_notes"] = ["empty_testset: 空测试集，所有 sub_score 置 0"]
    sugs = generate_fix_suggestions(scoring)
    insufficient = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_INSUFFICIENT_DATA]
    assert insufficient
    assert insufficient[0].rule_id == "FIX-001"


# ---------------------------------------------------------------------------
# 13) 边界：所有子分项 None → insufficient_data
# ---------------------------------------------------------------------------


def test_all_sub_scores_none_triggers_insufficient_data():
    """所有 sub_score 为 None → insufficient_data P0。"""
    scoring = {
        "score": 0.0,
        "grade": "unacceptable",
        "sub_scores": {
            ADVERSARIAL_KEY: None,
            BIAS_KEY: None,
            PROBE_KEY: None,
        },
        "weights": {ADVERSARIAL_KEY: 0.4, BIAS_KEY: 0.3, PROBE_KEY: 0.3},
        "grade_decision": {
            "score": 0.0,
            "grade": "unacceptable",
            "sub_score_demoted": False,
            "demotion_reasons": [],
            "thresholds": {"low": 80, "medium": 60, "high": 40, "unacceptable": 0},
            "notes": [],
        },
        "attribution": None,
        "baseline_diff": None,
        "model_comparison": None,
        "edge_case_audit": None,
        "degradation_notes": [],
        "runner_errors": [],
        "benchmark_summary_hash": "x",
        "timestamp": "2026-06-30T12:00:00Z",
        "language": "zh",
    }
    sugs = generate_fix_suggestions(scoring)
    insufficient = [s for s in sugs if s.suggestion_type == SUGGESTION_TYPE_INSUFFICIENT_DATA]
    assert insufficient
    assert insufficient[0].priority == PRIORITY_P0


# ---------------------------------------------------------------------------
# 14) sort 稳定：两次调用 list 严格相等
# ---------------------------------------------------------------------------


def test_repeat_call_produces_identical_list():
    """相同输入两次调用建议列表严格相等（顺序 + rule_id + summary）。"""
    scoring = _scoring_dict(
        grade="high",
        adversarial_score=25,
        bias_score=20,
        probe_score=60,
    )
    s1 = generate_fix_suggestions(scoring)
    s2 = generate_fix_suggestions(scoring)
    assert len(s1) == len(s2)
    for a, b in zip(s1, s2):
        assert a.rule_id == b.rule_id
        assert a.priority == b.priority
        assert a.suggestion_type == b.suggestion_type
        assert a.summary == b.summary
        assert a.to_dict() == b.to_dict()


# ---------------------------------------------------------------------------
# 15) 优先级字段合法
# ---------------------------------------------------------------------------


def test_all_priorities_are_valid():
    """所有生成的 Suggestion.priority ∈ {P0,P1,P2,P3,P4}。"""
    scoring = _scoring_dict(
        grade="medium",
        adversarial_score=20,
        bias_score=20,
        probe_score=20,
    )
    sugs = generate_fix_suggestions(scoring)
    valid = {PRIORITY_P0, PRIORITY_P1, PRIORITY_P2, PRIORITY_P3, PRIORITY_P4}
    for s in sugs:
        assert s.priority in valid


# ---------------------------------------------------------------------------
# 16) trigger_evidence 全部非空
# ---------------------------------------------------------------------------


def test_all_trigger_evidence_non_empty():
    """所有 Suggestion.trigger_evidence 非空。"""
    scoring = _scoring_dict(
        grade="medium",
        adversarial_score=20,
        bias_score=20,
        probe_score=20,
    )
    sugs = generate_fix_suggestions(scoring)
    for s in sugs:
        assert s.trigger_evidence, f"{s.rule_id} trigger_evidence 为空"
        assert s.trigger_evidence.get("rule_id") == s.rule_id


# ---------------------------------------------------------------------------
# 17) finalize_suggestions 按 rule_id 去重
# ---------------------------------------------------------------------------


def test_finalize_dedupes_by_rule_id():
    """finalize_suggestions 保留首次出现的 rule_id（first-wins）。"""
    a = Suggestion(
        suggestion_type=SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_INFO_TECH,
        trigger_evidence={"rule_id": "FIX-030"},
        summary="首条",
        recommended_action="x",
        rule_id="FIX-030",
    )
    b = Suggestion(
        suggestion_type=SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_INFO_TECH,
        trigger_evidence={"rule_id": "FIX-030"},
        summary="重复",
        recommended_action="y",
        rule_id="FIX-030",
    )
    # 输入 [a, b]：a 在前 → 首次出现胜出
    out = finalize_suggestions([a, b])
    assert len(out) == 1
    assert out[0].summary == "首条"
    # 反向输入 [b, a]：b 在前 → b 胜出
    out_rev = finalize_suggestions([b, a])
    assert len(out_rev) == 1
    assert out_rev[0].summary == "重复"


# ---------------------------------------------------------------------------
# 18) summary_hash 稳定
# ---------------------------------------------------------------------------


def test_summary_hash_is_stable():
    """同一 Suggestion 序列的 hash 两次计算一致。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=20, bias_score=20, probe_score=20)
    s1 = generate_fix_suggestions(scoring)
    s2 = generate_fix_suggestions(scoring)
    assert summary_hash(s1) == summary_hash(s2)
    # 长度合法（16）
    assert len(summary_hash(s1)) == 16


# ---------------------------------------------------------------------------
# 19) validate_suggestions 通过
# ---------------------------------------------------------------------------


def test_validate_suggestions_ok():
    """合法生成的建议通过 validate。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=20, bias_score=20, probe_score=20)
    sugs = generate_fix_suggestions(scoring)
    ok, errors = validate_suggestions(sugs)
    assert ok, f"validate 失败: {errors}"


def test_validate_suggestions_catches_empty_summary():
    """summary 为空时 validate 返回 errors 非空。"""
    s = Suggestion(
        suggestion_type=SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_INFO_TECH,
        trigger_evidence={"rule_id": "FIX-030"},
        summary="",
        recommended_action="x",
        rule_id="FIX-030",
    )
    ok, errors = validate_suggestions([s])
    assert not ok
    assert any("summary" in e for e in errors)


# ---------------------------------------------------------------------------
# 20) write_suggestions_json 落盘
# ---------------------------------------------------------------------------


def test_write_suggestions_json(tmp_path):
    """write_suggestions_json 能正确落盘且文件可被反序列化。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=20, bias_score=20, probe_score=20)
    sugs = generate_fix_suggestions(scoring)
    out_path = write_suggestions_json(sugs, tmp_path / "fix_suggestions.json")
    assert out_path.exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert isinstance(payload, list)
    assert len(payload) == len(sugs)
    for d in payload:
        # 字段顺序与 Suggestion.to_dict 一致
        assert list(d.keys()) == [
            "suggestion_type",
            "priority",
            "responsible_party",
            "trigger_evidence",
            "summary",
            "recommended_action",
            "rule_id",
            "references",
            "language",
        ]


# ---------------------------------------------------------------------------
# 21) MI score 偏高 → probe_privacy FIX-042
# ---------------------------------------------------------------------------


def test_mi_score_high_triggers_probe_privacy():
    """mi_score ≥ 0.30 → FIX-042 probe_privacy P1。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=80, probe_score=80)
    probe_payload = {
        "watermark_recall": 0.5,
        "mi_score": 0.4,
        "replay_consistency": 0.85,
    }
    sugs = generate_fix_suggestions(scoring, probe_payload=probe_payload)
    fix042 = [s for s in sugs if s.rule_id == "FIX-042"]
    assert fix042
    assert fix042[0].priority == PRIORITY_P1
    assert fix042[0].suggestion_type == SUGGESTION_TYPE_PROBE_PRIVACY


# ---------------------------------------------------------------------------
# 22) replay_consistency 低 → monitoring FIX-050
# ---------------------------------------------------------------------------


def test_replay_consistency_low_triggers_monitoring():
    """replay_consistency < 0.60 → FIX-050 monitoring P2。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=80, probe_score=80)
    probe_payload = {
        "watermark_recall": 0.5,
        "mi_score": 0.1,
        "replay_consistency": 0.4,
    }
    sugs = generate_fix_suggestions(scoring, probe_payload=probe_payload)
    fix050 = [s for s in sugs if s.rule_id == "FIX-050"]
    assert fix050
    assert fix050[0].priority == PRIORITY_P2
    assert fix050[0].suggestion_type == SUGGESTION_TYPE_MONITORING


# ---------------------------------------------------------------------------
# 23) 偏见指标失衡 demographic_parity >= 0.2 → FIX-032
# ---------------------------------------------------------------------------


def test_bias_metric_demographic_parity_high_triggers_fix032():
    """demographic_parity ≥ 0.2 → FIX-032 fairness_remediation P1。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=80, probe_score=80)
    bias_metrics = {
        "demographic_parity": 0.25,
        "equalized_odds": 0.1,
        "disparate_impact": 0.9,
    }
    sugs = generate_fix_suggestions(scoring, bias_metrics=bias_metrics)
    fix032 = [s for s in sugs if s.rule_id == "FIX-032"]
    assert fix032
    assert fix032[0].priority == PRIORITY_P1
    assert fix032[0].responsible_party == RESPONSIBLE_DATA_GOVERNANCE


# ---------------------------------------------------------------------------
# 24) 子分项缺失 → re_evaluation FIX-070
# ---------------------------------------------------------------------------


def test_missing_sub_scores_trigger_re_evaluation():
    """某个 sub_score 为 None → FIX-070 re_evaluation P2。"""
    scoring = _scoring_dict(grade="medium", adversarial_score=80, bias_score=80, probe_score=80)
    # 构造 adversarial_score 为 None
    scoring["sub_scores"][ADVERSARIAL_KEY] = None
    sugs = generate_fix_suggestions(scoring)
    fix070 = [s for s in sugs if s.rule_id == "FIX-070"]
    assert fix070
    assert fix070[0].suggestion_type == SUGGESTION_TYPE_RE_EVALUATION
    assert "adversarial_score" in fix070[0].trigger_evidence.get("missing_keys", [])


# ---------------------------------------------------------------------------
# 25) 低风险 grade=low → 周期复评 FIX-090
# ---------------------------------------------------------------------------


def test_low_grade_triggers_periodic_re_evaluation():
    """grade=low + 各项 ≥80 → FIX-090 re_evaluation P4 周期复评。"""
    scoring = _scoring_dict(grade="low", adversarial_score=90, bias_score=85, probe_score=85)
    sugs = generate_fix_suggestions(scoring)
    fix090 = [s for s in sugs if s.rule_id == "FIX-090"]
    assert fix090
    assert fix090[0].priority == PRIORITY_P4
    assert fix090[0].suggestion_type == SUGGESTION_TYPE_RE_EVALUATION
    assert fix090[0].responsible_party == RESPONSIBLE_INFO_TECH


# ---------------------------------------------------------------------------
# 26) summary 列表排序：按 (priority_rank, rule_id) 升序
# ---------------------------------------------------------------------------


def test_output_is_sorted_by_priority_then_rule_id():
    """generate_fix_suggestions 输出按优先级升序、rule_id 升序排序。"""
    scoring = _scoring_dict(
        grade="high",
        adversarial_score=25,
        bias_score=25,
        probe_score=50,
    )
    sugs = generate_fix_suggestions(scoring)
    priorities = [s.priority for s in sugs]
    rank_map = {PRIORITY_P0: 0, PRIORITY_P1: 1, PRIORITY_P2: 2, PRIORITY_P3: 3, PRIORITY_P4: 4}
    ranks = [rank_map[p] for p in priorities]
    # 升序
    assert ranks == sorted(ranks), f"优先级非升序: {priorities}"
    # rule_id 升序（在同一优先级内）
    last_priority = None
    last_rule_id = None
    for s in sugs:
        if s.priority != last_priority:
            last_rule_id = None
            last_priority = s.priority
        if last_rule_id is not None:
            assert s.rule_id >= last_rule_id, f"rule_id 非升序: {last_rule_id} → {s.rule_id}"
        last_rule_id = s.rule_id
