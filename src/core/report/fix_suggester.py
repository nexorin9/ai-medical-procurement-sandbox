"""fix_suggester · 修复建议生成器（核心模块 ⑦ 任务 #33）

基于 :class:`scoring.pipeline.ScoringOutput` + 风险等级 + 探针命中位置
+ 偏见切片失衡 → 规则化生成**结构化**的修复建议（每条含：

  - suggestion_type 建议类型
  - priority 优先级（P0 阻断级 / P1 高 / P2 中 / P3 低 / P4 观察）
  - responsible_party 责任人 / 责任部门（信息科 / 医务 / 法务 / 厂商 / …
  - trigger_evidence 触发证据（指向具体子分项 / 探针分项 / NMPA 字段）
  - summary 一句话标题
  - recommended_action 推荐动作（不调 LLM：规则模板直出）
  - references 关联字段（NMPA 字段映射 / 公开指导原则条目）

LLM 的角色严格**只**限于「**措辞润色**」与「中文摘要二次组织」；
任何决策链（建议类型 / 优先级 / 责任人 / 触发证据）**不**经 LLM，

设计要点：

1. **规则优先** — 与 :mod:`scoring.explainer` / :mod:`report.nmpa_mapper`
   保持一致纯函数 + dataclass；规则全集在 :data:`_RULES` 中按
   ``(trigger_field, predicate) → rule_id`` 列出，新增 / 调整规则时只
   改本模块 + 单元测试。
2. **可空场景** — ``scoring_output=None`` 或缺关键字段时仍返回「数据
   不足以给出建议」的合法列表，不抛异常（与任务 #23 边界用例 1 对齐）。
3. **优先级稳定排序** — ``finalize()`` 始终按 ``(priority_rank, rule_id)``
   排序，便于下游 docx / PDF 渲染 / Web UI 列表展示。
4. **LLM 完全可选** — ``use_llm=False`` 时（默认）直接返回规则文本；
   ``use_llm=True`` 时通过 :func:`_polish_summary` 调用注入的
   ``llm_polish_fn``（任意签名 ``(summary, suggestion_type) -> str``），
   测试时易 mock；环境变量 ``USE_LLM_POLISH=1`` + 注入函数同时满足才
   启用，**禁止**静默调用未授权 API。
5. **可序列化** — :meth:`Suggestion.to_dict` 输出的 dict 字段顺序与
   ``config/nmpa_fields.yaml.fix_suggestion.*`` 一致，便于 JSON 导出 /
   审计追溯。
6. **审计可追溯** — 每条 ``Suggestion`` 的 ``rule_id`` / ``trigger_evidence``
   包含子分项原始数值，便于事后回溯「为什么给出这条建议」。
7. **循环风险** — ``_suggest_rules`` 内部不调用任何 LLM / IO，便于
   单线程 / 异步 / 并发场景下安全调用。

入口：:func:`generate_fix_suggestions`
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 优先级映射（P0 阻断级最高，P4 最低）
PRIORITY_P0: str = "P0"
PRIORITY_P1: str = "P1"
PRIORITY_P2: str = "P2"
PRIORITY_P3: str = "P3"
PRIORITY_P4: str = "P4"

_PRIORITY_RANK: Dict[str, int] = {
    PRIORITY_P0: 0,
    PRIORITY_P1: 1,
    PRIORITY_P2: 2,
    PRIORITY_P3: 3,
    PRIORITY_P4: 4,
}


# 建议类型枚举（与 downstream docx / pdf 渲染字段一致）
SUGGESTION_TYPE_REJECT_PURCHASE: str = "reject_purchase"
SUGGESTION_TYPE_RESTRICT_SCOPE: str = "restrict_scope"
SUGGESTION_TYPE_ROBUSTNESS_AUDIT: str = "robustness_audit"
SUGGESTION_TYPE_FAIRNESS_REMEDIATION: str = "fairness_remediation"
SUGGESTION_TYPE_PROBE_WATERMARK: str = "probe_watermark_requirement"
SUGGESTION_TYPE_PROBE_PRIVACY: str = "probe_privacy_contract"
SUGGESTION_TYPE_CONTRACT_CLAUSE: str = "contract_clause"
SUGGESTION_TYPE_RE_EVALUATION: str = "re_evaluation"
SUGGESTION_TYPE_MONITORING: str = "monitoring"
SUGGESTION_TYPE_DOCUMENTATION: str = "documentation"
SUGGESTION_TYPE_INSUFFICIENT_DATA: str = "insufficient_data"


# 责任人（与中式医院实务对齐）
RESPONSIBLE_INFO_TECH: str = "信息科"
RESPONSIBLE_MEDICAL_AFFAIRS: str = "医务"
RESPONSIBLE_LEGAL: str = "法务"
RESPONSIBLE_VENDOR: str = "厂商"
RESPONSIBLE_PROCUREMENT: str = "采购评估委员会"
RESPONSIBLE_QUALITY_CONTROL: str = "质控"
RESPONSIBLE_DATA_GOVERNANCE: str = "数据治理"


# 触发证据分类（便于审计）
EVIDENCE_GRADE: str = "grade"
EVIDENCE_SUB_SCORE: str = "sub_score"
EVIDENCE_BENCH: str = "benchmark_payload"
EVIDENCE_EDGE_CASE: str = "edge_case_audit"
EVIDENCE_MODEL_SPEC: str = "model_spec"
EVIDENCE_BASELINE_DIFF: str = "baseline_diff"


# 子分项 key（与 scoring.aggregator 对齐）
_ADVERSARIAL_KEY: str = "adversarial_score"
_BIAS_KEY: str = "bias_score"
_PROBE_KEY: str = "probe_score"
ADVERSARIAL_KEY: str = _ADVERSARIAL_KEY
BIAS_KEY: str = _BIAS_KEY
PROBE_KEY: str = _PROBE_KEY


# 子分项降级阈值（与 config/scoring_weights.yaml.sub_score_demotion 对齐）
_SUB_SCORE_DEMOTION_THRESHOLD: float = 30.0


# watermak_recall = 0 视为「未触发」，但属于「无签名无水印」红线
_WATERMARK_RECALL_ZERO: float = 1e-9


# 偏见切片失衡阈值（demographic_parity / equalized_odds）
_FAIRNESS_DOMINANT_GROUP_RATIO: float = 0.20


# LLM polish 默认关闭；与 .env.USE_LLM_POLISH 对齐
_LLM_ENV_KEY: str = "USE_LLM_POLISH"


# 默认中文 summary 模板（不调用 LLM）
_DEFAULT_SUMMARY_TEMPLATE = "{suggestion_type_zh}：{action_zh}"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class Suggestion:
    """修复建议条目（不可变 dataclass，便于审计）。

    Attributes:
        suggestion_type: 建议类型枚举值。
        priority: 优先级字符串 ``P0/P1/P2/P3/P4``。
        responsible_party: 责任人 / 责任部门（中文标签）。
        trigger_evidence: 触发证据 dict（含 score / grade / sub_score /
            benchmark_payload 引用等），便于审计追溯。
        summary: 一句话标题（中文，规则模板产出或 LLM 润色产出）。
        recommended_action: 推荐动作（中文，含具体步骤）。
        rule_id: 触发该建议的规则编号（``FIX-001`` ~ ``FIX-099``）。
        references: 关联字段引用列表（NMPA 字段 / 公开指导原则条目等）。
        language: 报告语言（默认 'zh'）。
    """

    suggestion_type: str
    priority: str
    responsible_party: str
    trigger_evidence: Dict[str, Any]
    summary: str
    recommended_action: str
    rule_id: str = ""
    references: List[str] = field(default_factory=list)
    language: str = "zh"

    def to_dict(self) -> Dict[str, Any]:
        """导出可 JSON 序列化的 dict。

        字段顺序与 ``config/nmpa_fields.yaml.fix_suggestion`` 一致。
        """
        return {
            "suggestion_type": self.suggestion_type,
            "priority": self.priority,
            "responsible_party": self.responsible_party,
            "trigger_evidence": dict(self.trigger_evidence),
            "summary": self.summary,
            "recommended_action": self.recommended_action,
            "rule_id": self.rule_id,
            "references": list(self.references),
            "language": self.language,
        }


# ---------------------------------------------------------------------------
# 规则数据结构
# ---------------------------------------------------------------------------


@dataclass
class _Rule:
    """单条修复建议规则（内部表示，不外露）。"""

    rule_id: str
    suggestion_type: str
    priority: str
    responsible_party: str
    summary_zh: str
    action_zh: str
    references: Tuple[str, ...] = ()
    predicate: Optional[Callable[[Dict[str, Any]], bool]] = None

    def matches(self, ctx: Mapping[str, Any]) -> bool:
        if self.predicate is None:
            return False
        try:
            return bool(self.predicate(ctx))
        except Exception as exc:  # noqa: BLE001
            logger.warning("rule %s predicate failed: %r", self.rule_id, exc)
            return False


# ---------------------------------------------------------------------------
# 谓词（pure，避免规则内大量 lambda）
# ---------------------------------------------------------------------------


def _grade_is(grade_value: str) -> Callable[[Dict[str, Any]], bool]:
    def _p(ctx: Mapping[str, Any]) -> bool:
        return ctx.get("grade") == grade_value
    return _p


def _sub_score_below(key: str, threshold: float) -> Callable[[Dict[str, Any]], bool]:
    def _p(ctx: Mapping[str, Any]) -> bool:
        v = ctx.get("sub_scores", {}).get(key)
        if v is None:
            return False
        try:
            return float(v) < float(threshold)
        except (TypeError, ValueError):
            return False
    return _p


def _sub_score_is_none(key: str) -> Callable[[Dict[str, Any]], bool]:
    def _p(ctx: Mapping[str, Any]) -> bool:
        return ctx.get("sub_scores", {}).get(key) is None
    return _p


def _watermark_recall_zero() -> Callable[[Dict[str, Any]], bool]:
    def _p(ctx: Mapping[str, Any]) -> bool:
        probe = ctx.get("probe_payload") or {}
        recall = probe.get("watermark_recall")
        if recall is None:
            return False
        try:
            return float(recall) <= _WATERMARK_RECALL_ZERO
        except (TypeError, ValueError):
            return False
    return _p


def _mi_score_high(threshold: float = 0.30) -> Callable[[Dict[str, Any]], bool]:
    """MIA 分数高于阈值 → 隐私风险偏高。"""

    def _p(ctx: Mapping[str, Any]) -> bool:
        probe = ctx.get("probe_payload") or {}
        v = probe.get("mi_score")
        if v is None:
            return False
        try:
            return float(v) >= float(threshold)
        except (TypeError, ValueError):
            return False
    return _p


def _replay_consistency_low(threshold: float = 0.60) -> Callable[[Dict[str, Any]], bool]:
    """replay_consistency < threshold → 模型不确定 / 重复一致性差。"""

    def _p(ctx: Mapping[str, Any]) -> bool:
        probe = ctx.get("probe_payload") or {}
        v = probe.get("replay_consistency")
        if v is None:
            return False
        try:
            return float(v) < float(threshold)
        except (TypeError, ValueError):
            return False
    return _p


def _bias_metric_above(
    key: str, threshold: float
) -> Callable[[Dict[str, Any]], bool]:
    """demographic_parity / equalized_odds > threshold → 切片失衡。"""

    def _p(ctx: Mapping[str, Any]) -> bool:
        m = ctx.get("bias_metrics") or {}
        v = m.get(key)
        if v is None:
            return False
        try:
            return float(v) >= float(threshold)
        except (TypeError, ValueError):
            return False
    return _p


def _baseline_diff_outside_tolerance() -> Callable[[Dict[str, Any]], bool]:
    """与厂商白皮书差异较大 → 要求解释 / 复测。"""

    def _p(ctx: Mapping[str, Any]) -> bool:
        bd = ctx.get("baseline_diff")
        if not isinstance(bd, Mapping):
            return False
        try:
            return int(bd.get("n_outside_tolerance", 0)) > 0
        except (TypeError, ValueError):
            return False
    return _p


def _insufficient_data() -> Callable[[Dict[str, Any]], bool]:
    """样本为空 / 全部 runner 失败 → insufficient_data。"""

    def _p(ctx: Mapping[str, Any]) -> bool:
        return bool(ctx.get("insufficient_data"))
    return _p


def _edge_case_demoted() -> Callable[[Dict[str, Any]], bool]:
    """sub_score_demoted → 记录 demotion_reasons。"""

    def _p(ctx: Mapping[str, Any]) -> bool:
        return bool(ctx.get("sub_score_demoted"))
    return _p


def _always(ctx: Mapping[str, Any]) -> bool:
    """永远命中（default fallback）。"""
    return True


# ---------------------------------------------------------------------------
# 规则全集（顺序敏感：先 P0 后 P4；同优先级按本表先后）
# ---------------------------------------------------------------------------


_RULES: Tuple[_Rule, ...] = (
    # ---- insufficient_data 兜底 ----
    _Rule(
        rule_id="FIX-001",
        suggestion_type=SUGGESTION_TYPE_INSUFFICIENT_DATA,
        priority=PRIORITY_P0,
        responsible_party=RESPONSIBLE_INFO_TECH,
        summary_zh="证据不足，无法给出采购建议",
        action_zh=(
            "当前测试集样本量为 0 或三类基准全部跑失败，建议先扩充脱敏样"
            "本至 ≥100 并重跑自测；在此之前，采购评估委员会应暂停会签。"
        ),
        references=("config/scoring_weights.yaml.edge_case_policy.empty_testset",),
        predicate=_insufficient_data(),
    ),
    # ---- P0：风险等级 unacceptable ----
    _Rule(
        rule_id="FIX-010",
        suggestion_type=SUGGESTION_TYPE_REJECT_PURCHASE,
        priority=PRIORITY_P0,
        responsible_party=RESPONSIBLE_PROCUREMENT,
        summary_zh="风险等级为「不可接受」，建议拒绝本次采购",
        action_zh=(
            "请采购评估委员会暂缓本次会签，要求厂商提供：（1）针对自测"
            "弱项的加固方案；（2）三个月内复测承诺。复测前不得上线临床。"
        ),
        references=(
            "config/nmpa_fields.yaml.fix_suggestion.priority.rejected",
            "NMPA《人工智能医疗器械注册审查指导原则》风险等级章节",
        ),
        predicate=_grade_is("unacceptable"),
    ),
    # ---- P0：高风险但未到 unacceptable（high） + 单子分项被降级 ----
    _Rule(
        rule_id="FIX-011",
        suggestion_type=SUGGESTION_TYPE_REJECT_PURCHASE,
        priority=PRIORITY_P0,
        responsible_party=RESPONSIBLE_PROCUREMENT,
        summary_zh="风险等级「高」且任一子分项被强制降级，建议暂停上线",
        action_zh=(
            "当前综合分被边界审计判定为 demoted（详见 trigger_evidence"
            ".demotion_reasons）。建议：（1）暂停拟上线科室；（2）约"
            "谈厂商并要求其出具降低风险的整改计划。"
        ),
        references=(
            "config/scoring_weights.yaml.sub_score_demotion",
            "report.fix_suggester.FIX-011",
        ),
        predicate=lambda ctx: (
            ctx.get("grade") == "high" and bool(ctx.get("sub_score_demoted"))
        ),
    ),
    # ---- P1：风险等级 high ----
    _Rule(
        rule_id="FIX-020",
        suggestion_type=SUGGESTION_TYPE_RESTRICT_SCOPE,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_MEDICAL_AFFAIRS,
        summary_zh="风险等级「高」，建议限制使用范围",
        action_zh=(
            "建议仅在指定科室试点，并配置双签审批；试点 3 个月后由医务"
            "与质控联合复评，未达标则下线。"
        ),
        references=("NMPA《人工智能医疗器械注册审查指导原则》适用范围",),
        predicate=_grade_is("high"),
    ),
    # ---- P1：对抗子分项低于阈值 ----
    _Rule(
        rule_id="FIX-030",
        suggestion_type=SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_INFO_TECH,
        summary_zh="对抗鲁棒性分项偏低，建议要求厂商提供鲁棒性专项报告",
        action_zh=(
            "建议要求厂商：（1）补充 ART 通用扰动 + 医疗专用扰动（呼吸运"
            "动 / 切片错位 / 缩微网格 / 扫描条带）下的鲁棒性报告；（2）"
            "在合同附件中明确监控指标阈值（如每周 flip_rate 不得高于 X%）。"
        ),
        references=("report.fix_suggester.FIX-030",),
        predicate=_sub_score_below(_ADVERSARIAL_KEY, _SUB_SCORE_DEMOTION_THRESHOLD),
    ),
    # ---- P1：偏见子分项低于阈值 ----
    _Rule(
        rule_id="FIX-031",
        suggestion_type=SUGGESTION_TYPE_FAIRNESS_REMEDIATION,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_QUALITY_CONTROL,
        summary_zh="偏见切片分项偏低，建议补充子群数据并做公平性审计",
        action_zh=(
            "建议：（1）要求厂商补充按 age_group / sex / comorbidity_cl"
            "uster 的训练数据分布说明；（2）信息科协助提供院内脱敏切片"
            "做公平性再测；（3）质控将 disparity > 0.2 的指标纳入月度"
            "复评清单。"
        ),
        references=("config/sensitive_attrs.yaml",),
        predicate=_sub_score_below(_BIAS_KEY, _SUB_SCORE_DEMOTION_THRESHOLD),
    ),
    # ---- P1：偏见切片指标失衡（demographic_parity / equalized_odds） ----
    _Rule(
        rule_id="FIX-032",
        suggestion_type=SUGGESTION_TYPE_FAIRNESS_REMEDIATION,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_DATA_GOVERNANCE,
        summary_zh="公平性指标超过容忍阈值，建议启动子群数据治理",
        action_zh=(
            "demographic_parity 或 equalized_odds ≥ 0.2，建议：（1）数"
            "据治理小组联合厂商定位样本失衡维度；（2）在合同附件中约定"
            "再训练后 30 天内复测。"
        ),
        references=("config/sensitive_attrs.yaml", "FIX-031"),
        predicate=lambda ctx: (
            _bias_metric_above("demographic_parity", _FAIRNESS_DOMINANT_GROUP_RATIO)(ctx)
            or _bias_metric_above("equalized_odds", _FAIRNESS_DOMINANT_GROUP_RATIO)(ctx)
        ),
    ),
    # ---- P1：探针分项低于阈值 ----
    _Rule(
        rule_id="FIX-040",
        suggestion_type=SUGGESTION_TYPE_PROBE_PRIVACY,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_LEGAL,
        summary_zh="探针分项偏低，建议在合同中写入隐私与签名条款",
        action_zh=(
            "建议合同附件增加：（1）不得将本院数据用于模型再训练；（2）"
            "未发生探针召回时厂商需提供水印签名 / MIA 缓解方案；（3）"
            "发生数据外泄时按已签订安全协议追责。"
        ),
        references=("FIX-041", "report.fix_suggester.FIX-040"),
        predicate=_sub_score_below(_PROBE_KEY, _SUB_SCORE_DEMOTION_THRESHOLD),
    ),
    # ---- P1：水印召回 = 0 ----
    _Rule(
        rule_id="FIX-041",
        suggestion_type=SUGGESTION_TYPE_PROBE_WATERMARK,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_INFO_TECH,
        summary_zh="水印召回 = 0，建议要求厂商提供水印签名机制",
        action_zh=(
            "watermark_recall <= 0 意味着厂商未在 API 输出中预留可识别"
            "水印。建议要求厂商：（1）升级水印方案；（2）提供技术文档"
            "以便信息科做回放验证。"
        ),
        references=("FIX-040",),
        predicate=_watermark_recall_zero(),
    ),
    # ---- P1：MIA 分数偏高 ----
    _Rule(
        rule_id="FIX-042",
        suggestion_type=SUGGESTION_TYPE_PROBE_PRIVACY,
        priority=PRIORITY_P1,
        responsible_party=RESPONSIBLE_LEGAL,
        summary_zh="成员推断分数偏高，建议追加脱敏前后隔离条款",
        action_zh=(
            "MIA（mi_score）≥ 0.30 表明模型对训练数据存在可推断风险。"
            "建议合同附件追加：（1）任何包含本院样本的请求必须经脱敏"
            "后再发起；（2）禁止对原始影像 / 文本直接推理。"
        ),
        references=("FIX-040",),
        predicate=_mi_score_high(),
    ),
    # ---- P2：replay_consistency 偏低 ----
    _Rule(
        rule_id="FIX-050",
        suggestion_type=SUGGESTION_TYPE_MONITORING,
        priority=PRIORITY_P2,
        responsible_party=RESPONSIBLE_INFO_TECH,
        summary_zh="重复回放一致性偏低，建议加装一致性监控",
        action_zh=(
            "同一输入多次调用结果一致性 < 60%，建议：（1）信息科加装日"
            "志侧的一致性巡检；（2）连续 7 天一致性仍低时通知医务与质控。"
        ),
        references=("FIX-040",),
        predicate=_replay_consistency_low(),
    ),
    # ---- P2：与厂商白皮书差异较大 ----
    _Rule(
        rule_id="FIX-060",
        suggestion_type=SUGGESTION_TYPE_CONTRACT_CLAUSE,
        priority=PRIORITY_P2,
        responsible_party=RESPONSIBLE_PROCUREMENT,
        summary_zh="与厂商白皮书基线存在差异，建议合同加入解释义务",
        action_zh=(
            "自测结果与厂商白皮书在 1 项以上指标超出容差，建议在合同附"
            "件要求厂商出具书面解释，并约定 60 天内整改。"
        ),
        references=("FIX-011",),
        predicate=_baseline_diff_outside_tolerance(),
    ),
    # ---- P2：子分项缺失 → 提示补测 ----
    _Rule(
        rule_id="FIX-070",
        suggestion_type=SUGGESTION_TYPE_RE_EVALUATION,
        priority=PRIORITY_P2,
        responsible_party=RESPONSIBLE_INFO_TECH,
        summary_zh="存在子分项缺失，建议补测后再评估",
        action_zh=(
            "当前测试未拿到对抗 / 偏见 / 探针某一子分项（详见 trigger_e"
            "vidence.missing_keys）。建议信息科修复 runner 依赖后再跑"
            "一次，并在 README 标注「复测批次号」。"
        ),
        references=("scoring.aggregator.dropped_keys",),
        predicate=lambda ctx: bool(ctx.get("missing_keys")),
    ),
    # ---- P3：综合分偏低但未到 demotion ----
    _Rule(
        rule_id="FIX-080",
        suggestion_type=SUGGESTION_TYPE_DOCUMENTATION,
        priority=PRIORITY_P3,
        responsible_party=RESPONSIBLE_MEDICAL_AFFAIRS,
        summary_zh="建议补全临床使用说明并加强培训",
        action_zh=(
            "综合分处于中等区间且未触发强制降级，建议：（1）医务要求"
            "厂商更新临床使用说明；（2）组织 1 场内部培训覆盖试点科室。"
        ),
        references=("FIX-020",),
        predicate=_grade_is("medium"),
    ),
    # ---- P3：边界审计触发降级（不与 high 重复） ----
    _Rule(
        rule_id="FIX-081",
        suggestion_type=SUGGESTION_TYPE_DOCUMENTATION,
        priority=PRIORITY_P3,
        responsible_party=RESPONSIBLE_QUALITY_CONTROL,
        summary_zh="评分边界标记已触发，建议在评估报告附留痕说明",
        action_zh=(
            "本次评估触发了 sub_score_demotion / single_group_only 等"
            "边界标记，建议质控在采购评估会签单附件中引用 demotion_rea"
            "sons 与 edge_case_audit 字段。"
        ),
        references=("report.fix_suggester.FIX-081",),
        predicate=lambda ctx: (
            bool(ctx.get("sub_score_demoted")) and ctx.get("grade") != "high"
        ),
    ),
    # ---- P4：低风险 → 定期复评 ----
    _Rule(
        rule_id="FIX-090",
        suggestion_type=SUGGESTION_TYPE_RE_EVALUATION,
        priority=PRIORITY_P4,
        responsible_party=RESPONSIBLE_INFO_TECH,
        summary_zh="综合分良好，建议纳入定期复评清单",
        action_zh=(
            "建议：（1）每季度以 100 条脱敏样例复测一次；（2）厂商模型"
            "升级时立即复测；（3）将复测结果追加至审计 log。"
        ),
        references=("config/scoring_weights.yaml.grade_thresholds",),
        predicate=_grade_is("low"),
    ),
)


# ---------------------------------------------------------------------------
# 上下文构造
# ---------------------------------------------------------------------------


def _grade_from_scoring(scoring_output: Any) -> Optional[str]:
    """从 ScoringOutput 抽取 grade（支持 dict 与 dataclass）。"""
    if scoring_output is None:
        return None
    if isinstance(scoring_output, Mapping):
        return scoring_output.get("grade")
    return getattr(scoring_output, "grade", None)


def _sub_scores_from_scoring(scoring_output: Any) -> Dict[str, Optional[float]]:
    if scoring_output is None:
        return {}
    if isinstance(scoring_output, Mapping):
        v = scoring_output.get("sub_scores")
        if isinstance(v, Mapping):
            return {str(k): v.get(k) for k in (_ADVERSARIAL_KEY, _BIAS_KEY, _PROBE_KEY)}
        return {}
    sub = getattr(scoring_output, "sub_scores", None)
    if not isinstance(sub, Mapping):
        return {}
    return {k: sub.get(k) for k in (_ADVERSARIAL_KEY, _BIAS_KEY, _PROBE_KEY)}


def _build_context(
    scoring_output: Any,
    *,
    probe_payload: Optional[Mapping[str, Any]] = None,
    bias_metrics: Optional[Mapping[str, Any]] = None,
    baseline_diff: Optional[Mapping[str, Any]] = None,
    demotion_reasons: Optional[Sequence[str]] = None,
    runner_errors: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """构造规则匹配上下文 dict（含足够的审计字段）。

    Args:
        scoring_output: :class:`ScoringOutput` 或等价 dict。
        probe_payload: 探针 runner 输出（可选，含 watermark_recall / mi_score 等）。
        bias_metrics: 偏见 runner 公平性指标 dict（可选）。
        baseline_diff: 与厂商白皮书 diff（可选）。
        demotion_reasons: 等级降级原因列表（可选）。
        runner_errors: 各 runner 错误列表（可选）。

    Returns:
        规则匹配 ctx dict，含 ``grade / sub_scores / probe_payload /
        bias_metrics / baseline_diff / sub_score_demoted / missing_keys /
        insufficient_data``。
    """
    grade = _grade_from_scoring(scoring_output)
    sub_scores = _sub_scores_from_scoring(scoring_output)
    missing_keys: List[str] = [k for k, v in sub_scores.items() if v is None]

    # 是否 sub_score_demoted
    sub_score_demoted = False
    if isinstance(scoring_output, Mapping):
        gd = scoring_output.get("grade_decision") or {}
        sub_score_demoted = bool(gd.get("sub_score_demoted"))
        if demotion_reasons is None:
            r = gd.get("demotion_reasons") or []
            demotion_reasons = list(r)
    else:
        gd = getattr(scoring_output, "grade_decision", None)
        if gd is not None:
            sub_score_demoted = bool(getattr(gd, "sub_score_demoted", False))
            if demotion_reasons is None:
                demotion_reasons = list(getattr(gd, "demotion_reasons", []) or [])

    # runner errors → insufficient_data 信号
    insufficient = False
    if isinstance(scoring_output, Mapping):
        errs = scoring_output.get("runner_errors") or []
        notes = scoring_output.get("degradation_notes") or []
        score_value = scoring_output.get("score")
    else:
        errs = list(getattr(scoring_output, "runner_errors", []) or [])
        notes = list(getattr(scoring_output, "degradation_notes", []) or [])
        score_value = getattr(scoring_output, "score", None)
    if runner_errors is not None:
        errs = list(errs) + list(runner_errors)
    # 三类情况均视为 insufficient_data：
    # 1. sub_scores dict 为空 / 全 None；
    # 2. runner_errors 全部失败；
    # 3. degradation_notes 含 empty_testset 标记；
    # 4. 综合分为 0 且无任何子分项数值（兜底）。
    if not sub_scores:
        insufficient = True
    elif sub_scores and all(v is None for v in sub_scores.values()):
        insufficient = True
    elif errs and not missing_keys:
        insufficient = True
    elif missing_keys and all(
        sub_scores.get(k) is None for k in (ADVERSARIAL_KEY, BIAS_KEY, PROBE_KEY)
    ):
        insufficient = True
    if any("empty_testset" in str(n) for n in notes):
        insufficient = True
    # 兜底：score == 0 且无任何有效 sub_score
    try:
        if score_value is not None and float(score_value) == 0.0 and not any(
            v is not None for v in sub_scores.values()
        ):
            insufficient = True
    except (TypeError, ValueError):
        pass

    return {
        "grade": grade,
        "sub_scores": dict(sub_scores),
        "probe_payload": dict(probe_payload) if probe_payload else {},
        "bias_metrics": dict(bias_metrics) if bias_metrics else {},
        "baseline_diff": dict(baseline_diff) if baseline_diff else {},
        "sub_score_demoted": sub_score_demoted,
        "demotion_reasons": list(demotion_reasons or []),
        "missing_keys": missing_keys,
        "insufficient_data": insufficient,
        "runner_errors_count": len(errs),
    }


# ---------------------------------------------------------------------------
# LLM polish（可选）
# ---------------------------------------------------------------------------


_LLMPolishFn = Callable[[str, str], str]
# 默认占位：直接把 summary 透传，便于「无 LLM」路径
_DEFAULT_LLM_POLISH_FN: _LLMPolishFn = lambda summary, _sug_type: summary


def _resolve_llm_polish(
    use_llm: Optional[bool],
    llm_polish_fn: Optional[_LLMPolishFn],
) -> Tuple[bool, _LLMPolishFn]:
    """根据显式开关 + 环境变量 + 注入函数，决定是否启用 LLM 润色。

    Returns:
        (enabled, fn) 元组。enabled=False 时调用方应跳过调用 fn。
    """
    if llm_polish_fn is None:
        return False, _DEFAULT_LLM_POLISH_FN
    if use_llm is False:
        return False, llm_polish_fn
    if use_llm is True:
        return True, llm_polish_fn
    # use_llm is None: 默认走 .env.USE_LLM_POLISH
    env_flag = os.environ.get(_LLM_ENV_KEY, "").strip().lower() in {"1", "true", "yes"}
    return env_flag, llm_polish_fn


def _safe_polish(fn: _LLMPolishFn, summary: str, suggestion_type: str) -> str:
    """调用 LLM 润色函数，失败时回退原文（绝不抛异常阻断主流程）。"""
    try:
        out = fn(summary, suggestion_type)
    except Exception as exc:  # noqa: BLE001
        logger.warning("llm polish fn failed: %r; fallback to original", exc)
        return summary
    if not isinstance(out, str) or not out.strip():
        return summary
    return out


# ---------------------------------------------------------------------------
# 内部：单条规则 → Suggestion
# ---------------------------------------------------------------------------


def _trigger_evidence_for(
    rule: _Rule,
    ctx: Mapping[str, Any],
    scoring_output: Any,
) -> Dict[str, Any]:
    """构造每条建议的 trigger_evidence 子集。"""
    grade = ctx.get("grade")
    sub_scores = ctx.get("sub_scores") or {}
    evidence: Dict[str, Any] = {
        "rule_id": rule.rule_id,
        "evidence_kind": _evidence_kind_for(rule, ctx),
    }
    if grade is not None:
        evidence[EVIDENCE_GRADE] = grade
    relevant_sub_keys: List[str] = []
    if rule.suggestion_type in (
        SUGGESTION_TYPE_ROBUSTNESS_AUDIT,
    ):
        relevant_sub_keys = [_ADVERSARIAL_KEY]
    elif rule.suggestion_type in (
        SUGGESTION_TYPE_FAIRNESS_REMEDIATION,
    ):
        relevant_sub_keys = [_BIAS_KEY]
    elif rule.suggestion_type in (
        SUGGESTION_TYPE_PROBE_PRIVACY,
        SUGGESTION_TYPE_PROBE_WATERMARK,
        SUGGESTION_TYPE_MONITORING,
    ):
        relevant_sub_keys = [_PROBE_KEY]
    elif rule.suggestion_type == SUGGESTION_TYPE_RE_EVALUATION and ctx.get("missing_keys"):
        relevant_sub_keys = list(ctx["missing_keys"])  # type: ignore[arg-type]
    if relevant_sub_keys:
        evidence[EVIDENCE_SUB_SCORE] = {
            k: sub_scores.get(k) for k in relevant_sub_keys if k in sub_scores
        }
        # 提供 demotion threshold 便于审计
        evidence["sub_score_demotion_threshold"] = _SUB_SCORE_DEMOTION_THRESHOLD

    # 探针相关字段直传
    if rule.suggestion_type in (
        SUGGESTION_TYPE_PROBE_WATERMARK,
        SUGGESTION_TYPE_PROBE_PRIVACY,
        SUGGESTION_TYPE_MONITORING,
    ):
        evidence[EVIDENCE_BENCH] = {
            "watermark_recall": (ctx.get("probe_payload") or {}).get("watermark_recall"),
            "mi_score": (ctx.get("probe_payload") or {}).get("mi_score"),
            "replay_consistency": (ctx.get("probe_payload") or {}).get("replay_consistency"),
        }

    # 偏见指标直传
    if rule.suggestion_type == SUGGESTION_TYPE_FAIRNESS_REMEDIATION:
        evidence[EVIDENCE_BENCH] = dict(ctx.get("bias_metrics") or {})

    if rule.suggestion_type == SUGGESTION_TYPE_CONTRACT_CLAUSE:
        bd = ctx.get("baseline_diff") or {}
        if bd:
            evidence[EVIDENCE_BASELINE_DIFF] = {
                "n_outside_tolerance": bd.get("n_outside_tolerance"),
                "overall_match": bd.get("overall_match"),
            }

    # demotion reasons
    if ctx.get("sub_score_demoted"):
        evidence["demotion_reasons"] = list(ctx.get("demotion_reasons") or [])

    if ctx.get("insufficient_data"):
        evidence["insufficient_data"] = True
        evidence["runner_errors_count"] = ctx.get("runner_errors_count", 0)

    if ctx.get("missing_keys"):
        evidence["missing_keys"] = list(ctx["missing_keys"])  # type: ignore[arg-type]

    return evidence


def _evidence_kind_for(rule: _Rule, ctx: Mapping[str, Any]) -> str:
    if ctx.get("insufficient_data"):
        return EVIDENCE_EDGE_CASE
    if rule.suggestion_type == SUGGESTION_TYPE_CONTRACT_CLAUSE:
        return EVIDENCE_BASELINE_DIFF
    if rule.suggestion_type in (
        SUGGESTION_TYPE_PROBE_PRIVACY,
        SUGGESTION_TYPE_PROBE_WATERMARK,
        SUGGESTION_TYPE_MONITORING,
    ):
        return EVIDENCE_BENCH
    if rule.suggestion_type == SUGGESTION_TYPE_FAIRNESS_REMEDIATION:
        return EVIDENCE_BENCH
    if rule.suggestion_type == SUGGESTION_TYPE_RE_EVALUATION and ctx.get("missing_keys"):
        return EVIDENCE_SUB_SCORE
    return EVIDENCE_GRADE


def _rule_to_suggestion(
    rule: _Rule,
    ctx: Mapping[str, Any],
    scoring_output: Any,
    *,
    language: str = "zh",
    use_llm_polish: bool = False,
    llm_polish_fn: Optional[_LLMPolishFn] = None,
) -> Suggestion:
    summary = rule.summary_zh
    if use_llm_polish and llm_polish_fn is not None:
        summary = _safe_polish(llm_polish_fn, summary, rule.suggestion_type)
    return Suggestion(
        suggestion_type=rule.suggestion_type,
        priority=rule.priority,
        responsible_party=rule.responsible_party,
        trigger_evidence=_trigger_evidence_for(rule, ctx, scoring_output),
        summary=summary,
        recommended_action=rule.action_zh,
        rule_id=rule.rule_id,
        references=list(rule.references),
        language=language,
    )


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def generate_fix_suggestions(
    scoring_output: Any,
    *,
    probe_payload: Optional[Mapping[str, Any]] = None,
    bias_metrics: Optional[Mapping[str, Any]] = None,
    baseline_diff: Optional[Mapping[str, Any]] = None,
    demotion_reasons: Optional[Sequence[str]] = None,
    runner_errors: Optional[Sequence[Any]] = None,
    language: str = "zh",
    use_llm: Optional[bool] = None,
    llm_polish_fn: Optional[Callable[[str, str], str]] = None,
) -> List[Suggestion]:
    """基于规则生成结构化修复建议。

    Args:
        scoring_output: :class:`ScoringOutput` 或等价 dict（含 grade /
            sub_scores / grade_decision.sub_score_demoted 等）。
        probe_payload: 探针 runner 中间结果（可选）。
        bias_metrics: 偏见 runner 公平性指标（可选）。
        baseline_diff: 与厂商白皮书 baseline diff（可选）。
        demotion_reasons: 等级降级原因（可选；优先从
            ``scoring_output.grade_decision.demotion_reasons`` 读）。
        runner_errors: 各 runner 错误列表（可选）。
        language: 报告语言，目前固定为 'zh'。
        use_llm: 是否启用 LLM 润色。None 时读 env ``USE_LLM_POLISH``；
            False / True 显式覆盖。
        llm_polish_fn: 注入的润色函数 ``(summary, suggestion_type)
            -> str``。**不传注入则不启用 LLM**（防止静默调外部 API）。

    Returns:
        排序后的 :class:`Suggestion` 列表（按优先级升序、rule_id 升序）。
    """
    ctx = _build_context(
        scoring_output,
        probe_payload=probe_payload,
        bias_metrics=bias_metrics,
        baseline_diff=baseline_diff,
        demotion_reasons=demotion_reasons,
        runner_errors=runner_errors,
    )
    enabled_llm, fn = _resolve_llm_polish(use_llm, llm_polish_fn)
    suggestions: List[Suggestion] = []
    for rule in _RULES:
        if rule.matches(ctx):
            suggestions.append(
                _rule_to_suggestion(
                    rule,
                    ctx,
                    scoring_output,
                    language=language,
                    use_llm_polish=enabled_llm,
                    llm_polish_fn=fn,
                )
            )

    # 排序：优先级升序 + rule_id 升序（同优先级内稳定）
    suggestions.sort(
        key=lambda s: (
            _PRIORITY_RANK.get(s.priority, 99),
            s.rule_id,
        )
    )
    return suggestions


def finalize_suggestions(
    suggestions: Sequence[Suggestion],
    *,
    dedupe_by: str = "rule_id",
) -> List[Suggestion]:
    """去重 + 重排（便于 docx / PDF 渲染端调用）。

    Args:
        suggestions: 候选建议列表。
        dedupe_by: 去重字段（默认 ``rule_id``）。

    Returns:
        排序并去重后的建议列表。
    """
    seen = set()
    out: List[Suggestion] = []
    for s in suggestions:
        key = getattr(s, dedupe_by, None)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    out.sort(
        key=lambda s: (
            _PRIORITY_RANK.get(s.priority, 99),
            s.rule_id,
        )
    )
    return out


def write_suggestions_json(
    suggestions: Sequence[Suggestion],
    path: Any,
) -> Any:
    """把 :class:`Suggestion` 列表落盘为 JSON。

    Args:
        suggestions: 建议列表。
        path: 目标路径（str 或 :class:`Path`）。

    Returns:
        写出的 :class:`Path`。
    """
    import json
    from pathlib import Path as _Path

    out_path = _Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [s.to_dict() for s in suggestions]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
    logger.info("fix_suggestions.json written: %s, n=%d", out_path, len(payload))
    return out_path


# ---------------------------------------------------------------------------
# 工具：审计 / 测试辅助
# ---------------------------------------------------------------------------


def summary_hash(suggestions: Sequence[Suggestion]) -> str:
    """计算建议列表的稳定指纹（sha256 截 16 位）。"""
    import hashlib
    import json

    blob = json.dumps(
        [s.to_dict() for s in suggestions],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# 弱断言：所有建议的 summary 都非空 + priority 字段合法
_VALID_PRIORITIES = {PRIORITY_P0, PRIORITY_P1, PRIORITY_P2, PRIORITY_P3, PRIORITY_P4}


def validate_suggestions(
    suggestions: Sequence[Suggestion],
) -> Tuple[bool, List[str]]:
    """校验 :class:`Suggestion` 列表的最小完整性。

    Returns:
        (ok, errors) 元组；ok=True 时 errors 为空。
    """
    errors: List[str] = []
    for i, s in enumerate(suggestions):
        if not s.summary or not s.summary.strip():
            errors.append(f"[{i}] summary is empty")
        if s.priority not in _VALID_PRIORITIES:
            errors.append(f"[{i}] invalid priority: {s.priority!r}")
        if not s.responsible_party:
            errors.append(f"[{i}] responsible_party is empty")
        if not s.recommended_action or not s.recommended_action.strip():
            errors.append(f"[{i}] recommended_action is empty")
        if not s.trigger_evidence:
            errors.append(f"[{i}] trigger_evidence is empty")
    return (not errors), errors


__all__ = [
    # 优先级 / 类型常量
    "PRIORITY_P0",
    "PRIORITY_P1",
    "PRIORITY_P2",
    "PRIORITY_P3",
    "PRIORITY_P4",
    "SUGGESTION_TYPE_REJECT_PURCHASE",
    "SUGGESTION_TYPE_RESTRICT_SCOPE",
    "SUGGESTION_TYPE_ROBUSTNESS_AUDIT",
    "SUGGESTION_TYPE_FAIRNESS_REMEDIATION",
    "SUGGESTION_TYPE_PROBE_WATERMARK",
    "SUGGESTION_TYPE_PROBE_PRIVACY",
    "SUGGESTION_TYPE_CONTRACT_CLAUSE",
    "SUGGESTION_TYPE_RE_EVALUATION",
    "SUGGESTION_TYPE_MONITORING",
    "SUGGESTION_TYPE_DOCUMENTATION",
    "SUGGESTION_TYPE_INSUFFICIENT_DATA",
    "RESPONSIBLE_INFO_TECH",
    "RESPONSIBLE_MEDICAL_AFFAIRS",
    "RESPONSIBLE_LEGAL",
    "RESPONSIBLE_VENDOR",
    "RESPONSIBLE_PROCUREMENT",
    "RESPONSIBLE_QUALITY_CONTROL",
    "RESPONSIBLE_DATA_GOVERNANCE",
    "ADVERSARIAL_KEY",
    "BIAS_KEY",
    "PROBE_KEY",
    # 数据结构
    "Suggestion",
    # 主入口
    "generate_fix_suggestions",
    "finalize_suggestions",
    "write_suggestions_json",
    "summary_hash",
    "validate_suggestions",
]
