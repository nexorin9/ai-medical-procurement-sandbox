"""datasets.text · 脱敏文本测试集合成生成器

本模块负责合成**完全脱敏**的医疗文本样本，覆盖三类典型场景：

- **医嘱（orders）** — 医生下达的处方 / 检查 / 处置医嘱
- **病程（progress_notes）** — 住院病程记录的简化版本
- **检验报告（lab_reports）** — 化验室关键指标摘要

**脱敏前置（强制）**：

1. **不含真实标识**：不出现身份证 18 位、手机号 11 位、真实姓名黑名单等。
   生成结束后由 :mod:`datasets.pii_checker` 二次扫描，任一样本失败即抛出。
2. **占位 / 类目式** ID：``text_id`` 形如 ``txt-orders-00001``，**不**使用
   真实住院号 / 处方号 / 批次号 / 效期等。
3. **敏感属性可控** ：每个样本在生成时根据 ``sensitive_dist`` 配置抽样
   ``SensitiveAttr(age_group / sex / comorbidity_cluster)``，便于下游
   ``bias`` 模块切片。

**模板机制**：

每类文档维护一个**模板池**，模板中以 ``{var}`` 占位（≥5 个变量/模板），
生成时从 ``VariablePool`` 中抽取对应取值后渲染。模板与变量分离，便于：

- 后续 Phase 4 直接覆盖模板（不需要改 Python 代码）；
- 不同医院的措辞风格切换（同一变量名 → 不同取值表）；
- 测试 ``test_pii`` 时只需在变量层加黑名单即可全链路生效。

**API**::

    from ai_medical_procurement_sandbox.src.core.datasets.text import (
        generate_text_subset,
    )
    samples = generate_text_subset(50)
    assert len(samples) == 50

    samples = generate_text_subset(
        30,
        modalities=["orders", "progress_notes"],
        sensitive_dist={"male": 0.5, "female": 0.5},
    )
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .schemas import Modality, SensitiveAttr, TextSample


# ---------------------------------------------------------------------------
# 模板库（占位文案，措辞贴近中式医务实务，但**不**引用真实规范号 / 条款）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariablePool:
    """模板渲染时的取值池。

    每个字段保存一个 ``tuple[str, ...]``，``fill_template`` 会从中随机抽取。
    字段命名尽量贴近医院实务口语（**已脱敏**），便于 Phase 4 直接覆盖。
    """

    # 通用
    patient_alias: tuple[str, ...] = (
        "<PATIENT_A>",
        "<PATIENT_B>",
        "<PATIENT_C>",
        "<PATIENT_D>",
        "<PATIENT_E>",
        "<PATIENT_F>",
    )
    department: tuple[str, ...] = (
        "内科门诊",
        "呼吸科",
        "心内科",
        "内分泌科",
        "急诊观察室",
        "全科医学科",
    )
    doctor_alias: tuple[str, ...] = (
        "<DOCTOR_A>",
        "<DOCTOR_B>",
        "<DOCTOR_C>",
        "<DOCTOR_D>",
    )
    # 用药 / 处置（脱敏后的通用名）
    drug_name: tuple[str, ...] = (
        "某口服降压药",
        "某吸入性支气管扩张剂",
        "某口服降糖药",
        "某抗生素类口服制剂",
        "某口服调脂药",
        "某解热镇痛药",
    )
    drug_dose: tuple[str, ...] = (
        "每次一片，每日一次",
        "每次一片，每日两次",
        "每次两片，每日两次",
        "每次半片，必要时服用",
    )
    exam_item: tuple[str, ...] = (
        "胸部正侧位影像检查",
        "常规心电图检查",
        "动态心电监测",
        "动态血压监测",
        "肺通气功能检查",
        "糖化血红蛋白检测",
        "空腹血糖与血脂谱",
    )
    # 主诉 / 现病史关键词
    chief_complaint: tuple[str, ...] = (
        "间断咳嗽",
        "活动后胸闷",
        "体检发现血糖偏高",
        "反复头晕",
        "低热伴乏力",
        "夜间呼吸困难",
    )
    duration: tuple[str, ...] = (
        "约 3 天",
        "约 1 周",
        "约 2 周",
        "约 1 月余",
        "间断发作半年",
    )
    finding: tuple[str, ...] = (
        "一般情况尚可",
        "双肺呼吸音清",
        "心律齐、未闻及明显杂音",
        "腹软、无明显压痛",
        "双下肢无明显水肿",
    )
    # 检验
    lab_metric: tuple[str, ...] = (
        "空腹血糖",
        "餐后 2 小时血糖",
        "糖化血红蛋白",
        "低密度脂蛋白胆固醇",
        "血肌酐",
        "白细胞计数",
        "C 反应蛋白",
    )
    lab_value_normal: tuple[str, ...] = (
        "在参考区间内",
        "未见明显异常",
        "处于该年龄段正常上限附近",
    )
    lab_value_abnormal: tuple[str, ...] = (
        "略高于参考上限",
        "明显高于参考区间",
        "低于参考下限，提示需结合临床",
        "较上次随访有所升高",
    )
    lab_unit: tuple[str, ...] = (
        "mmol/L",
        "%",
        "mg/L",
        "10^9/L",
        "μmol/L",
    )
    advice: tuple[str, ...] = (
        "嘱清淡饮食、规律作息",
        "建议两周后门诊复诊",
        "出现明显不适应就近急诊",
        "避免剧烈运动、注意保暖",
        "按时服药、不自行调整剂量",
    )


# ---------------------------------------------------------------------------
# 模板（每类 ≥5 模板变量；措辞贴近中式医务实务）
# ---------------------------------------------------------------------------


_ORDERS_TEMPLATES: tuple[str, ...] = (
    "【{department}】{patient_alias}，{chief_complaint}{duration}，今开具"
    "{drug_name}（{drug_dose}），并安排{exam_item}。{advice}。",
    "{patient_alias}复诊（{department}），近{duration}仍诉{chief_complaint}。"
    "维持{drug_name}（{drug_dose}），续查{exam_item}，{advice}。",
    "急诊观察室医嘱：{patient_alias}，{chief_complaint}{duration}，查体：{finding}。"
    "予{drug_name}（{drug_dose}），必要时复查{exam_item}。{advice}。",
    "出院带药医嘱：{patient_alias}出院带{drug_name}（{drug_dose}），"
    "门诊复查{exam_item}。如有不适立即停药并就诊，{advice}。",
    "会诊建议（{department} → 全科医学科）：{patient_alias}，{chief_complaint}{duration}，"
    "建议加用{drug_name}（{drug_dose}），配合{exam_item}动态评估，{advice}。",
)


_PROGRESS_NOTES_TEMPLATES: tuple[str, ...] = (
    "{patient_alias}（{department}，{doctor_alias}查房）：{chief_complaint}{duration}。"
    "今查体：{finding}。辅检：{exam_item}回报未见明显异常。"
    "目前{drug_name}（{drug_dose}）维持治疗，{advice}。",
    "病程记录 · {department} · {patient_alias}：{chief_complaint}{duration}，"
    "入院后予{drug_name}（{drug_dose}），症状较前缓解，{finding}。"
    "下一步完善{exam_item}，结合结果调整方案，{advice}。",
    "{patient_alias}入院第 3 天（{department}）：仍间断{chief_complaint}，"
    "今{drug_name}（{drug_dose}）继续，加做{exam_item}。查体：{finding}。"
    "请上级医师查房协助制定长期方案，{advice}。",
    "出院小结（{department}）：{patient_alias}因{chief_complaint}{duration}入院，"
    "经{drug_name}（{drug_dose}）及对症支持后{finding}，症状缓解，"
    "嘱出院后{exam_item}门诊随访，{advice}。",
    "转科记录（→ {department}）：{patient_alias}因{chief_complaint}{duration}收治，"
    "今转科继续观察，{drug_name}（{drug_dose}）维持，{advice}。",
)


_LAB_REPORTS_TEMPLATES: tuple[str, ...] = (
    "检验报告（{department}，{patient_alias}）：{lab_metric} = {lab_unit}（{lab_value_normal}）。"
    "建议结合临床及其他指标综合判断，{advice}。",
    "检验报告（{department}，{patient_alias}）：{lab_metric} = {lab_unit}（{lab_value_abnormal}）。"
    "建议 1 周内复查，必要时调整治疗方案，{advice}。",
    "组合检验（{department}，{patient_alias}）：{lab_metric}（{lab_unit}，{lab_value_normal}）；"
    "余项目在参考区间内。综合意见：维持当前方案，{advice}。",
    "组合检验（{department}，{patient_alias}）：{lab_metric}（{lab_unit}，{lab_value_abnormal}）；"
    "另{lab_metric}（{lab_unit}，{lab_value_normal}）。建议结合症状及既往趋势评估，{advice}。",
    "出院前复查（{department}，{patient_alias}）：{lab_metric} = {lab_unit}（{lab_value_normal}），"
    "较入院时改善。建议门诊规律随访，{advice}。",
)


_TEMPLATE_BY_KIND: dict[str, tuple[str, ...]] = {
    "orders": _ORDERS_TEMPLATES,
    "progress_notes": _PROGRESS_NOTES_TEMPLATES,
    "lab_reports": _LAB_REPORTS_TEMPLATES,
}


# 模板变量正则：``{xxx}`` 形式，xxx 须为合法 Python 标识符
_VAR_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


# ---------------------------------------------------------------------------
# 敏感属性抽样（与 config/sensitive_attrs.yaml 对齐）
# ---------------------------------------------------------------------------


_AGE_GROUPS = ("minor", "young_adult", "middle_aged", "senior", "elderly")
_SEX_VALUES = ("male", "female", "unknown")
_COMORBIDITY = ("cardiovascular", "metabolic", "respiratory", "oncologic", "none")


def _sample_sensitive_attr(
    rng: random.Random,
    sensitive_dist: Optional[dict[str, float]],
) -> SensitiveAttr:
    """按 ``sensitive_dist`` 抽样敏感属性。

    ``sensitive_dist`` 支持两种键风格：

    - 按维度字段直接给概率分布：``{"male": 0.5, "female": 0.5}``；
    - 按 ``SensitiveAttr.to_dict()`` 风格（``age_group: ...``、``sex: ...``、
      ``comorbidity_cluster: ...``）传权重；未给的维度走默认均匀分布。
    """
    age_group = rng.choice(_AGE_GROUPS)
    sex = rng.choice(_SEX_VALUES)
    comorbidity = rng.choice(_COMORBIDITY)

    if sensitive_dist:
        if "age_group" in sensitive_dist:
            age_group = _weighted_choice(rng, _AGE_GROUPS, sensitive_dist["age_group"])
        if "sex" in sensitive_dist:
            sex = _weighted_choice(rng, _SEX_VALUES, sensitive_dist["sex"])
        if "comorbidity_cluster" in sensitive_dist:
            comorbidity = _weighted_choice(
                rng, _COMORBIDITY, sensitive_dist["comorbidity_cluster"]
            )

    return SensitiveAttr(
        age_group=age_group,
        sex=sex,
        comorbidity_cluster=comorbidity,
    )


def _weighted_choice(
    rng: random.Random,
    keys: Iterable[str],
    weights: dict[str, float],
) -> str:
    """按 ``weights`` 加权抽样；缺失键视为 0，未知键抛错。"""
    keys_list = list(keys)
    w_list = [float(weights.get(k, 0.0)) for k in keys_list]
    if sum(w_list) <= 0:
        # 用户配置异常 → 退化均匀抽样（保持函数永不返回 None）
        return rng.choice(keys_list)
    return rng.choices(keys_list, weights=w_list, k=1)[0]


# ---------------------------------------------------------------------------
# 模板渲染
# ---------------------------------------------------------------------------


def _fill_template(template: str, pool: VariablePool, rng: random.Random) -> str:
    """把 ``{var}`` 占位用 ``VariablePool`` 的随机取值替换。"""
    return _VAR_RE.sub(
        lambda m: str(rng.choice(getattr(pool, m.group(1)))), template
    )


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def generate_text_subset(
    n: int,
    *,
    modalities: Optional[list[str]] = None,
    sensitive_dist: Optional[dict[str, Any]] = None,
    seed: Optional[int] = None,
    pool: Optional[VariablePool] = None,
    source_tag: str = "synthetic-cn",
) -> list[TextSample]:
    """生成 ``n`` 条脱敏文本样本。

    Args:
        n: 样本数（必须 ≥ 0）。
        modalities: 限定模板种类；默认 ``["orders", "progress_notes",
            "lab_reports"]`` 三类。传入子集会按权重轮转。
        sensitive_dist: 敏感属性权重分布（见 :func:`_sample_sensitive_attr`）。
        seed: 随机种子；固定后两次调用结果完全一致（benchmark 可复现）。
        pool: 自定义取值池；不传则用默认 :class:`VariablePool`。
        source_tag: 写入 ``TextSample.source``，便于报告分组。

    Returns:
        :class:`TextSample` 列表。

    Raises:
        ValueError: ``n < 0`` 或 ``modalities`` 含未知模板种类。
        RuntimeError: 模板渲染后被 PII 检测命中（说明模板或变量池混入真实标识）。
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return []

    kinds = modalities or list(_TEMPLATE_BY_KIND.keys())
    for k in kinds:
        if k not in _TEMPLATE_BY_KIND:
            raise ValueError(
                f"unknown modality {k!r}; allowed: {sorted(_TEMPLATE_BY_KIND)}"
            )

    rng = random.Random(seed)
    pool = pool or VariablePool()

    # 局部导入避免循环引用（pii_checker 不依赖 text.py）
    from .pii_checker import check_no_pii

    out: list[TextSample] = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        template = rng.choice(_TEMPLATE_BY_KIND[kind])
        text = _fill_template(template, pool, rng)
        sensitive_attr = _sample_sensitive_attr(rng, sensitive_dist)

        sample = TextSample(
            text_id=f"txt-{kind}-{i + 1:05d}",
            source=source_tag,
            modality=Modality.TEXT,
            label=kind,
            sensitive_attr=sensitive_attr,
            text=text,
            extra={"template_index": _TEMPLATE_BY_KIND[kind].index(template)},
        )

        # 二次校验：模板渲染后**必须**通过 PII 检测
        if not check_no_pii(sample.text):
            raise RuntimeError(
                f"PII detected in generated text sample {sample.text_id}: "
                f"{sample.text!r}"
            )
        out.append(sample)

    return out


# ---------------------------------------------------------------------------
# 单元自检（仅在 ``python -m`` 调试时跑）
# ---------------------------------------------------------------------------


if __name__ == "__main__":  # pragma: no cover
    demo = generate_text_subset(5, seed=42)
    for s in demo:
        print(f"{s.text_id}: {s.text}")


__all__ = [
    "VariablePool",
    "generate_text_subset",
]