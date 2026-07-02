"""datasets.pii_checker · 文本样本的 PII（个人可识别信息）检测

为 :mod:`datasets.text` 生成的合成医嘱 / 病程 / 检验报告做**生成后
二次扫描**，确保任何样本都**不**包含：

1. **身份证号**：中国大陆 18 位身份证（含地址码 / 出生日期 / 顺序码 / 校验位）。
2. **手机号**：中国大陆 11 位手机号（``1[3-9]\\d{9}``）。
3. **真实姓名黑名单**：常见姓氏 + 2–3 字中文名的组合（防真正姓名滑入）；
   真实姓名数据不在本仓库维护，**默认名单只用于**自我防御，**不**作
   为权威黑名单。
4. **住院号 / 处方号格式**：形如 ``ZY-20240115-001`` 这类业务流水号
   （看似虚构，但与医院实务极相似，易被误读为真实标识 → 一律拒绝）。
5. **真实电话号码片段**：座机区号 + 8 位号码（``0\\d{2,3}-\\d{7,8}``）。

**轻量化原则**：所有正则均为**纯字符串**正则，**不依赖**第三方 NLP 库，
便于在脱敏合成 pipeline 中零成本调用。

**API**::

    from ai_medical_procurement_sandbox.src.core.datasets.pii_checker import (
        check_no_pii,
        PIIMatch,
    )
    ok = check_no_pii("某患者因间断咳嗽就诊，建议对症处理。")
    assert ok is True

    matches = find_pii("张三 13800138000")
    for m in matches:
        print(m.kind, m.value, m.span)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PIIMatch:
    """单条 PII 命中。

    Attributes:
        kind: PII 类别（如 ``id_card`` / ``mobile`` / ``name_blacklist`` 等）。
        value: 命中片段原文（便于日志 / 报告）。
        span: ``(start, end)`` 字符偏移（与 :func:`find_pii` 一致）。
    """

    kind: str
    value: str
    span: tuple[int, int]


# ---------------------------------------------------------------------------
# 正则库（**轻量**纯字符串正则；不依赖任何 NLP 包）
# ---------------------------------------------------------------------------


# 中国大陆身份证号（18 位，含末位 X）：\d{17}[\dXx]
_ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")

# 中国大陆手机号（11 位）：1[3-9]\d{9}
_MOBILE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")

# 中国大陆座机（带区号）：0\d{2,3}-\d{7,8}
_LANDLINE_RE = re.compile(r"(?<!\d)0\d{2,3}-\d{7,8}(?!\d)")

# 业务流水号（住院号 / 处方号 / 批次号）：前缀-年月日-序号
# 例如 ZY-20240115-001、CF-20240601-A001 —— 与医院实务太像，**全部拒收**。
_BUSINESS_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:ZY|CF|RC|YP|BD|LOT|BATCH|ORD)[-_]\d{6,8}[-_][A-Za-z0-9]{1,6}(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 真实姓名黑名单（常见姓氏 + 2–3 字中文名，**仅**用于自我防御）
_NAME_BLACKLIST: tuple[str, ...] = (
    # === 高频姓氏 + 常见名（仅作 sentinel；非真实患者数据） ===
    "张三", "李四", "王五", "赵六", "钱七", "孙八", "周九", "吴十",
    "张伟", "李娜", "王芳", "刘洋", "陈静", "杨敏", "黄磊", "周杰",
    "吴琳", "徐峰", "孙浩", "马云", "朱涛", "胡军", "郭强", "林涛",
    # === 口语化、容易被无意代入的姓名组合 ===
    "张先生", "李女士", "王主任", "赵医生",
    # === 英文姓氏 + 名（中文病程模板不常见，但模板泛化时仍拦截） ===
    "John Smith", "Jane Doe", "Michael Johnson",
)


# 真实姓名黑名单以「子串匹配」扫描；为避免误判，**要求**姓名两侧出现
# 非中文字符（句首/句末/标点/空格）以降低假阳。
_NAME_NEIGHBOR_RE = re.compile(
    r"(?:^|(?<=[^一-龥]))(" + "|".join(re.escape(n) for n in _NAME_BLACKLIST) + r")(?:$|(?=[^一-龥]))"
)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def find_pii(text: str) -> list[PIIMatch]:
    """扫描 ``text`` 中所有 PII 命中。

    Args:
        text: 待扫描字符串（已确保 ``str`` 类型）。

    Returns:
        :class:`PIIMatch` 列表；空列表代表**无 PII**。
    """
    if not isinstance(text, str):
        raise TypeError(f"find_pii expects str, got {type(text).__name__}")

    matches: list[PIIMatch] = []

    for regex, kind in (
        (_ID_CARD_RE, "id_card"),
        (_MOBILE_RE, "mobile"),
        (_LANDLINE_RE, "landline"),
        (_BUSINESS_ID_RE, "business_id"),
    ):
        for m in regex.finditer(text):
            matches.append(PIIMatch(kind=kind, value=m.group(0), span=m.span()))

    for m in _NAME_NEIGHBOR_RE.finditer(text):
        matches.append(PIIMatch(kind="name_blacklist", value=m.group(1), span=m.span(1)))

    # 按出现位置排序，便于报告/审计
    matches.sort(key=lambda x: (x.span[0], x.span[1]))
    return matches


def check_no_pii(text: str) -> bool:
    """快速判定 ``text`` 是否**完全无 PII**。

    Returns:
        ``True`` 表示无 PII；``False`` 表示至少命中一条。
    """
    return len(find_pii(text)) == 0


def summarize_pii(matches: Iterable[PIIMatch]) -> dict[str, int]:
    """按 ``PIIMatch.kind`` 统计命中数量，便于报告侧聚合。"""
    summary: dict[str, int] = {}
    for m in matches:
        summary[m.kind] = summary.get(m.kind, 0) + 1
    return summary


# ---------------------------------------------------------------------------
# 单元自检（仅 ``python -m`` 时跑）
# ---------------------------------------------------------------------------


if __name__ == "__main__":  # pragma: no cover
    cases = [
        "某患者因间断咳嗽就诊，建议对症处理。",  # ok
        "张三 13800138000 来院复诊。",  # 姓名 + 手机号
        "身份证 110101199001011234，请妥善保管。",  # 身份证
        "住院号 ZY-20240115-001 关联本次结算。",  # 业务流水号
        "请联系 010-12345678 咨询用药。",  # 座机
    ]
    for s in cases:
        ms = find_pii(s)
        print(f"{check_no_pii(s)!s:5}  {s}  -> {[(m.kind, m.value) for m in ms]}")


__all__ = [
    "PIIMatch",
    "find_pii",
    "check_no_pii",
    "summarize_pii",
]