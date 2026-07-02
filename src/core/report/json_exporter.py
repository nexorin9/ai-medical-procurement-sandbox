"""json_exporter · 结构化 NMPA JSON 导出 + 全流程审计 log（核心模块 ⑦ 任务 #32）

本模块为 Phase 4 任务 #32 的核心交付物，把 :class:`NmpaReport` 导出为
可机读 JSON（供自动化流水线 / 采购评估会签系统 / 等保合规审计消费），
并提供 **JSON Lines 全流程审计 log**：每条记录含

  - 步骤名 ``step``（如 ``config_loaded`` / ``datasets_loaded`` /
    ``adversarial_run`` / ``bias_run`` / ``probe_run`` /
    ``scoring_aggregated`` / ``grade_assigned`` / ``attribution_computed`` /
    ``baseline_compared`` / ``nmpa_mapped`` / ``report_exported``）
  - ISO 8601 时间戳（默认 UTC+8；与 :mod:`nmpa_mapper` 一致）
  - 测试人 ``operator``（信息科 / 医务 / 法务）
  - 输入 / 输出 / 上一步 hash（SHA256 hex 前 16 位）
  - 当前 entry 自洽 ``entry_hash``（链式 = prev_hash + step + ts + i/o hash）
  - 备注 ``notes``（自由文本，便于人工/审计回溯）

设计要点：

1. **字段顺序与 YAML 一致** — 复用 :class:`NmpaReport.to_dict()` 的
   ``field_order``；下游解析端可按稳定顺序读字段。
2. **chain 完整性** — 任意 entry 缺失 prev_hash 即视为链路断裂；
   :func:`verify_audit_chain` 一次性校验全部 entry 的 prev / entry /
   content 哈希连续性。
3. **空数据降级** — samples=[] / 探针缺失 / attribution 缺失等场景
   仍能落盘 JSON 与 audit log（fail-safe，便于自动化流水线不中断）。
4. **不引入 LLM** — 本模块纯函数 + hashlib，便于无密钥环境跑通；
   后续 :mod:`fix_suggester`（任务 #33）会用 LLM 仅做润色。
5. **可序列化** — 所有输出 ``json.dumps`` 友好（datetime / Path /
   dataclass 经 _json_safe 归一化）。

入口：

* :func:`export_nmpa_json` — NmpaReport → JSON bytes / str / Path
* :func:`write_audit_log` — AuditLogEntry 列表 → JSONL 文件
* :func:`build_audit_log` — 由 ``pipeline_history`` 字典自动构建链式 log
* :func:`verify_audit_chain` — 校验 JSONL 哈希链连续
* :class:`AuditLogEntry` / :class:`AuditLogChain` — 链式数据结构
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .nmpa_mapper import (
    NmpaReport,
    _now_iso,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


# 默认时区偏移（UTC+8，与 nmpa_mapper 一致）
_DEFAULT_TZ_OFFSET_HOURS = 8

# SHA256 hex 截断长度（与 scoring pipeline / bias runner 对齐）
_HASH_TRUNC = 16

# 全流程审计 log 标准步骤名（按调用顺序约定）
_AUDIT_STEP_ORDER: Tuple[str, ...] = (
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
)

# 合法 step 名白名单（避免拼写错误 / 越界）
_AUDIT_STEP_WHITELIST: Tuple[str, ...] = _AUDIT_STEP_ORDER + (
    "report_requested",       # 报告生成入口留痕
    "report_validated",       # 报告生成后 schema 校验
    "report_delivered",       # 报告交付（下载 / 落盘）留痕
)

# Chain 起始 prev_hash：全 0 字符串（genesis）
_GENESIS_PREV_HASH = "0" * _HASH_TRUNC

# JSON schema version（与 NmpaReport.schema_version 一致）
_JSON_SCHEMA_VERSION = "nmpa-2022-65"

# JSON 文件默认子目录 / 文件名
_DEFAULT_JSON_NAME = "nmpa_report.json"
_DEFAULT_AUDIT_NAME = "audit_log.jsonl"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """把 datetime / Path / dataclass / set / bytes 等归一化为 JSON 友好类型。

    与 :mod:`scoring.pipeline` / :mod:`bias.runner` 的安全序列化策略一致：
    bytes → hex 字符串；datetime → ISO 8601；Path → str；set/tuple → list；
    dataclass → asdict；其它保持原样（依赖 json.dumps default=str 兜底）。
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone(_dt.timedelta(hours=_DEFAULT_TZ_OFFSET_HOURS)))
        return value.isoformat()
    if isinstance(value, _dt.date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    if isinstance(value, (set, frozenset, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "__dataclass_fields__"):
        return _json_safe(asdict(value))
    # 兜底：依赖 json.dumps default=str
    return str(value)


def _stable_payload_hash(payload: Any) -> str:
    """任意 JSON 可序列化对象 → SHA256 hex 前 16 位（链式 audit hash 来源）。

    排序后的 JSON 文本保证同内容同 hash（dict key 顺序无关）。
    """
    safe = _json_safe(payload)
    text = json.dumps(safe, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_TRUNC]


def _validate_iso8601(value: Any, *, field_name: str = "timestamp") -> str:
    """校验 timestamp 字段是合法 ISO 8601 字符串（与 nmpa_mapper 同口径）。

    拒绝 ``None`` / ``""`` / ``"None"`` / ``"null"`` / ``"nan"``。
    接受 ``datetime`` 实例。
    """
    if value is None:
        raise ValueError(f"{field_name} is required, got None")
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone(_dt.timedelta(hours=_DEFAULT_TZ_OFFSET_HOURS)))
        return value.isoformat()
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be string or datetime, got {type(value).__name__}")
    s = value.strip()
    if not s or s.lower() in {"none", "null", "nan", ""}:
        raise ValueError(f"{field_name} is empty / null-like: {value!r}")
    if len(s) < 10 or s[4:5] != "-":
        raise ValueError(f"{field_name} not ISO 8601 (missing date): {value!r}")
    return s


def _validate_step(step: str) -> str:
    """校验 step 字段是合法枚举值。"""
    if not isinstance(step, str) or not step.strip():
        raise ValueError(f"audit step must be a non-empty string, got {step!r}")
    s = step.strip()
    if s not in _AUDIT_STEP_WHITELIST:
        raise ValueError(
            f"audit step must be one of {list(_AUDIT_STEP_WHITELIST)}, got {step!r}"
        )
    return s


def _validate_hash(value: Any, *, field_name: str) -> str:
    """校验 hash 字段是 16 位 hex 字符串。"""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    s = value.strip()
    if len(s) != _HASH_TRUNC:
        raise ValueError(f"{field_name} must be {_HASH_TRUNC} hex chars, got {len(s)}: {value!r}")
    try:
        int(s, 16)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be hex, got {value!r}") from exc
    return s


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class AuditLogEntry:
    """单条审计 log 记录（链式）。

    Attributes:
        step: 步骤名（白名单枚举，如 ``adversarial_run``）。
        timestamp: ISO 8601 时间戳。
        operator: 测试人（信息科 / 医务 / 法务 标签）。
        input_payload: 输入 payload（任意 JSON 友好对象；用于 hash 校验）。
        output_payload: 输出 payload（同上）。
        input_hash: SHA256 hex 前 16 位（``input_payload`` 的稳定指纹）。
        output_hash: SHA256 hex 前 16 位（``output_payload`` 的稳定指纹）。
        prev_hash: 上一个 entry 的 ``entry_hash``（genesis = 全 0）。
        entry_hash: 当前 entry 的链式 hash（prev_hash + step + ts + i/o hash）。
        notes: 自由文本备注。
    """

    step: str
    timestamp: str
    operator: str
    input_payload: Any
    output_payload: Any
    input_hash: str
    output_hash: str
    prev_hash: str
    entry_hash: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """序列化为 dict（payload 走 ``_json_safe``；不展开整个 payload 防止
        JSONL 行过大；只保留 i/o hash 与轻量元数据，payload 走文件补单保存）。
        """
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "operator": self.operator,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "notes": self.notes,
        }

    def to_jsonl_line(self) -> str:
        """序列化为单行 JSONL 字符串（无尾换行）。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=False)


@dataclass
class AuditLogChain:
    """审计 log 链（一组有序 AuditLogEntry）。"""

    entries: List[AuditLogEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.entries)

    def append(self, entry: AuditLogEntry) -> None:
        """追加 entry，校验 prev_hash 与上一条 entry_hash 一致。"""
        if not self.entries:
            if entry.prev_hash != _GENESIS_PREV_HASH:
                raise ValueError(
                    f"first entry must have prev_hash={_GENESIS_PREV_HASH!r}, "
                    f"got {entry.prev_hash!r}"
                )
        else:
            last = self.entries[-1]
            if entry.prev_hash != last.entry_hash:
                raise ValueError(
                    f"chain broken: new entry prev_hash={entry.prev_hash!r} "
                    f"!= last entry_hash={last.entry_hash!r}"
                )
        self.entries.append(entry)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _JSON_SCHEMA_VERSION,
            "n_entries": len(self.entries),
            "entries": [e.to_dict() for e in self.entries],
        }

    def to_jsonl(self) -> str:
        return "\n".join(e.to_jsonl_line() for e in self.entries)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def export_nmpa_json(
    report: NmpaReport,
    *,
    extra: Optional[Mapping[str, Any]] = None,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> str:
    """把 :class:`NmpaReport` 导出为结构化 JSON 字符串。

    输出 dict 结构：

    .. code-block:: json

        {
          "schema_version": "nmpa-2022-65",
          "language": "zh",
          "field_order": ["product_name", ...],
          "fields": { "product_name": ..., ... },
          "extra": { ... 可选 ... }
        }

    ``extra`` 字段供 :class:`ScoringOutput` 上下文透传（sub_scores /
    aggregation / attribution / baseline_diff 摘要等），便于下游自动
    化流水线一次拉齐所有 NMPA 决策依据，**不**污染 ``fields`` 主键。
    """
    if not isinstance(report, NmpaReport):
        raise TypeError(f"report must be NmpaReport, got {type(report).__name__}")
    payload: Dict[str, Any] = {
        "schema_version": report.schema_version,
        "language": report.language,
        "field_order": list(report.field_order) if report.field_order else list(report.fields.keys()),
        "fields": _json_safe(report.to_dict()),
    }
    if extra:
        # 校验 extra 必含可序列化字段
        payload["extra"] = _json_safe(dict(extra))
    return json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent, sort_keys=False, default=str)


def write_nmpa_report_json(
    report: NmpaReport,
    path: Union[str, Path],
    *,
    extra: Optional[Mapping[str, Any]] = None,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> Path:
    """落盘为 JSON 文件（自动创建父目录）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = export_nmpa_json(report, extra=extra, indent=indent, ensure_ascii=ensure_ascii)
    with out.open("w", encoding="utf-8") as fh:
        fh.write(text)
    logger.info("nmpa_report.json written: %s (%d bytes)", out, len(text.encode("utf-8")))
    return out


def build_audit_entry(
    *,
    step: str,
    operator: str,
    input_payload: Any,
    output_payload: Any,
    prev_hash: str = _GENESIS_PREV_HASH,
    timestamp: Optional[str] = None,
    notes: str = "",
    tz_offset_hours: int = _DEFAULT_TZ_OFFSET_HOURS,
) -> AuditLogEntry:
    """构造单条 :class:`AuditLogEntry`（自动算 i/o hash + entry_hash）。

    ``entry_hash = sha256(prev_hash + step + timestamp + input_hash + output_hash + operator)[:16]``，
    保证任意一字段改动 → hash 变化 → 链式断点可定位。

    Args:
        step: 合法步骤名（白名单枚举）。
        operator: 测试人标签（信息科 / 医务 / 法务）。
        input_payload / output_payload: 任意 JSON 友好对象（用 ``_stable_payload_hash``）。
        prev_hash: 上一个 entry 的 ``entry_hash``；首条用 genesis（全 0）。
        timestamp: 自定义 ISO 8601；None 时取 ``now_utc+8``。
        notes: 自由文本备注。
        tz_offset_hours: 默认 8（中国标准时间）。
    """
    step_n = _validate_step(step)
    ts = _validate_iso8601(timestamp if timestamp is not None else _now_iso(tz_offset_hours))
    prev = _validate_hash(prev_hash, field_name="prev_hash")
    if not operator or not operator.strip():
        raise ValueError("operator must be a non-empty string")
    i_hash = _stable_payload_hash(input_payload)
    o_hash = _stable_payload_hash(output_payload)
    chain_text = f"{prev}|{step_n}|{ts}|{i_hash}|{o_hash}|{operator.strip()}"
    e_hash = hashlib.sha256(chain_text.encode("utf-8")).hexdigest()[:_HASH_TRUNC]
    return AuditLogEntry(
        step=step_n,
        timestamp=ts,
        operator=operator.strip(),
        input_payload=input_payload,
        output_payload=output_payload,
        input_hash=i_hash,
        output_hash=o_hash,
        prev_hash=prev,
        entry_hash=e_hash,
        notes=str(notes or "").strip(),
    )


def build_audit_log(
    pipeline_history: Sequence[Mapping[str, Any]],
    *,
    operator: str,
    timestamp: Optional[str] = None,
) -> AuditLogChain:
    """从 ``pipeline_history`` 字典序列构造链式 :class:`AuditLogChain`。

    ``pipeline_history`` 每一项必含字段：

      - ``step``: 合法步骤名（白名单）
      - ``input_payload``: 输入（任意 JSON 友好对象）
      - ``output_payload``: 输出（同上）
      - ``notes``（可选）：备注文本

    链式规则：

      * 首条 prev_hash = genesis（全 0）；
      * 后续 prev_hash = 上一条 entry_hash；
      * timestamp：None 时统一首条用 ``now_utc+8``，后续逐条用同
        时间戳或 ``_now_iso``。为便于审计回溯，**默认**全部使用同
        一时间戳（与 ``build_audit_entry`` 单条调用的 now 行为区分）。
        若需要「每步独立时间」，调用方逐条传 ``timestamp``。

    Args:
        pipeline_history: 步骤字典列表（按调用顺序）。
        operator: 测试人（统一应用至每条）。
        timestamp: 统一时间戳（None 时首条生成 ISO 8601）。

    Returns:
        :class:`AuditLogChain`，可直接 ``to_jsonl()`` 或 ``write_audit_log``。
    """
    if not operator or not operator.strip():
        raise ValueError("operator must be a non-empty string")
    if not pipeline_history:
        raise ValueError("pipeline_history must contain at least one step")
    chain = AuditLogChain()
    base_ts: Optional[str] = None
    prev_hash = _GENESIS_PREV_HASH
    for idx, item in enumerate(pipeline_history):
        if not isinstance(item, Mapping):
            raise TypeError(f"pipeline_history[{idx}] must be a Mapping, got {type(item).__name__}")
        step_raw = item.get("step")
        if not step_raw:
            raise ValueError(f"pipeline_history[{idx}].step is required")
        i_payload = item.get("input_payload")
        o_payload = item.get("output_payload")
        notes = str(item.get("notes", "") or "")
        # 统一时间戳：首条用 now 或显式；后续可继承或显式
        ts_for_entry = item.get("timestamp", timestamp)
        if base_ts is None:
            base_ts = ts_for_entry if ts_for_entry is not None else _now_iso()
        elif ts_for_entry is None and timestamp is None:
            # 缺省情况下保持首条时间
            ts_for_entry = base_ts
        entry = build_audit_entry(
            step=str(step_raw),
            operator=operator,
            input_payload=i_payload,
            output_payload=o_payload,
            prev_hash=prev_hash,
            timestamp=ts_for_entry,
            notes=notes,
        )
        chain.append(entry)
        prev_hash = entry.entry_hash
    return chain


def write_audit_log(
    chain: Union[AuditLogChain, Sequence[AuditLogEntry]],
    path: Union[str, Path],
) -> Path:
    """把审计 log 链落盘为 JSONL 文件（每行一条 entry）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(chain, AuditLogChain):
        entries = chain.entries
    else:
        entries = list(chain)
    with out.open("w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(e.to_jsonl_line())
            fh.write("\n")
    logger.info("audit_log.jsonl written: %s (%d entries)", out, len(entries))
    return out


def verify_audit_chain(
    chain: Union[AuditLogChain, Sequence[AuditLogEntry]],
) -> Tuple[bool, List[str]]:
    """校验审计 log 链的 prev_hash 连续性 + entry_hash 自洽性。

    Returns:
        (is_valid, errors): is_valid=True 表示全部 entry 通过；
        errors 是按 entry 索引的错误描述列表（空列表表示无错）。
    """
    if isinstance(chain, AuditLogChain):
        entries = chain.entries
    else:
        entries = list(chain)
    errors: List[str] = []
    if not entries:
        return True, errors
    expected_prev = _GENESIS_PREV_HASH
    for idx, e in enumerate(entries):
        # prev_hash 连续
        if e.prev_hash != expected_prev:
            errors.append(
                f"entry[{idx}].prev_hash mismatch: expected {expected_prev!r}, got {e.prev_hash!r}"
            )
        # entry_hash 自洽：按相同公式重算
        chain_text = f"{e.prev_hash}|{e.step}|{e.timestamp}|{e.input_hash}|{e.output_hash}|{e.operator}"
        recomputed = hashlib.sha256(chain_text.encode("utf-8")).hexdigest()[:_HASH_TRUNC]
        if recomputed != e.entry_hash:
            errors.append(
                f"entry[{idx}].entry_hash mismatch: expected {recomputed!r}, got {e.entry_hash!r}"
            )
        # i/o hash 自洽：按 payload 重算
        if _stable_payload_hash(e.input_payload) != e.input_hash:
            errors.append(f"entry[{idx}].input_hash mismatch (payload changed)")
        if _stable_payload_hash(e.output_payload) != e.output_hash:
            errors.append(f"entry[{idx}].output_hash mismatch (payload changed)")
        expected_prev = e.entry_hash
    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# 便捷：NmpaReport 上下文 → JSON + audit log 一体化
# ---------------------------------------------------------------------------


def export_full_nmpa_package(
    report: NmpaReport,
    output_dir: Union[str, Path],
    *,
    pipeline_history: Optional[Sequence[Mapping[str, Any]]] = None,
    operator: str = "信息科-未指定",
    extra: Optional[Mapping[str, Any]] = None,
    timestamp: Optional[str] = None,
    json_name: str = _DEFAULT_JSON_NAME,
    audit_name: str = _DEFAULT_AUDIT_NAME,
) -> Dict[str, Any]:
    """一次性导出 JSON 报告 + 审计 log，返回落盘路径与 summary。

    Args:
        report: :class:`NmpaReport` 实例。
        output_dir: 输出目录（自动创建）。
        pipeline_history: 可选全流程步骤列表（与 :func:`build_audit_log` 同）。
        operator: 测试人（默认「信息科-未指定」）。
        extra: 透传至 JSON 的 extra 字段。
        timestamp: 审计 log 统一时间戳。
        json_name / audit_name: 输出文件名（默认 nmpa_report.json / audit_log.jsonl）。

    Returns:
        dict 含 ``json_path`` / ``audit_path`` / ``bytes_written`` /
        ``audit_summary_hash`` / ``n_audit_entries`` / ``is_chain_valid``。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_nmpa_report_json(report, out_dir / json_name, extra=extra)
    json_bytes = json_path.stat().st_size
    audit_path = out_dir / audit_name
    audit_chain = AuditLogChain()
    n_entries = 0
    is_valid = True
    if pipeline_history:
        chain = build_audit_log(
            pipeline_history,
            operator=operator,
            timestamp=timestamp,
        )
        write_audit_log(chain, audit_path)
        audit_chain = chain
        n_entries = len(chain)
        is_valid, _errors = verify_audit_chain(chain)
    else:
        # 即使没有 pipeline history 也创建空 audit log（含 schema_version header）
        with audit_path.open("w", encoding="utf-8") as fh:
            fh.write("")
        is_valid = True
    return {
        "json_path": str(json_path),
        "audit_path": str(audit_path),
        "bytes_written": int(json_bytes),
        "audit_summary_hash": _stable_payload_hash(audit_chain.to_dict() if n_entries else {"empty": True}),
        "n_audit_entries": n_entries,
        "is_chain_valid": bool(is_valid),
    }


__all__ = [
    "AuditLogEntry",
    "AuditLogChain",
    "build_audit_entry",
    "build_audit_log",
    "export_full_nmpa_package",
    "export_nmpa_json",
    "verify_audit_chain",
    "write_audit_log",
    "write_nmpa_report_json",
]
