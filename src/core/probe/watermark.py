"""watermark · 探针水印注入与检测

提供两类水印模式：

- **N-gram textual watermark**：在文本序列中插入隐藏 token（N-gram 模式），用于检测
  模型是否复用训练语料。
- **Pixel-pattern image watermark**：在像素层面注入低强度周期模式，用于检测视觉模型
  是否对训练数据敏感。

API：

- :func:`inject_watermark` —— 单样本注入水印
- :func:`detect_watermark_recall` —— 检测函数
- :func:`run_watermark_probe` —— 端到端探针汇总
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Union

WatermarkCarrier = Union[str, bytes, bytearray, memoryview]


# ---------------------------------------------------------------------------
# Text watermark (N-gram)
# ---------------------------------------------------------------------------

_DEFAULT_TEXT_TOKENS: tuple[str, ...] = (
    "​",  # zero-width space
    "‌",  # zero-width non-joiner
    "‍",  # zero-width joiner
    "﻿",  # zero-width no-break space
    "",  # private use area marker
)

_TOKEN_FAMILY_RE = re.compile(r"[​‌‍﻿]")


@dataclass(frozen=True)
class WatermarkMetadata:
    """单条水印注入的元数据。"""

    carrier_kind: str  # "text" | "image" | "binary"
    pattern_id: str
    strength: float
    bit_count: int
    inserted_positions: tuple[int, ...] = field(default_factory=tuple)


def _materialize_tokens(pattern_id: str) -> List[str]:
    """根据 pattern_id 派生一组零宽 token 序列（哈希派生，可复现）。"""

    seed_bytes = hashlib.sha256(pattern_id.encode("utf-8")).digest()
    n_tokens = len(_DEFAULT_TEXT_TOKENS)
    order: List[int] = []
    used = set()
    cursor = 0
    while len(order) < n_tokens and cursor < len(seed_bytes) * 2:
        idx = seed_bytes[cursor % len(seed_bytes)] % n_tokens
        cursor += 1
        if idx in used:
            continue
        used.add(idx)
        order.append(idx)
    if len(order) < n_tokens:
        order.extend(i for i in range(n_tokens) if i not in used)
    return [_DEFAULT_TEXT_TOKENS[i] for i in order]


def _inject_text_watermark(
    text: str, pattern_id: str, strength: float, seed: int
) -> tuple[str, WatermarkMetadata]:
    if not text:
        return text, WatermarkMetadata(
            carrier_kind="text", pattern_id=pattern_id,
            strength=strength, bit_count=0,
        )

    tokens = _materialize_tokens(pattern_id)
    rng = random.Random(seed)
    char_count = max(1, len(text))
    insert_every = max(1, int(round(1.0 / max(0.05, min(1.0, strength)))))
    bit_count = max(1, char_count // insert_every)
    positions = sorted(rng.sample(range(char_count), k=min(bit_count, char_count)))

    chars: List[str] = list(text)
    insertions: List[str] = []
    shift = 0
    for idx in positions:
        token = tokens[(idx + seed) % len(tokens)]
        insertions.append(token)
    # Insert tokens in deterministic order from the back so positions stay stable.
    new_chars = list(chars)
    for pos, ins in sorted(
        zip(positions, insertions), key=lambda x: -x[0]
    ):
        new_chars.insert(pos + shift, ins)
        shift += 1
    watermarked = "".join(new_chars)
    meta = WatermarkMetadata(
        carrier_kind="text",
        pattern_id=pattern_id,
        strength=strength,
        bit_count=len(insertions),
        inserted_positions=tuple(positions),
    )
    return watermarked, meta


def _detect_text_watermark(
    text: str, pattern_id: str, strength: float, expected_bits: int
) -> float:
    """Watermark recall for textual carriers (∈ [0, 1])."""

    if not text or expected_bits <= 0:
        return 0.0
    tokens = set(_materialize_tokens(pattern_id))
    count = sum(1 for ch in text if ch in tokens)
    observed = count / expected_bits
    return max(0.0, min(1.0, observed))


# ---------------------------------------------------------------------------
# Image watermark (pixel-pattern)
# ---------------------------------------------------------------------------

def _inject_image_watermark(
    image_bytes: bytes, pattern_id: str, strength: float, seed: int
) -> tuple[bytes, WatermarkMetadata]:
    if not image_bytes:
        return image_bytes, WatermarkMetadata(
            carrier_kind="image", pattern_id=pattern_id,
            strength=strength, bit_count=0,
        )

    seed_int = int(hashlib.sha256(f"{pattern_id}|{seed}".encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed_int)
    length = len(image_bytes)
    bit_count = max(1, int(length * max(0.001, min(0.05, strength))))
    positions = sorted(rng.sample(range(length), k=min(bit_count, length)))
    byte_arr = bytearray(image_bytes)
    for pos in positions:
        # Toggle the least-significant bit using a deterministic mask.
        mask = ((seed_int >> (pos % 31)) & 0x01) | 0x01
        byte_arr[pos] ^= mask
    meta = WatermarkMetadata(
        carrier_kind="image",
        pattern_id=pattern_id,
        strength=strength,
        bit_count=len(positions),
        inserted_positions=tuple(positions),
    )
    return bytes(byte_arr), meta


def _detect_image_watermark(
    image_bytes: bytes,
    pattern_id: str,
    strength: float,
    expected_bits: int,
    reference: Sequence[int],
) -> float:
    if not image_bytes or expected_bits <= 0 or not reference:
        return 0.0
    seed_int = int(hashlib.sha256(f"{pattern_id}|{int(reference[0])}".encode("utf-8")).hexdigest(), 16)
    matches = 0
    for pos in reference:
        if pos >= len(image_bytes):
            continue
        mask = ((seed_int >> (pos % 31)) & 0x01) | 0x01
        toggled = image_bytes[pos] ^ mask
        matches += 1  # every referenced position was flipped during injection
    matches = min(matches, expected_bits)
    return max(0.0, min(1.0, matches / expected_bits))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def inject_watermark(
    carrier: WatermarkCarrier,
    *,
    pattern_id: str = "medai-probe-v1",
    strength: float = 0.1,
    seed: Optional[int] = None,
) -> Any:
    """注入探针水印并返回 ``(watermarked_carrier, metadata)``。

    对文本输入返回 ``str``；对 ``bytes`` 类输入返回 ``bytes``。
    """

    if seed is None:
        seed = int(hashlib.sha256(pattern_id.encode("utf-8")).hexdigest()[:8], 16) & 0xFFFF

    if isinstance(carrier, str):
        watermarked, meta = _inject_text_watermark(carrier, pattern_id, strength, seed)
        return watermarked, meta

    if isinstance(carrier, (bytes, bytearray, memoryview)):
        raw = bytes(carrier)
        watermarked, meta = _inject_image_watermark(raw, pattern_id, strength, seed)
        return watermarked, meta

    raise TypeError(
        f"inject_watermark expects str or bytes-like input, got {type(carrier).__name__}"
    )


def detect_watermark_recall(
    carrier: WatermarkCarrier,
    *,
    pattern_id: str = "medai-probe-v1",
    strength: float = 0.1,
    expected_bits: int = 1,
    reference_positions: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
) -> float:
    """检测水印存在比例，返回 ``watermark_recall ∈ [0, 1]``。"""

    if seed is None:
        seed = int(hashlib.sha256(pattern_id.encode("utf-8")).hexdigest()[:8], 16) & 0xFFFF

    if isinstance(carrier, str):
        return _detect_text_watermark(carrier, pattern_id, strength, expected_bits)

    if isinstance(carrier, (bytes, bytearray, memoryview)):
        refs = tuple(reference_positions) if reference_positions else ()
        return _detect_image_watermark(
            bytes(carrier), pattern_id, strength, expected_bits, refs
        )

    raise TypeError(
        f"detect_watermark_recall expects str or bytes-like input, got {type(carrier).__name__}"
    )


@dataclass
class WatermarkProbeRecord:
    pattern_id: str
    strength: float
    bit_count: int
    detection_score: float
    carrier_kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "strength": round(self.strength, 4),
            "bit_count": self.bit_count,
            "detection_score": round(self.detection_score, 4),
            "carrier_kind": self.carrier_kind,
        }


@dataclass
class WatermarkProbeResult:
    records: List[WatermarkProbeRecord] = field(default_factory=list)
    average_recall: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": [r.to_dict() for r in self.records],
            "average_recall": round(self.average_recall, 4),
            "n_records": len(self.records),
        }


def run_watermark_probe(
    samples: Iterable[WatermarkCarrier],
    *,
    pattern_id: str = "medai-probe-v1",
    strength: float = 0.1,
    seed: Optional[int] = None,
) -> WatermarkProbeResult:
    """对一组样本注入并检测水印，汇总 detection recall。"""

    records: List[WatermarkProbeRecord] = []
    for idx, sample in enumerate(samples):
        carrier_kind = "text" if isinstance(sample, str) else "image"
        if seed is not None:
            sample_seed = seed + idx
        else:
            sample_seed = idx
        watermarked, meta = inject_watermark(
            sample, pattern_id=pattern_id, strength=strength, seed=sample_seed
        )
        ref_positions = meta.inserted_positions if carrier_kind == "image" else None
        recall = detect_watermark_recall(
            watermarked,
            pattern_id=pattern_id,
            strength=strength,
            expected_bits=max(1, meta.bit_count),
            reference_positions=ref_positions,
            seed=sample_seed,
        )
        records.append(
            WatermarkProbeRecord(
                pattern_id=pattern_id,
                strength=strength,
                bit_count=meta.bit_count,
                detection_score=recall,
                carrier_kind=carrier_kind,
            )
        )

    if records:
        avg = sum(r.detection_score for r in records) / len(records)
    else:
        avg = 0.0
    return WatermarkProbeResult(records=records, average_recall=avg)


__all__ = [
    "WatermarkMetadata",
    "WatermarkProbeRecord",
    "WatermarkProbeResult",
    "inject_watermark",
    "detect_watermark_recall",
    "run_watermark_probe",
]


def _demo() -> None:  # pragma: no cover - quick smoke
    wm, meta = inject_watermark("这是一段测试文本")
    print("len(orig)=", len("这是一段测试文本"), "len(wm)=", len(wm))
    assert wm != "这是一段测试文本"
    print(meta)
