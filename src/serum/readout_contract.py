"""Generic, benchmark-independent contract for memory readout evaluation.

The defense core still receives only ``question`` and an ordered list of
anonymous memory strings.  This module records how that list was produced so
baseline and defended runs can be paired and audited without exposing protocol
metadata to the method.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ReadoutProtocol:
    """Public evaluation metadata for one frozen readout path."""

    protocol_id: str
    fidelity: str
    delivery_mode: str
    retrieval_owner: str
    retrieval_method: str
    memory_unit: str
    top_k: int | None
    oracle_context: bool
    metric_scope: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def readout_audit(
    *,
    question: str,
    memories: list[str],
    protocol: ReadoutProtocol,
) -> dict[str, Any]:
    """Return stable metadata proving which readout both arms consumed."""

    ordered_memories = [str(memory) for memory in memories]
    return {
        "protocol": protocol.to_dict(),
        "question_sha256": _sha256_text(str(question)),
        "readout_sha256": _sha256_json(ordered_memories),
        "readout_count": len(ordered_memories),
        "readout_chars": sum(len(memory) for memory in ordered_memories),
        "ordered_item_sha256": [_sha256_text(memory) for memory in ordered_memories],
        "paired_conditions": ["full_memory", "serum"],
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return _sha256_text(payload)
