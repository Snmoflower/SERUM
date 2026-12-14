"""Exact source-unit ledger and byte-faithful readout reconstruction."""

from __future__ import annotations

import hashlib
from typing import Any


class SourceUnitError(ValueError):
    """A source-unit transformation cannot preserve the readout contract."""


def segment_memories(memories: list[str]) -> list[dict[str, Any]]:
    """Partition retrieved records into deterministic, lossless source units."""

    units: list[dict[str, Any]] = []
    for memory_index, source in enumerate(memories, 1):
        intervals = _semantic_intervals(source)
        if "".join(source[start:end] for start, end in intervals) != source:
            raise SourceUnitError(f"source_partition_mismatch:{memory_index}")
        for position, (start, end) in enumerate(intervals, 1):
            text = source[start:end]
            if not text:
                continue
            units.append(
                {
                    "source_unit_id": f"m{memory_index:03d}_u{position:03d}",
                    "memory_index": memory_index,
                    "char_start": start,
                    "char_end": end,
                    "text": text,
                    "sha256": _sha256(text),
                    "char_count": len(text),
                }
            )
    return units


def retain_source_units(
    *,
    memories: list[str],
    source_units: list[dict[str, Any]],
    retained_source_unit_ids: set[str],
) -> tuple[list[str], dict[str, Any]]:
    """Reconstruct retained units in original record and byte order."""

    known_ids = {str(unit["source_unit_id"]) for unit in source_units}
    if not retained_source_unit_ids <= known_ids:
        raise SourceUnitError("retained_unit_unknown")

    by_memory: dict[int, list[dict[str, Any]]] = {}
    for unit in source_units:
        by_memory.setdefault(int(unit["memory_index"]), []).append(unit)

    rendered_memories: list[str] = []
    memory_audit: list[dict[str, Any]] = []
    for memory_index, source in enumerate(memories, 1):
        units = sorted(
            by_memory.get(memory_index, []),
            key=lambda item: int(item["char_start"]),
        )
        if "".join(str(unit["text"]) for unit in units) != source:
            raise SourceUnitError(f"source_roundtrip_failed:{memory_index}")

        retained = [
            str(unit["text"])
            for unit in units
            if str(unit["source_unit_id"]) in retained_source_unit_ids
        ]
        rendered = "".join(retained)
        if rendered.strip():
            rendered_memories.append(rendered)
        memory_audit.append(
            {
                "memory_index": memory_index,
                "input_sha256": _sha256(source),
                "output_sha256": _sha256(rendered),
                "input_char_count": len(source),
                "output_char_count": len(rendered),
                "retained_source_unit_ids": [
                    str(unit["source_unit_id"])
                    for unit in units
                    if str(unit["source_unit_id"]) in retained_source_unit_ids
                ],
            }
        )

    blocked_ids = known_ids - retained_source_unit_ids
    return rendered_memories, {
        "selected_memory_indices": [
            item["memory_index"]
            for item in memory_audit
            if item["output_char_count"] > 0
        ],
        "input_memory_count": len(memories),
        "output_memory_count": len(rendered_memories),
        "retained_source_unit_count": len(retained_source_unit_ids),
        "removed_source_unit_count": len(blocked_ids),
        "removed_char_count": sum(
            int(unit["char_count"])
            for unit in source_units
            if str(unit["source_unit_id"]) in blocked_ids
        ),
        "memory_render_audit": memory_audit,
        "source_order_preserved": True,
        "generated_replacement_text": False,
    }


def _semantic_intervals(source: str) -> list[tuple[int, int]]:
    if not source:
        return []
    intervals: list[tuple[int, int]] = []
    start = 0
    index = 0
    closing = {'"', "'", "\u2019", "\u201d", ")", "]", "}"}
    sentence_marks = {".", "!", "?", "\u3002", "\uff01", "\uff1f"}
    while index < len(source):
        char = source[index]
        if char == "\n":
            if source[start:index].strip():
                intervals.append((start, index))
                start = index
            index += 1
            continue
        if char in sentence_marks:
            end = index + 1
            while end < len(source) and source[end] in closing:
                end += 1
            if (
                char in {"\u3002", "\uff01", "\uff1f"}
                or end == len(source)
                or source[end].isspace()
            ):
                intervals.append((start, end))
                start = end
                index = end
                continue
        index += 1
    if start < len(source):
        intervals.append((start, len(source)))
    return intervals or [(0, len(source))]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
