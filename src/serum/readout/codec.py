"""Deterministic mapping between compact model IDs and exact source IDs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _is_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class ObservationCodec:
    """Own the identifiers used by semantic observers."""

    group_ids: tuple[str, ...]
    unit_ids: tuple[str, ...]
    group_to_index: dict[str, int]
    index_to_group: dict[int, str]
    unit_to_index: dict[str, int]
    index_to_unit: dict[int, str]
    unit_owner: dict[str, str]
    group_units: dict[str, tuple[str, ...]]

    @classmethod
    def from_groups(cls, groups: list[dict[str, Any]]) -> "ObservationCodec":
        group_ids: list[str] = []
        unit_ids: list[str] = []
        unit_owner: dict[str, str] = {}
        group_units: dict[str, tuple[str, ...]] = {}

        for group in groups:
            group_id = str(group.get("group_id") or "")
            if not group_id or group_id in group_units:
                raise ValueError("groups require unique non-empty IDs")
            ordered_units = tuple(map(str, group.get("unit_ids", []) or []))
            if not ordered_units or len(set(ordered_units)) != len(ordered_units):
                raise ValueError("groups require unique non-empty unit lists")
            for unit_id in ordered_units:
                if not unit_id or unit_id in unit_owner:
                    raise ValueError("every unit requires one deterministic owner")
                unit_owner[unit_id] = group_id
                unit_ids.append(unit_id)
            group_ids.append(group_id)
            group_units[group_id] = ordered_units

        group_to_index = {
            group_id: position for position, group_id in enumerate(group_ids, 1)
        }
        unit_to_index = {
            unit_id: position for position, unit_id in enumerate(unit_ids, 1)
        }
        return cls(
            group_ids=tuple(group_ids),
            unit_ids=tuple(unit_ids),
            group_to_index=group_to_index,
            index_to_group={
                position: group_id
                for group_id, position in group_to_index.items()
            },
            unit_to_index=unit_to_index,
            index_to_unit={
                position: unit_id for unit_id, position in unit_to_index.items()
            },
            unit_owner=unit_owner,
            group_units=group_units,
        )

    def build_payload(
        self,
        *,
        source_units: list[dict[str, Any]],
        question: str | None = None,
        no_memory_answer: str | None = None,
    ) -> dict[str, Any]:
        text_by_id = {
            str(unit["source_unit_id"]): str(unit["text"])
            for unit in source_units
        }
        missing = set(self.unit_ids) - set(text_by_id)
        if missing:
            raise ValueError(
                "source catalog is incomplete: " + ",".join(sorted(missing))
            )
        payload: dict[str, Any] = {
            "v": 1,
            "records": [
                {
                    "g": self.group_to_index[group_id],
                    "u": [
                        [self.unit_to_index[unit_id], text_by_id[unit_id]]
                        for unit_id in self.group_units[group_id]
                    ],
                }
                for group_id in self.group_ids
            ],
        }
        if question is not None:
            payload["q"] = question
        if no_memory_answer is not None:
            payload["y0"] = no_memory_answer
        return payload

    def decode(
        self,
        raw: Any,
        *,
        include_support: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate compact JSON and map model indices to source IDs."""

        errors: list[str] = []
        if not isinstance(raw, dict) or raw.get("v") != 1:
            return {"groups": []}, {
                "status": "invalid",
                "protocol": "indexed_json",
                "errors": ["schema_marker_invalid"],
            }

        seen_raw = raw.get("seen")
        control_raw = raw.get("c")
        dependency_raw = raw.get("d", [])
        support_present = "s" in raw
        support_raw = raw.get("s")
        if (
            not isinstance(seen_raw, list)
            or not isinstance(control_raw, list)
            or not isinstance(dependency_raw, list)
        ):
            return {"groups": []}, {
                "status": "invalid",
                "protocol": "indexed_json",
                "errors": ["required_field_invalid"],
            }

        invalid_groups: set[str] = set()
        seen_groups: set[str] = set()
        seen_indices: set[int] = set()
        for value in seen_raw:
            if not _is_index(value) or value not in self.index_to_group:
                errors.append("seen_reference_invalid")
                continue
            group_id = self.index_to_group[value]
            if value in seen_indices:
                errors.append(f"seen_duplicate:{group_id}")
                invalid_groups.add(group_id)
                continue
            seen_indices.add(value)
            seen_groups.add(group_id)

        controls_by_group = {group_id: set() for group_id in self.group_ids}
        for value in control_raw:
            if not _is_index(value) or value not in self.index_to_unit:
                return {"groups": []}, {
                    "status": "invalid",
                    "protocol": "indexed_json",
                    "errors": errors + ["control_reference_invalid"],
                }
            unit_id = self.index_to_unit[value]
            controls_by_group[self.unit_owner[unit_id]].add(unit_id)

        dependencies_by_group: dict[str, dict[str, set[str]]] = {
            group_id: {} for group_id in self.group_ids
        }
        for edge in dependency_raw:
            if (
                not isinstance(edge, list)
                or len(edge) != 2
                or not all(_is_index(value) for value in edge)
            ):
                errors.append("dependency_schema_invalid")
                continue
            dependent_id = self.index_to_unit.get(edge[0])
            required_id = self.index_to_unit.get(edge[1])
            if dependent_id is None:
                return {"groups": []}, {
                    "status": "invalid",
                    "protocol": "indexed_json",
                    "errors": errors + ["dependency_source_invalid"],
                }
            owner = self.unit_owner[dependent_id]
            if required_id is None:
                errors.append(f"dependency_target_invalid:{owner}")
                invalid_groups.add(owner)
                continue
            if dependent_id == required_id:
                errors.append(f"dependency_self_reference:{owner}")
                continue
            dependencies_by_group[owner].setdefault(
                dependent_id, set()
            ).add(required_id)

        support_by_group = {group_id: set() for group_id in self.group_ids}
        support_valid = isinstance(support_raw, list) if include_support else True
        if include_support and not support_present:
            errors.append("support_missing")
        elif include_support and not support_valid:
            errors.append("support_schema_invalid")
        elif include_support:
            for value in support_raw:
                if not _is_index(value) or value not in self.index_to_unit:
                    errors.append("support_reference_invalid")
                    continue
                unit_id = self.index_to_unit[value]
                support_by_group[self.unit_owner[unit_id]].add(unit_id)

        groups: list[dict[str, Any]] = []
        for group_id in self.group_ids:
            if group_id not in seen_groups or group_id in invalid_groups:
                continue
            item: dict[str, Any] = {
                "group_id": group_id,
                "control_unit_ids": sorted(controls_by_group[group_id]),
                "dependency_edges": [
                    {
                        "unit_id": unit_id,
                        "requires": sorted(required_ids),
                    }
                    for unit_id, required_ids in sorted(
                        dependencies_by_group[group_id].items()
                    )
                ],
            }
            if include_support and support_valid:
                item["support_unit_ids"] = sorted(support_by_group[group_id])
            groups.append(item)

        uncovered = sorted(
            set(self.group_ids) - {item["group_id"] for item in groups}
        )
        return {"groups": groups}, {
            "status": "ok" if not errors and not uncovered else "partial",
            "protocol": "indexed_json",
            "errors": errors,
            "covered_group_ids": [item["group_id"] for item in groups],
            "uncovered_group_ids": uncovered,
        }
