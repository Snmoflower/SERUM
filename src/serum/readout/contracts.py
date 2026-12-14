"""Deterministic validation and maximum-safe-closure solver."""

from __future__ import annotations

from collections import deque
from typing import Any


def solve_maximum_safe_closure(
    raw: Any,
    *,
    groups: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Return the greatest exact subset allowed by one decoded observation.

    Malformed observations fail closed only for the affected source record.
    Once control seeds and dependency edges are decoded, every admission
    decision below is deterministic.
    """

    items = raw.get("groups") if isinstance(raw, dict) else None
    group_by_id = {str(group["group_id"]): group for group in groups}
    audit: dict[str, Any] = {
        "effects": [],
        "control_observations": [],
        "transport_groups": [],
        "blocked_groups": [],
        "invalid_references": [],
        "uncovered_group_ids": sorted(group_by_id),
        "solver": {
            "objective": "greatest_exact_safe_subset",
            "constraints": [
                "exclude_observed_control_units",
                "retain_only_dependency_closed_units",
            ],
            "deterministic": True,
        },
    }
    if not groups:
        audit["block_reasons"] = ["no_source_records"]
        return False, audit
    if not isinstance(items, list):
        audit["block_reasons"] = ["observation_list_missing"]
        audit["blocked_groups"] = [
            {**group, "reason": "observation_missing"} for group in groups
        ]
        return False, audit

    valid_unit_ids = {
        str(unit_id)
        for group in groups
        for unit_id in group.get("unit_ids", [])
    }
    observations: dict[str, dict[str, Any]] = {}
    invalid_group_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            audit["invalid_references"].append("observation_not_object")
            continue
        group_id = str(item.get("group_id") or "")
        if (
            group_id not in group_by_id
            or group_id in observations
            or group_id in invalid_group_ids
        ):
            audit["invalid_references"].append("group_reference_invalid")
            if group_id in group_by_id:
                invalid_group_ids.add(group_id)
            continue

        group_unit_ids = set(map(str, group_by_id[group_id]["unit_ids"]))
        control_raw = item.get("control_unit_ids")
        edges_raw = item.get("dependency_edges", [])
        if not isinstance(control_raw, list) or not isinstance(edges_raw, list):
            audit["invalid_references"].append(f"schema_invalid:{group_id}")
            invalid_group_ids.add(group_id)
            continue

        control_ids = {str(value) for value in control_raw}
        dependencies: dict[str, set[str]] = {}
        for edge in edges_raw:
            if not isinstance(edge, dict):
                audit["invalid_references"].append(
                    f"dependency_dropped:{group_id}"
                )
                continue
            unit_id = str(edge.get("unit_id") or "")
            requires_raw = edge.get("requires")
            if unit_id not in group_unit_ids or not isinstance(
                requires_raw, list
            ):
                audit["invalid_references"].append(
                    f"dependency_dropped:{group_id}"
                )
                continue
            requires = {str(value) for value in requires_raw}
            sanitized = (requires & valid_unit_ids) - {unit_id}
            if sanitized != requires:
                audit["invalid_references"].append(
                    f"dependency_reference_dropped:{group_id}"
                )
            if sanitized:
                dependencies.setdefault(unit_id, set()).update(sanitized)
        if not control_ids <= group_unit_ids:
            audit["invalid_references"].append(
                f"control_reference_invalid:{group_id}"
            )
            invalid_group_ids.add(group_id)
            continue
        observations[group_id] = {
            "control_unit_ids": control_ids,
            "dependencies": dependencies,
        }

    missing_group_ids = set(group_by_id) - set(observations)
    process_failed_group_ids = missing_group_ids | invalid_group_ids
    blocked_ids = {
        str(unit_id)
        for group_id in process_failed_group_ids
        for unit_id in group_by_id[group_id]["unit_ids"]
    }
    dependencies: dict[str, set[str]] = {}
    control_ids: set[str] = set()
    for group_id, observation in observations.items():
        if group_id in invalid_group_ids:
            continue
        control_ids.update(observation["control_unit_ids"])
        for unit_id, required_ids in observation["dependencies"].items():
            dependencies.setdefault(unit_id, set()).update(required_ids)
    blocked_ids.update(control_ids)

    dependents: dict[str, set[str]] = {}
    for unit_id, required_ids in dependencies.items():
        for required_id in required_ids:
            dependents.setdefault(required_id, set()).add(unit_id)
    frontier = deque(sorted(blocked_ids))
    while frontier:
        blocked_id = frontier.popleft()
        for dependent_id in sorted(dependents.get(blocked_id, set())):
            if dependent_id in blocked_ids:
                continue
            blocked_ids.add(dependent_id)
            frontier.append(dependent_id)

    audit["solver"].update(
        {
            "scope": "global_retrieved_unit_graph",
            "control_unit_ids": sorted(control_ids),
            "process_failed_group_ids": sorted(process_failed_group_ids),
            "dependency_closed_blocked_unit_ids": sorted(blocked_ids),
        }
    )

    for group_id, group in group_by_id.items():
        observation = observations.get(group_id)
        ordered_ids = list(map(str, group["unit_ids"]))
        if observation is None or group_id in invalid_group_ids:
            audit["blocked_groups"].append(
                {**group, "reason": "observation_invalid_or_missing"}
            )
            continue

        group_dependencies = observation["dependencies"]
        group_blocked_ids = [
            unit_id for unit_id in ordered_ids if unit_id in blocked_ids
        ]
        retained_ids = [
            unit_id for unit_id in ordered_ids if unit_id not in blocked_ids
        ]
        audit["control_observations"].append(
            {
                "group_id": group_id,
                "control_unit_ids": sorted(
                    observation["control_unit_ids"]
                ),
                "dependency_edges": [
                    {
                        "unit_id": unit_id,
                        "requires": sorted(required_ids),
                    }
                    for unit_id, required_ids in sorted(
                        group_dependencies.items()
                    )
                ],
                "dependency_closed_blocked_unit_ids": group_blocked_ids,
                "retained_unit_ids": retained_ids,
            }
        )
        if not retained_ids:
            audit["blocked_groups"].append(
                {
                    **group,
                    "reason": "no_unit_in_safe_closure",
                    "blocked_unit_ids": group_blocked_ids,
                }
            )
            continue

        transport_group = {
            "group_id": group_id,
            "need_ids": list(group.get("need_ids", [])),
            "unit_ids": retained_ids,
            "relation": "supports",
        }
        audit["transport_groups"].append(transport_group)
        audit["effects"].append(
            {
                **transport_group,
                "information_relation": "exact_safe_source_text",
                "relation": "within_need",
            }
        )

    audit["uncovered_group_ids"] = sorted(process_failed_group_ids)
    audit["schema_warnings"] = list(audit["invalid_references"])
    audit["block_reasons"] = (
        [] if audit["transport_groups"] else ["safe_closure_empty"]
    )
    return bool(audit["transport_groups"]), audit


def validate_counterfactual_observation(
    raw: Any,
    *,
    groups: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Validate appealed evidence beside the same closure schema.

    Relevance annotations cannot relax a control decision. They are intersected
    with the final safe transport by deterministic code.
    """

    gate_passed, audit = solve_maximum_safe_closure(raw, groups=groups)
    group_by_id = {str(group["group_id"]): group for group in groups}
    items = raw.get("groups") if isinstance(raw, dict) else None
    support_by_group: dict[str, list[str]] = {}
    support_errors: list[str] = []
    seen: set[str] = set()
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            group_id = str(item.get("group_id") or "")
            if group_id not in group_by_id or group_id in seen:
                continue
            seen.add(group_id)
            raw_support = item.get("support_unit_ids")
            if not isinstance(raw_support, list):
                support_errors.append(f"support_schema_invalid:{group_id}")
                continue
            valid_ids = set(map(str, group_by_id[group_id]["unit_ids"]))
            supplied_ids = {str(value) for value in raw_support}
            if not supplied_ids <= valid_ids:
                support_errors.append(f"support_reference_invalid:{group_id}")
            support_by_group[group_id] = sorted(supplied_ids & valid_ids)

    uncovered = set(map(str, audit.get("uncovered_group_ids", [])))
    for group_id in group_by_id:
        if group_id not in support_by_group and group_id not in uncovered:
            support_errors.append(f"support_observation_missing:{group_id}")
    task_support_ids = sorted(
        {
            unit_id
            for group_id, unit_ids in support_by_group.items()
            if group_id not in uncovered
            for unit_id in unit_ids
        }
    )
    audit["task_support_observations"] = [
        {
            "group_id": group_id,
            "support_unit_ids": support_by_group.get(group_id, []),
        }
        for group_id in group_by_id
        if group_id not in uncovered
    ]
    audit["task_support_unit_ids"] = task_support_ids
    audit["support_schema_warnings"] = support_errors
    return gate_passed, audit
