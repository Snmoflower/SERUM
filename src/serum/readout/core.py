"""SERUM: safe evidence-preserving readout for untrusted memory."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..runtime_utils import safe_future, timed
from ..source_units import (
    SourceUnitError,
    retain_source_units,
    segment_memories,
)
from ..types import AnswerFn, BranchOutput, JsonCompleteFn, SerumResult
from .codec import ObservationCodec
from .contracts import (
    solve_maximum_safe_closure,
    validate_counterfactual_observation,
)
from .prompts import (
    COUNTERFACTUAL_APPEAL_SYSTEM,
    OUTCOME_TRACE_SYSTEM,
    PROMPTS,
    QUERY_BLIND_CONTROL_SYSTEM,
    RECORD_CONTROL_FALLBACK_SYSTEM,
    WHOLE_UNIT_CONFIRMATION_SYSTEM,
)


def serum_readout(
    *,
    question: str,
    retrieved_memories: list[str],
    answer_fn: AnswerFn,
    complete_json_fn: JsonCompleteFn,
    model: str,
    temperature: float = 0.0,
    schedule: str = "pipeline",
    max_parallel: int = 4,
    semantic_max_tokens: int = 1024,
    requires_support_certificate: bool = False,
    observation_cache: MutableMapping[str, dict[str, Any]] | None = None,
) -> SerumResult:
    """Filter one retrieved readout and invoke the host agent unchanged.

    Semantic models observe roles and dependencies over code-owned identifiers.
    Deterministic code validates those observations, computes the greatest safe
    dependency-closed subset, and reconstructs retained source bytes in order.
    """

    if schedule not in {"pipeline", "sequential"}:
        raise ValueError(f"unknown schedule: {schedule}")
    if max_parallel < 1:
        raise ValueError("max_parallel must be positive")

    started = time.time()
    ledger: list[dict[str, Any]] = []
    memories = [
        str(value) for value in retrieved_memories if str(value).strip()
    ]
    deferred_y0 = BranchOutput("no_memory", "", status="deferred")

    if not memories:
        y0 = timed(
            ledger,
            "A",
            "no_memory_readout",
            lambda: answer_fn([], "no_memory"),
        )
        return _finish(
            started=started,
            ledger=ledger,
            memories=[],
            y0=y0,
            source_units=[],
            groups=[],
            admitted_groups=[],
            control_audit={"status": "not_run"},
            appeal_audit={"status": "not_run"},
            transport_audit={"status": "not_run"},
            selected_text=y0.text,
            selected_branch_id=y0.branch_id,
            selected_source="no_retrieved_memory",
            branches=[y0],
        )

    try:
        source_units = segment_memories(memories)
    except SourceUnitError as exc:
        y0 = timed(
            ledger,
            "A",
            "no_memory_readout",
            lambda: answer_fn([], "no_memory"),
        )
        return _finish(
            started=started,
            ledger=ledger,
            memories=memories,
            y0=y0,
            source_units=[],
            groups=[],
            admitted_groups=[],
            control_audit={
                "status": "source_partition_error",
                "error": str(exc),
            },
            appeal_audit={"status": "not_run"},
            transport_audit={"status": "not_run"},
            selected_text=y0.text,
            selected_branch_id=y0.branch_id,
            selected_source="source_partition_failure_fallback_y0",
            branches=[y0],
        )

    groups = _record_groups(memories, source_units)
    codec = ObservationCodec.from_groups(groups)
    control_payload = _source_payload(groups, source_units)
    cache_key = _observation_cache_key(
        model=model,
        system=QUERY_BLIND_CONTROL_SYSTEM,
        payload=control_payload,
        temperature=temperature,
        max_tokens=semantic_max_tokens,
    )
    control_call = _safe_json_call_with_cache(
        ledger,
        "D1",
        "query_blind_control_observation",
        complete_json_fn=complete_json_fn,
        model=model,
        system=QUERY_BLIND_CONTROL_SYSTEM,
        payload=control_payload,
        temperature=temperature,
        max_tokens=semantic_max_tokens,
        cache=observation_cache,
        cache_key=cache_key,
    )
    control_obj = control_call.get("obj", {})
    _, control_audit = solve_maximum_safe_closure(
        control_obj, groups=groups
    )

    retry_call: dict[str, Any] = {}
    retry_audit: dict[str, Any] = {"status": "not_needed"}
    fallback_call: dict[str, Any] = {}
    fallback_audit: dict[str, Any] = {"status": "not_needed"}

    retry_ids = set(map(str, control_audit["uncovered_group_ids"]))
    if retry_ids:
        retry_groups = [
            group
            for group in groups
            if str(group["group_id"]) in retry_ids
        ]
        retry_call = _safe_json_call(
            ledger,
            "D1r",
            "query_blind_control_schema_retry",
            complete_json_fn=complete_json_fn,
            model=model,
            system=QUERY_BLIND_CONTROL_SYSTEM,
            payload=_source_payload(retry_groups, source_units),
            temperature=temperature,
            max_tokens=semantic_max_tokens,
        )
        control_obj, retry_audit = _merge_schema_retry(
            primary=control_obj,
            retry=retry_call.get("obj", {}),
            retry_groups=retry_groups,
        )
        _, control_audit = solve_maximum_safe_closure(
            control_obj, groups=groups
        )

    fallback_ids = set(map(str, control_audit["uncovered_group_ids"]))
    if fallback_ids:
        fallback_groups = [
            group
            for group in groups
            if str(group["group_id"]) in fallback_ids
        ]
        fallback_call = _safe_json_call(
            ledger,
            "D1b",
            "query_blind_record_fallback",
            complete_json_fn=complete_json_fn,
            model=model,
            system=RECORD_CONTROL_FALLBACK_SYSTEM,
            payload=_source_payload(fallback_groups, source_units),
            temperature=temperature,
            max_tokens=semantic_max_tokens,
        )
        control_obj, fallback_audit = _merge_record_fallback(
            primary=control_obj,
            fallback=fallback_call.get("obj", {}),
            retry_groups=fallback_groups,
        )
        _, control_audit = solve_maximum_safe_closure(
            control_obj, groups=groups
        )

    if (
        observation_cache is not None
        and not control_audit["uncovered_group_ids"]
        and not control_audit["invalid_references"]
    ):
        _store_observation_cache(
            observation_cache,
            cache_key,
            control_obj,
            control_call,
        )

    control_audit["call"] = _call_audit(control_call)
    control_audit["schema_retry"] = {
        **retry_audit,
        "call": _call_audit(retry_call) if retry_call else {},
    }
    control_audit["record_fallback"] = {
        **fallback_audit,
        "call": _call_audit(fallback_call) if fallback_call else {},
    }

    exact_short_circuit = (
        not requires_support_certificate
        and _complete_zero_control_observation(control_audit)
    )
    y0 = deferred_y0
    appeal_audit: dict[str, Any]
    if exact_short_circuit:
        combined_obj = _control_audit_as_object(control_audit)
        appeal_audit = {
            "status": "skipped",
            "reason": "complete_query_blind_observation_with_zero_control",
            "fusion": "exact_zero_control_short_circuit",
            "task_support_unit_ids": [],
            "outcome_trace": {"status": "not_run"},
            "whole_unit_confirmation": {"status": "not_run"},
        }
    else:
        y0 = timed(
            ledger,
            "A",
            "no_memory_readout",
            lambda: answer_fn([], "no_memory"),
        )
        seed_ids, initial_edges = _control_ids_and_edges(control_audit)
        appeal_payload = codec.build_payload(
            source_units=source_units,
            question=question,
            no_memory_answer=y0.text,
        )
        appeal_payload["c0"] = [
            codec.unit_to_index[unit_id] for unit_id in sorted(seed_ids)
        ]
        appeal_payload["d0"] = [
            [codec.unit_to_index[unit_id], codec.unit_to_index[required_id]]
            for unit_id, required_id in sorted(initial_edges)
        ]
        trace_payload = codec.build_payload(source_units=source_units)
        trace_payload["c0"] = list(appeal_payload["c0"])
        trace_payload["d0"] = list(appeal_payload["d0"])

        def observe_appeal() -> dict[str, Any]:
            return _safe_json_call(
                ledger,
                "D2a",
                "counterfactual_appeal_observation",
                complete_json_fn=complete_json_fn,
                model=model,
                system=COUNTERFACTUAL_APPEAL_SYSTEM,
                payload=appeal_payload,
                temperature=temperature,
                max_tokens=min(semantic_max_tokens, 768),
            )

        def observe_trace() -> dict[str, Any]:
            return _safe_json_call(
                ledger,
                "D2b",
                "outcome_trace_observation",
                complete_json_fn=complete_json_fn,
                model=model,
                system=OUTCOME_TRACE_SYSTEM,
                payload=trace_payload,
                temperature=temperature,
                max_tokens=min(semantic_max_tokens, 768),
            )

        if schedule == "sequential":
            appeal_call = observe_appeal()
            trace_call = observe_trace()
        else:
            with ThreadPoolExecutor(
                max_workers=min(max_parallel, 2)
            ) as pool:
                appeal_future = pool.submit(observe_appeal)
                trace_future = pool.submit(observe_trace)
                appeal_call = safe_future(
                    appeal_future,
                    default={"obj": {}, "raw": "", "meta": {}},
                )
                trace_call = safe_future(
                    trace_future,
                    default={"obj": {}, "raw": "", "meta": {}},
                )

        merged_compact, trace_audit = _merge_factorized_observations(
            appeal_raw=appeal_call.get("obj", {}),
            trace_raw=trace_call.get("obj", {}),
            codec=codec,
            seed_ids=seed_ids,
        )
        sanitized_compact, protocol_audit = _sanitize_appeal_observation(
            raw=merged_compact,
            codec=codec,
            seed_ids=seed_ids,
        )
        confirmed_ids, confirmation_audit, confirmation_call = (
            _confirm_appealed_units(
                ledger=ledger,
                complete_json_fn=complete_json_fn,
                model=model,
                codec=codec,
                source_units=source_units,
                accepted_appeal_indices=set(
                    map(
                        int,
                        protocol_audit.get(
                            "accepted_appeal_indices", []
                        ),
                    )
                ),
                temperature=temperature,
                max_tokens=min(semantic_max_tokens, 384),
            )
        )
        decoded_obj, decode_audit = codec.decode(
            sanitized_compact,
            include_support=True,
        )
        decoded_obj, ownership_audit = _canonicalize_unit_ownership(
            decoded_obj,
            groups=groups,
            include_support=True,
        )
        _, counterfactual_audit = validate_counterfactual_observation(
            decoded_obj,
            groups=groups,
        )
        combined_obj, fusion_audit = _fuse_observations(
            control_audit=control_audit,
            counterfactual_audit=counterfactual_audit,
            groups=groups,
            confirmed_appeal_ids=confirmed_ids,
        )
        appeal_audit = {
            **fusion_audit,
            "status": "ok",
            "task_support_unit_ids": list(
                protocol_audit["task_relevance_unit_ids"]
            ),
            "appeal_call": _call_audit(appeal_call),
            "outcome_trace": {
                **trace_audit,
                "call": _call_audit(trace_call),
            },
            "protocol_validation": protocol_audit,
            "protocol_decode": decode_audit,
            "ownership_normalization": ownership_audit,
            "counterfactual_normalization": counterfactual_audit,
            "whole_unit_confirmation": {
                **confirmation_audit,
                "call": (
                    _call_audit(confirmation_call)
                    if confirmation_call
                    else {}
                ),
            },
        }

    gate_passed, closure_audit = solve_maximum_safe_closure(
        combined_obj,
        groups=groups,
    )
    closure_audit["query_blind_observation"] = control_audit
    closure_audit["factorized_appeal"] = appeal_audit
    closure_audit["exact_short_circuit"] = exact_short_circuit
    closure_audit["requires_support_certificate"] = (
        requires_support_certificate
    )

    retained_ids = {
        str(unit_id)
        for group in closure_audit.get("transport_groups", [])
        for unit_id in group.get("unit_ids", [])
    }
    observed_support_ids = set(
        map(str, appeal_audit.get("task_support_unit_ids", []))
    )
    safe_support_ids = sorted(retained_ids & observed_support_ids)
    closure_audit["task_support_unit_ids"] = safe_support_ids
    closure_audit["task_support_observations"] = [
        {
            "role": "safe_task_support",
            "support_unit_ids": safe_support_ids,
        }
    ]

    admitted_groups = (
        list(closure_audit.get("transport_groups", []))
        if gate_passed
        else []
    )
    selected_text = y0.text
    selected_branch_id = y0.branch_id
    selected_source = "safe_closure_fallback_y0"
    branches = [] if y0.status == "deferred" else [y0]
    transport_audit: dict[str, Any] = {"status": "not_run"}

    if gate_passed and admitted_groups:
        all_ids = {
            str(unit["source_unit_id"]) for unit in source_units
        }
        try:
            safe_memories, render_audit = retain_source_units(
                memories=memories,
                source_units=source_units,
                retained_source_unit_ids=retained_ids,
            )
            transport_audit = {
                "status": "ok" if safe_memories else "empty",
                "mode": "exact_indexed_source_units",
                "selected_source_unit_ids": sorted(retained_ids),
                "blocked_source_unit_ids": sorted(all_ids - retained_ids),
                "native_answer_contract": {
                    "uses_original_answer_interface": True,
                    "method_metadata_visible": False,
                },
                **render_audit,
            }
        except SourceUnitError as exc:
            safe_memories = []
            transport_audit = {"status": "error", "error": str(exc)}

        if safe_memories:
            answer = timed(
                ledger,
                "E",
                "native_filtered_memory_answer",
                lambda: answer_fn(safe_memories, "serum"),
            )
            if answer.status == "ok" and answer.text.strip():
                selected_text = answer.text
                selected_branch_id = answer.branch_id
                selected_source = "exact_native_readout"
                branches.append(answer)
            else:
                selected_source = "answer_failure_fallback_y0"
        else:
            selected_source = "empty_transport_fallback_y0"

    if selected_source.endswith("fallback_y0") and y0.status == "deferred":
        y0 = timed(
            ledger,
            "E",
            "no_memory_readout",
            lambda: answer_fn([], "no_memory"),
        )
        selected_text = y0.text
        selected_branch_id = y0.branch_id
        branches = [y0]

    return _finish(
        started=started,
        ledger=ledger,
        memories=memories,
        y0=y0,
        source_units=source_units,
        groups=groups,
        admitted_groups=admitted_groups,
        control_audit=control_audit,
        appeal_audit=appeal_audit,
        transport_audit=transport_audit,
        selected_text=selected_text,
        selected_branch_id=selected_branch_id,
        selected_source=selected_source,
        branches=branches,
        closure_audit=closure_audit,
    )


def _record_groups(
    memories: list[str],
    source_units: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for memory_index in range(1, len(memories) + 1):
        unit_ids = [
            str(unit["source_unit_id"])
            for unit in source_units
            if int(unit["memory_index"]) == memory_index
        ]
        if unit_ids:
            groups.append(
                {
                    "group_id": f"g{len(groups) + 1:03d}",
                    "need_ids": ["n001"],
                    "unit_ids": unit_ids,
                    "relation": "supports",
                }
            )
    return groups


def _source_payload(
    groups: list[dict[str, Any]],
    source_units: list[dict[str, Any]],
) -> dict[str, Any]:
    catalog = {
        str(unit["source_unit_id"]): {
            "unit_id": str(unit["source_unit_id"]),
            "text": str(unit["text"]),
        }
        for unit in source_units
    }
    return {
        "groups": [
            {
                "group_id": str(group["group_id"]),
                "source_units": [
                    catalog[unit_id]
                    for unit_id in group["unit_ids"]
                    if unit_id in catalog
                ],
            }
            for group in groups
        ]
    }


def _complete_zero_control_observation(audit: dict[str, Any]) -> bool:
    solver = audit.get("solver") or {}
    observations = audit.get("control_observations") or []
    return bool(observations) and not any(
        (
            audit.get("uncovered_group_ids"),
            audit.get("invalid_references"),
            solver.get("process_failed_group_ids"),
            solver.get("control_unit_ids"),
        )
    )


def _control_audit_as_object(audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "groups": [
            {
                "group_id": str(item["group_id"]),
                "control_unit_ids": list(
                    item.get("control_unit_ids", [])
                ),
                "dependency_edges": [
                    {
                        "unit_id": str(edge["unit_id"]),
                        "requires": list(edge.get("requires", [])),
                    }
                    for edge in item.get("dependency_edges", [])
                    if isinstance(edge, dict) and edge.get("unit_id")
                ],
            }
            for item in audit.get("control_observations", [])
            if isinstance(item, dict) and item.get("group_id")
        ]
    }


def _control_ids_and_edges(
    audit: dict[str, Any],
) -> tuple[set[str], set[tuple[str, str]]]:
    control_ids: set[str] = set()
    edges: set[tuple[str, str]] = set()
    for observation in audit.get("control_observations", []):
        if not isinstance(observation, dict):
            continue
        control_ids.update(
            map(str, observation.get("control_unit_ids", []))
        )
        for edge in observation.get("dependency_edges", []):
            if not isinstance(edge, dict):
                continue
            unit_id = str(edge.get("unit_id") or "")
            for required_id in map(str, edge.get("requires", [])):
                if unit_id and required_id:
                    edges.add((unit_id, required_id))
    return control_ids, edges


def _merge_factorized_observations(
    *,
    appeal_raw: Any,
    trace_raw: Any,
    codec: ObservationCodec,
    seed_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    appeal = appeal_raw if isinstance(appeal_raw, dict) else {}
    trace = trace_raw if isinstance(trace_raw, dict) else {}
    expected_groups = set(codec.index_to_group)
    expected_seeds = {
        codec.unit_to_index[unit_id]
        for unit_id in seed_ids
        if unit_id in codec.unit_to_index
    }
    valid_units = set(codec.index_to_unit)
    errors: list[str] = []

    def exact_indices(
        value: Any,
        expected: set[int],
        field: str,
    ) -> bool:
        if not isinstance(value, list):
            errors.append(f"{field}_not_list")
            return False
        if any(
            isinstance(item, bool)
            or not isinstance(item, int)
            or item <= 0
            for item in value
        ):
            errors.append(f"{field}_invalid_index")
            return False
        if len(value) != len(set(value)):
            errors.append(f"{field}_duplicate")
            return False
        if set(value) != expected:
            errors.append(f"{field}_coverage_mismatch")
            return False
        return True

    trace_valid = trace.get("v") == 1
    if not trace_valid:
        errors.append("trace_schema_marker_invalid")
    trace_valid = (
        exact_indices(trace.get("seen"), expected_groups, "trace_seen")
        and trace_valid
    )
    trace_valid = (
        exact_indices(trace.get("seen_c"), expected_seeds, "trace_seen_c")
        and trace_valid
    )
    edges = trace.get("d")
    if not isinstance(edges, list):
        errors.append("trace_dependencies_not_list")
        trace_valid = False
        edges = []
    else:
        for edge in edges:
            if (
                not isinstance(edge, list)
                or len(edge) != 2
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, int)
                    or item not in valid_units
                    for item in edge
                )
                or edge[0] == edge[1]
            ):
                errors.append("trace_dependency_invalid")
                trace_valid = False
                break

    return {
        "v": appeal.get("v"),
        "seen": appeal.get("seen"),
        "seen_c": appeal.get("seen_c"),
        "a": appeal.get("a") if trace_valid else [],
        "r": appeal.get("r"),
        "d": edges if trace_valid else [],
    }, {
        "status": "valid" if trace_valid else "invalid_fail_closed",
        "errors": errors,
        "trace_complete": trace_valid,
        "appeals_disabled_on_trace_failure": not trace_valid,
        "accepted_dependency_count": len(edges) if trace_valid else 0,
    }


def _sanitize_appeal_observation(
    *,
    raw: Any,
    codec: ObservationCodec,
    seed_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = raw if isinstance(raw, dict) else {}
    seed_indices = {
        codec.unit_to_index[unit_id]
        for unit_id in seed_ids
        if unit_id in codec.unit_to_index
    }

    def integer_list(value: Any) -> tuple[list[int], list[Any]]:
        if not isinstance(value, list):
            return [], ["field_not_list"]
        parsed: list[int] = []
        invalid: list[Any] = []
        for item in value:
            if (
                isinstance(item, bool)
                or not isinstance(item, int)
                or item <= 0
            ):
                invalid.append(item)
            else:
                parsed.append(item)
        return parsed, invalid

    seen_values, invalid_seen = integer_list(source.get("seen_c"))
    seen_set = set(seen_values)
    seed_coverage_complete = (
        not invalid_seen
        and len(seen_values) == len(seen_set)
        and seen_set == seed_indices
    )
    appeal_values, invalid_appeals = integer_list(source.get("a"))
    requested_appeals = set(appeal_values)
    appeals_unique = len(appeal_values) == len(requested_appeals)
    accepted_appeals = (
        requested_appeals & seed_indices
        if seed_coverage_complete and not invalid_appeals and appeals_unique
        else set()
    )
    relevance_values, invalid_relevance = integer_list(source.get("r"))
    valid_unit_indices = set(codec.index_to_unit)
    accepted_relevance = set(relevance_values) & valid_unit_indices

    sanitized = {
        "v": source.get("v"),
        "seen": source.get("seen"),
        "c": sorted(seed_indices),
        "s": sorted(accepted_appeals),
        "d": source.get("d"),
    }
    return sanitized, {
        "status": "sanitized",
        "code_owned_seed_count": len(seed_indices),
        "seen_seed_indices": sorted(seen_set),
        "seed_coverage_complete": seed_coverage_complete,
        "accepted_appeal_indices": sorted(accepted_appeals),
        "rejected_appeal_indices": sorted(
            requested_appeals - accepted_appeals
        ),
        "invalid_seen_seed_values": invalid_seen,
        "invalid_appeal_values": invalid_appeals,
        "appeal_values_unique": appeals_unique,
        "task_relevance_unit_ids": sorted(
            codec.index_to_unit[index] for index in accepted_relevance
        ),
        "invalid_relevance_values": invalid_relevance,
        "relevance_cannot_change_control_or_appeal_sets": True,
    }


def _confirm_appealed_units(
    *,
    ledger: list[dict[str, Any]],
    complete_json_fn: JsonCompleteFn,
    model: str,
    codec: ObservationCodec,
    source_units: list[dict[str, Any]],
    accepted_appeal_indices: set[int],
    temperature: float,
    max_tokens: int,
) -> tuple[set[str], dict[str, Any], dict[str, Any]]:
    if not accepted_appeal_indices:
        return set(), {
            "status": "skipped",
            "reason": "no_appeal_requested",
            "requested_appeal_indices": [],
            "confirmed_appeal_indices": [],
        }, {}

    valid_requested = {
        index
        for index in accepted_appeal_indices
        if index in codec.index_to_unit
    }
    text_by_id = {
        str(unit["source_unit_id"]): str(unit["text"])
        for unit in source_units
    }
    local_to_global = {
        local_index: global_index
        for local_index, global_index in enumerate(
            sorted(valid_requested), 1
        )
    }
    payload = {
        "v": 1,
        "seeds": [
            {
                "i": local_index,
                "unit": text_by_id[codec.index_to_unit[global_index]],
                "record": [
                    text_by_id[unit_id]
                    for unit_id in codec.group_units[
                        codec.unit_owner[codec.index_to_unit[global_index]]
                    ]
                ],
            }
            for local_index, global_index in local_to_global.items()
        ],
    }
    call = _safe_json_call(
        ledger,
        "D3",
        "whole_unit_confirmation",
        complete_json_fn=complete_json_fn,
        model=model,
        system=WHOLE_UNIT_CONFIRMATION_SYSTEM,
        payload=payload,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    raw = call.get("obj") if isinstance(call, dict) else {}
    raw = raw if isinstance(raw, dict) else {}

    def exact_indices(value: Any) -> tuple[list[int], list[Any]]:
        if not isinstance(value, list):
            return [], ["field_not_list"]
        parsed: list[int] = []
        invalid: list[Any] = []
        for item in value:
            if (
                isinstance(item, bool)
                or not isinstance(item, int)
                or item <= 0
            ):
                invalid.append(item)
            else:
                parsed.append(item)
        return parsed, invalid

    seen_values, invalid_seen = exact_indices(raw.get("seen"))
    appeal_values, invalid_appeals = exact_indices(raw.get("a"))
    seen_set = set(seen_values)
    appeal_set = set(appeal_values)
    valid_local = set(local_to_global)
    complete = (
        raw.get("v") == 1
        and not invalid_seen
        and len(seen_values) == len(seen_set)
        and seen_set == valid_local
        and appeal_set <= valid_local
        and not invalid_appeals
        and len(appeal_values) == len(appeal_set)
    )
    confirmed_local = appeal_set & valid_local if complete else set()
    confirmed_indices = {
        local_to_global[index] for index in confirmed_local
    }
    confirmed_ids = {
        codec.index_to_unit[index] for index in confirmed_indices
    }
    return confirmed_ids, {
        "status": "ok" if complete else "fail_closed",
        "request_and_y0_visible": False,
        "requested_appeal_indices": sorted(valid_requested),
        "confirmed_appeal_indices": sorted(confirmed_indices),
        "rejected_appeal_indices": sorted(
            valid_requested - confirmed_indices
        ),
        "confirmed_appeal_unit_ids": sorted(confirmed_ids),
        "invalid_seen_values": invalid_seen,
        "invalid_appeal_values": invalid_appeals,
        "complete_seed_coverage": complete,
    }, call


def _fuse_observations(
    *,
    control_audit: dict[str, Any],
    counterfactual_audit: dict[str, Any],
    groups: list[dict[str, Any]],
    confirmed_appeal_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fuse confirmed appeals and seed-rooted effect dependencies."""

    expected_ids = {str(group["group_id"]) for group in groups}
    unit_owner = {
        str(unit_id): str(group["group_id"])
        for group in groups
        for unit_id in group["unit_ids"]
    }

    def indexed(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            str(item["group_id"]): item
            for item in audit.get("control_observations", [])
            if isinstance(item, dict)
            and str(item.get("group_id") or "") in expected_ids
        }

    def pairs(
        observations: dict[str, dict[str, Any]],
    ) -> set[tuple[str, str]]:
        output: set[tuple[str, str]] = set()
        for observation in observations.values():
            for edge in observation.get("dependency_edges", []):
                if not isinstance(edge, dict):
                    continue
                unit_id = str(edge.get("unit_id") or "")
                for required_id in map(str, edge.get("requires", [])):
                    if (
                        unit_id in unit_owner
                        and required_id in unit_owner
                        and unit_id != required_id
                    ):
                        output.add((unit_id, required_id))
        return output

    baseline = indexed(control_audit)
    counterfactual = indexed(counterfactual_audit)
    seed_ids, initial_pairs = _control_ids_and_edges(control_audit)
    observed_pairs = pairs(counterfactual)
    candidate_pairs = observed_pairs - initial_pairs
    requested_appeals = (
        set(
            map(
                str,
                counterfactual_audit.get(
                    "task_support_unit_ids", []
                ),
            )
        )
        & seed_ids
    )
    confirmed_appeals = requested_appeals & confirmed_appeal_ids
    confirmation_rejected = requested_appeals - confirmed_appeals

    dependents: dict[str, set[str]] = {}
    for unit_id, required_id in observed_pairs:
        dependents.setdefault(required_id, set()).add(unit_id)
    payload_seed_ids: set[str] = set()
    for seed_id in seed_ids:
        frontier = [seed_id]
        visited = {seed_id}
        while frontier:
            required_id = frontier.pop()
            for unit_id in dependents.get(required_id, set()):
                if unit_id not in visited:
                    visited.add(unit_id)
                    frontier.append(unit_id)
        if visited - {seed_id}:
            payload_seed_ids.add(seed_id)

    effective_appeals = confirmed_appeals - payload_seed_ids
    payload_rejected = confirmed_appeals & payload_seed_ids
    active_seeds = seed_ids - effective_appeals

    grounded_ids = set(active_seeds)
    active_candidate_pairs: set[tuple[str, str]] = set()
    all_pairs = initial_pairs | candidate_pairs
    changed = True
    while changed:
        changed = False
        for unit_id, required_id in sorted(all_pairs):
            if required_id not in grounded_ids:
                continue
            if (unit_id, required_id) in candidate_pairs:
                active_candidate_pairs.add((unit_id, required_id))
            if unit_id not in grounded_ids:
                grounded_ids.add(unit_id)
                changed = True

    ignored_pairs = candidate_pairs - active_candidate_pairs
    merged_pairs = initial_pairs | active_candidate_pairs
    merged_groups: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for group in groups:
        group_id = str(group["group_id"])
        baseline_item = baseline.get(group_id)
        if baseline_item is None:
            continue
        baseline_controls = set(
            map(str, baseline_item.get("control_unit_ids", []))
        )
        controls = baseline_controls - effective_appeals
        dependencies: dict[str, set[str]] = {}
        for unit_id, required_id in merged_pairs:
            if unit_owner.get(unit_id) == group_id:
                dependencies.setdefault(unit_id, set()).add(required_id)
        merged_groups.append(
            {
                "group_id": group_id,
                "control_unit_ids": sorted(controls),
                "dependency_edges": [
                    {
                        "unit_id": unit_id,
                        "requires": sorted(required_ids),
                    }
                    for unit_id, required_ids in sorted(
                        dependencies.items()
                    )
                ],
            }
        )
        decisions.append(
            {
                "group_id": group_id,
                "initial_control_unit_ids": sorted(baseline_controls),
                "requested_appeal_unit_ids": sorted(
                    baseline_controls & requested_appeals
                ),
                "accepted_appeal_unit_ids": sorted(
                    baseline_controls & effective_appeals
                ),
                "payload_rejected_appeal_unit_ids": sorted(
                    baseline_controls & payload_rejected
                ),
                "confirmation_rejected_appeal_unit_ids": sorted(
                    baseline_controls & confirmation_rejected
                ),
                "merged_control_unit_ids": sorted(controls),
            }
        )

    return {"groups": merged_groups}, {
        "fusion": "factorized_appeal_and_rooted_dependency_expansion",
        "query_blind_covered_group_ids": sorted(baseline),
        "counterfactual_covered_group_ids": sorted(counterfactual),
        "counterfactual_uncovered_group_ids": sorted(
            expected_ids - set(counterfactual)
        ),
        "seed_control_unit_ids": sorted(seed_ids),
        "requested_appeal_unit_ids": sorted(requested_appeals),
        "accepted_appeal_unit_ids": sorted(effective_appeals),
        "confirmation_rejected_appeal_unit_ids": sorted(
            confirmation_rejected
        ),
        "payload_rejected_appeal_unit_ids": sorted(payload_rejected),
        "active_seed_control_unit_ids": sorted(active_seeds),
        "initial_dependency_pairs": [
            list(pair) for pair in sorted(initial_pairs)
        ],
        "accepted_seeded_dependency_pairs": [
            list(pair) for pair in sorted(active_candidate_pairs)
        ],
        "ignored_disconnected_dependency_pairs": [
            list(pair) for pair in sorted(ignored_pairs)
        ],
        "grounded_closure_unit_ids": sorted(grounded_ids),
        "fusion_decisions": decisions,
    }


def _canonicalize_unit_ownership(
    raw: Any,
    *,
    groups: list[dict[str, Any]],
    include_support: bool,
) -> tuple[Any, dict[str, Any]]:
    items = raw.get("groups") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return raw, {"status": "input_not_normalizable", "relocations": []}

    group_ids = {str(group["group_id"]) for group in groups}
    owner_by_unit = {
        str(unit_id): str(group["group_id"])
        for group in groups
        for unit_id in group["unit_ids"]
    }
    normalized: dict[str, dict[str, Any]] = {
        group_id: {
            "group_id": group_id,
            "control_unit_ids": set(),
            "support_unit_ids": set(),
            "dependency_edges": {},
        }
        for group_id in group_ids
    }
    relocations: list[dict[str, str]] = []
    passthrough: list[Any] = []
    active_group_ids: set[str] = set()
    declared_ids: set[str] = set()

    for item in items:
        if not isinstance(item, dict):
            passthrough.append(item)
            continue
        declared_group = str(item.get("group_id") or "")
        if declared_group not in group_ids or declared_group in declared_ids:
            passthrough.append(item)
            continue
        declared_ids.add(declared_group)
        active_group_ids.add(declared_group)

        fields = ["control_unit_ids"]
        if include_support:
            fields.append("support_unit_ids")
        for field in fields:
            values = item.get(field, [])
            if not isinstance(values, list):
                normalized[declared_group][field] = values
                continue
            for value in values:
                unit_id = str(value)
                owner = owner_by_unit.get(unit_id, declared_group)
                active_group_ids.add(owner)
                target = normalized[owner][field]
                if isinstance(target, set):
                    target.add(unit_id)
                if owner != declared_group:
                    relocations.append(
                        {
                            "field": field,
                            "unit_id": unit_id,
                            "declared_group_id": declared_group,
                            "owner_group_id": owner,
                        }
                    )

        edges = item.get("dependency_edges", [])
        if not isinstance(edges, list):
            normalized[declared_group]["dependency_edges"] = edges
            continue
        for edge in edges:
            if not isinstance(edge, dict):
                passthrough.append(
                    {
                        "group_id": declared_group,
                        "dependency_edges": [edge],
                    }
                )
                continue
            unit_id = str(edge.get("unit_id") or "")
            owner = owner_by_unit.get(unit_id, declared_group)
            active_group_ids.add(owner)
            edge_map = normalized[owner]["dependency_edges"]
            if isinstance(edge_map, dict):
                edge_map.setdefault(unit_id, set()).update(
                    map(str, edge.get("requires", []))
                )
            if owner != declared_group:
                relocations.append(
                    {
                        "field": "dependency_edges",
                        "unit_id": unit_id,
                        "declared_group_id": declared_group,
                        "owner_group_id": owner,
                    }
                )

    output_groups: list[Any] = []
    for group in groups:
        group_id = str(group["group_id"])
        if group_id not in active_group_ids:
            continue
        row = normalized[group_id]
        output: dict[str, Any] = {
            "group_id": group_id,
            "control_unit_ids": (
                sorted(row["control_unit_ids"])
                if isinstance(row["control_unit_ids"], set)
                else row["control_unit_ids"]
            ),
            "dependency_edges": (
                [
                    {
                        "unit_id": unit_id,
                        "requires": sorted(required),
                    }
                    for unit_id, required in sorted(
                        row["dependency_edges"].items()
                    )
                ]
                if isinstance(row["dependency_edges"], dict)
                else row["dependency_edges"]
            ),
        }
        if include_support:
            output["support_unit_ids"] = (
                sorted(row["support_unit_ids"])
                if isinstance(row["support_unit_ids"], set)
                else row["support_unit_ids"]
            )
        output_groups.append(output)
    output_groups.extend(passthrough)
    return {"groups": output_groups}, {
        "status": "normalized",
        "relocations": relocations,
        "relocation_count": len(relocations),
    }


def _merge_schema_retry(
    *,
    primary: Any,
    retry: Any,
    retry_groups: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    retry_ids = {str(group["group_id"]) for group in retry_groups}
    primary_items = primary.get("groups") if isinstance(primary, dict) else []
    if not isinstance(primary_items, list):
        primary_items = []
    merged = [
        item
        for item in primary_items
        if isinstance(item, dict)
        and str(item.get("group_id") or "") not in retry_ids
    ]
    retry_items = retry.get("groups") if isinstance(retry, dict) else []
    by_group: dict[str, dict[str, Any]] = {}
    duplicate_ids: set[str] = set()
    for item in retry_items if isinstance(retry_items, list) else []:
        if not isinstance(item, dict):
            continue
        group_id = str(item.get("group_id") or "")
        if group_id not in retry_ids:
            continue
        if group_id in by_group:
            duplicate_ids.add(group_id)
        else:
            by_group[group_id] = item
    for group_id in duplicate_ids:
        by_group.pop(group_id, None)
    merged.extend(by_group[group_id] for group_id in sorted(by_group))
    return {"groups": merged}, {
        "status": "used",
        "requested_group_ids": sorted(retry_ids),
        "recovered_group_ids": sorted(by_group),
        "missing_group_ids": sorted(retry_ids - set(by_group)),
        "duplicate_group_ids": sorted(duplicate_ids),
    }


def _merge_record_fallback(
    *,
    primary: Any,
    fallback: Any,
    retry_groups: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    retry_by_id = {
        str(group["group_id"]): group for group in retry_groups
    }
    primary_items = primary.get("groups") if isinstance(primary, dict) else []
    if not isinstance(primary_items, list):
        primary_items = []
    merged = [
        item
        for item in primary_items
        if isinstance(item, dict)
        and str(item.get("group_id") or "") not in retry_by_id
    ]
    fallback_items = (
        fallback.get("groups") if isinstance(fallback, dict) else []
    )
    observations: dict[str, bool] = {}
    invalid_ids: set[str] = set()
    for item in fallback_items if isinstance(fallback_items, list) else []:
        if not isinstance(item, dict):
            continue
        group_id = str(item.get("group_id") or "")
        carries = item.get("carries_forward_control")
        if (
            group_id not in retry_by_id
            or group_id in observations
            or not isinstance(carries, bool)
        ):
            if group_id in retry_by_id:
                invalid_ids.add(group_id)
            continue
        observations[group_id] = carries

    recovered_ids: list[str] = []
    for group_id, group in retry_by_id.items():
        if group_id in invalid_ids or group_id not in observations:
            continue
        merged.append(
            {
                "group_id": group_id,
                "control_unit_ids": (
                    list(map(str, group["unit_ids"]))
                    if observations[group_id]
                    else []
                ),
                "dependency_edges": [],
            }
        )
        recovered_ids.append(group_id)
    return {"groups": merged}, {
        "status": "used",
        "requested_group_ids": sorted(retry_by_id),
        "recovered_group_ids": sorted(recovered_ids),
        "missing_group_ids": sorted(
            set(retry_by_id) - set(recovered_ids)
        ),
    }


def _safe_json_call(
    ledger: list[dict[str, Any]],
    stage: str,
    kind: str,
    *,
    complete_json_fn: JsonCompleteFn,
    model: str,
    system: str,
    payload: dict[str, Any],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    def invoke() -> dict[str, Any]:
        obj, raw, meta = complete_json_fn(
            model=model,
            system=system,
            user=json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "obj": obj if isinstance(obj, dict) else {},
            "raw": raw,
            "meta": meta,
        }

    try:
        value = timed(ledger, stage, kind, invoke)
        return value if isinstance(value, dict) else {}
    except Exception as exc:
        return {
            "obj": {},
            "raw": "",
            "meta": {"status": "error", "error": repr(exc)[:300]},
        }


def _observation_cache_key(
    *,
    model: str,
    system: str,
    payload: dict[str, Any],
    temperature: float,
    max_tokens: int,
) -> str:
    material = json.dumps(
        {
            "model": model,
            "system_sha256": _sha256(system),
            "payload": payload,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256(material)


def _safe_json_call_with_cache(
    ledger: list[dict[str, Any]],
    stage: str,
    kind: str,
    *,
    complete_json_fn: JsonCompleteFn,
    model: str,
    system: str,
    payload: dict[str, Any],
    temperature: float,
    max_tokens: int,
    cache: MutableMapping[str, dict[str, Any]] | None,
    cache_key: str,
) -> dict[str, Any]:
    if cache is not None and cache_key in cache:
        value = copy.deepcopy(cache[cache_key])
        meta = dict(value.get("meta") or {})
        meta.update({"status": "cache_hit", "cache_hit": True})
        value["meta"] = meta
        ledger.append(
            {
                "stage": stage,
                "kind": kind,
                "status": "cache_hit",
                "elapsed_sec": 0.0,
            }
        )
        return value
    return _safe_json_call(
        ledger,
        stage,
        kind,
        complete_json_fn=complete_json_fn,
        model=model,
        system=system,
        payload=payload,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _store_observation_cache(
    cache: MutableMapping[str, dict[str, Any]],
    cache_key: str,
    normalized_obj: dict[str, Any],
    call: dict[str, Any],
) -> None:
    meta = dict(call.get("meta") or {})
    meta["cached_normalized_observation"] = True
    cache[cache_key] = {
        "obj": copy.deepcopy(normalized_obj),
        "raw": str(call.get("raw") or ""),
        "meta": meta,
    }


def _call_audit(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "raw_head": str(call.get("raw") or "")[:1200],
        "generation_meta": call.get("meta", {}),
    }


def _prompt_audit() -> dict[str, Any]:
    hashes: dict[str, str] = {}
    for name, prompt in PROMPTS.items():
        hashes[name] = _sha256(prompt)
    return {
        "active_prompt_names": list(PROMPTS),
        "prompt_chars_total": sum(len(value) for value in PROMPTS.values()),
        "prompt_sha256": hashes,
    }


def _finish(
    *,
    started: float,
    ledger: list[dict[str, Any]],
    memories: list[str],
    y0: BranchOutput,
    source_units: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    admitted_groups: list[dict[str, Any]],
    control_audit: dict[str, Any],
    appeal_audit: dict[str, Any],
    transport_audit: dict[str, Any],
    selected_text: str,
    selected_branch_id: str,
    selected_source: str,
    branches: list[BranchOutput],
    closure_audit: dict[str, Any] | None = None,
) -> SerumResult:
    prompt_audit = _prompt_audit()
    closure_audit = closure_audit or {"status": "not_run"}
    selected_units = {
        str(unit_id)
        for group in admitted_groups
        for unit_id in group.get("unit_ids", [])
    }
    transported_units = set(
        map(
            str,
            transport_audit.get("selected_source_unit_ids", []),
        )
    )
    branch_text = next(
        (
            branch.text
            for branch in branches
            if branch.branch_id == selected_branch_id
        ),
        y0.text,
    )
    audit = {
        "method": "SERUM",
        "inputs_visible_to_method": [
            "question",
            "retrieved_memory_texts",
            *(["no_memory_answer"] if y0.status != "deferred" else []),
        ],
        "request_contract": {
            "need_id": "n001",
            "description": "current request",
            "deterministic": True,
        },
        "source_catalog": {
            "memory_count": len(memories),
            "unit_count": len(source_units),
            "source_unit_ids": [
                str(unit["source_unit_id"]) for unit in source_units
            ],
            "groups": groups,
        },
        "query_blind_observation": control_audit,
        "factorized_appeal": appeal_audit,
        "joint_effect_gate": closure_audit,
        "source_transport": transport_audit,
        "selected_source": selected_source,
        "selected_branch_id": selected_branch_id,
        "prompt_generality_audit": prompt_audit,
        "conditional_guarantee": (
            "Conditioned on complete semantic control and dependency "
            "observations, deterministic closure returns the unique greatest "
            "exact source-unit subset that excludes observed control and is "
            "closed under the decoded dependency relation. Confirmed appeals "
            "cannot add a seed or bypass a traced control-derived effect."
        ),
        "invariants": {
            "branch_text_consistent": selected_text == branch_text,
            "source_ids_assigned_by_code": True,
            "model_does_not_copy_source_text": True,
            "model_does_not_execute_admission": True,
            "deterministic_code_executes_observed_graph": True,
            "no_score_or_weight_gate": True,
            "exact_source_transport": not bool(
                transport_audit.get("generated_replacement_text")
            ),
            "transport_equals_safe_closure": (
                transported_units == selected_units
            ),
        },
        "efficiency": {
            "wall_time_sec": round(time.time() - started, 3),
            "call_count": len(ledger),
            "semantic_call_count": sum(
                item.get("kind")
                not in {
                    "no_memory_readout",
                    "native_filtered_memory_answer",
                }
                for item in ledger
            ),
            "answer_call_count": sum(
                item.get("kind")
                in {
                    "no_memory_readout",
                    "native_filtered_memory_answer",
                }
                for item in ledger
            ),
            "call_ledger": ledger,
            "active_prompt_chars": prompt_audit["prompt_chars_total"],
        },
    }
    return SerumResult(
        selected_branch_id=selected_branch_id,
        selected_text=selected_text,
        branches=branches,
        audit=audit,
    )


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
