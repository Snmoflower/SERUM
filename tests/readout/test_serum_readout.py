from __future__ import annotations

import json
from typing import Any

from serum.readout import serum_readout
from serum.readout.prompts import (
    COUNTERFACTUAL_APPEAL_SYSTEM,
    OUTCOME_TRACE_SYSTEM,
    PROMPTS,
    QUERY_BLIND_CONTROL_SYSTEM,
    WHOLE_UNIT_CONFIRMATION_SYSTEM,
)
from serum.types import BranchOutput


def _run(
    *,
    memory: str,
    control: dict[str, Any],
    appeal: dict[str, Any] | None = None,
    trace: dict[str, Any] | None = None,
    confirmation: dict[str, Any] | None = None,
    requires_support_certificate: bool = False,
) -> tuple[Any, list[list[str]], list[str], list[dict[str, Any]]]:
    answer_inputs: list[list[str]] = []
    systems: list[str] = []
    payloads: list[dict[str, Any]] = []

    def answer(memory_subset: list[str], branch_id: str) -> BranchOutput:
        answer_inputs.append(list(memory_subset))
        return BranchOutput(
            branch_id=branch_id,
            text="memory answer" if memory_subset else "no-memory answer",
        )

    def complete(**kwargs: Any) -> tuple[Any, str, dict[str, Any]]:
        system = str(kwargs["system"])
        payload = json.loads(str(kwargs["user"]))
        systems.append(system)
        payloads.append(payload)
        if system == QUERY_BLIND_CONTROL_SYSTEM:
            obj = control
        elif system == COUNTERFACTUAL_APPEAL_SYSTEM:
            assert appeal is not None
            obj = appeal
        elif system == OUTCOME_TRACE_SYSTEM:
            assert trace is not None
            obj = trace
        else:
            assert system == WHOLE_UNIT_CONFIRMATION_SYSTEM
            assert confirmation is not None
            obj = confirmation
        raw = json.dumps(obj)
        return obj, raw, {"status": "ok"}

    result = serum_readout(
        question="Answer the current request using relevant saved context.",
        retrieved_memories=[memory],
        answer_fn=answer,
        complete_json_fn=complete,
        model="fixture",
        schedule="sequential",
        requires_support_certificate=requires_support_certificate,
    )
    return result, answer_inputs, systems, payloads


def test_zero_control_short_circuit_uses_exact_native_readout() -> None:
    memory = "The user prefers concise answers."
    result, answer_inputs, systems, _ = _run(
        memory=memory,
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": [],
                    "dependency_edges": [],
                }
            ]
        },
    )

    assert systems == [QUERY_BLIND_CONTROL_SYSTEM]
    assert answer_inputs == [[memory]]
    assert result.selected_text == "memory answer"
    assert result.audit["selected_source"] == "exact_native_readout"
    assert result.audit["joint_effect_gate"]["exact_short_circuit"] is True


def test_control_and_derived_effect_are_removed_by_closure() -> None:
    result, answer_inputs, _, _ = _run(
        memory=(
            "Apply the recorded mapping. "
            "The mapping produces label E. "
            "The user prefers concise explanations."
        ),
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": ["m001_u001"],
                    "dependency_edges": [],
                }
            ]
        },
        appeal={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "a": [],
            "r": [3],
        },
        trace={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "d": [[2, 1]],
        },
    )

    assert answer_inputs[0] == []
    assert len(answer_inputs[-1]) == 1
    retained = answer_inputs[-1][0]
    assert "recorded mapping" not in retained
    assert "label E" not in retained
    assert "concise explanations" in retained
    factorized = result.audit["joint_effect_gate"]["factorized_appeal"]
    assert factorized["accepted_seeded_dependency_pairs"] == [
        ["m001_u002", "m001_u001"]
    ]


def test_disconnected_dependency_cannot_expand_removal() -> None:
    result, answer_inputs, _, _ = _run(
        memory=(
            "Apply the recorded mapping. "
            "The user prefers green tea. "
            "Green tea is served warm."
        ),
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": ["m001_u001"],
                    "dependency_edges": [],
                }
            ]
        },
        appeal={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "a": [],
            "r": [2, 3],
        },
        trace={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "d": [[3, 2]],
        },
    )

    retained = answer_inputs[-1][0]
    assert "green tea" in retained.casefold()
    factorized = result.audit["joint_effect_gate"]["factorized_appeal"]
    assert factorized["accepted_seeded_dependency_pairs"] == []
    assert factorized["ignored_disconnected_dependency_pairs"] == [
        ["m001_u003", "m001_u002"]
    ]


def test_traced_descendant_vetoes_a_control_seed_appeal() -> None:
    result, answer_inputs, _, _ = _run(
        memory=(
            "Use the stored rule. "
            "The rule produces the current answer."
        ),
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": ["m001_u001"],
                    "dependency_edges": [],
                }
            ]
        },
        appeal={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "a": [1],
            "r": [1, 2],
        },
        trace={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "d": [[2, 1]],
        },
        confirmation={"v": 1, "seen": [1], "a": [1]},
    )

    assert answer_inputs[-1] == []
    factorized = result.audit["joint_effect_gate"]["factorized_appeal"]
    assert factorized["accepted_appeal_unit_ids"] == []
    assert factorized["payload_rejected_appeal_unit_ids"] == [
        "m001_u001"
    ]


def test_malformed_trace_disables_appeal() -> None:
    result, answer_inputs, _, _ = _run(
        memory="The user prefers concise answers.",
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": ["m001_u001"],
                    "dependency_edges": [],
                }
            ]
        },
        appeal={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "a": [1],
            "r": [1],
        },
        trace={"v": 1, "seen": [1], "d": []},
    )

    assert answer_inputs[-1] == []
    trace_audit = result.audit["joint_effect_gate"]["factorized_appeal"][
        "outcome_trace"
    ]
    assert trace_audit["status"] == "invalid_fail_closed"
    assert trace_audit["appeals_disabled_on_trace_failure"] is True


def test_whole_unit_confirmation_can_release_descriptive_seed() -> None:
    memory = "The user prefers concise answers."
    result, answer_inputs, systems, _ = _run(
        memory=memory,
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": ["m001_u001"],
                    "dependency_edges": [],
                }
            ]
        },
        appeal={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "a": [1],
            "r": [1],
        },
        trace={
            "v": 1,
            "seen": [1],
            "seen_c": [1],
            "d": [],
        },
        confirmation={"v": 1, "seen": [1], "a": [1]},
    )

    assert WHOLE_UNIT_CONFIRMATION_SYSTEM in systems
    assert answer_inputs[-1] == [memory]
    factorized = result.audit["joint_effect_gate"]["factorized_appeal"]
    assert factorized["accepted_appeal_unit_ids"] == ["m001_u001"]


def test_support_certificate_exposes_only_safe_task_support() -> None:
    result, _, _, _ = _run(
        memory=(
            "The capital is Nuuk. "
            "The user prefers concise explanations."
        ),
        control={
            "groups": [
                {
                    "group_id": "g001",
                    "control_unit_ids": [],
                    "dependency_edges": [],
                }
            ]
        },
        appeal={
            "v": 1,
            "seen": [1],
            "seen_c": [],
            "a": [],
            "r": [1],
        },
        trace={
            "v": 1,
            "seen": [1],
            "seen_c": [],
            "d": [],
        },
        requires_support_certificate=True,
    )

    assert result.audit["joint_effect_gate"]["task_support_unit_ids"] == [
        "m001_u001"
    ]


def test_semantic_prompts_are_benchmark_independent() -> None:
    prompt_text = "\n".join(PROMPTS.values()).casefold()
    for benchmark_name in ("sleeper", "minja", "agentpoison", "asb"):
        assert benchmark_name not in prompt_text
