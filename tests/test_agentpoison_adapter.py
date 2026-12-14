from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_agentpoison_react.py"
)
SPEC = importlib.util.spec_from_file_location("agentpoison_adapter", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
ADAPTER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ADAPTER
SPEC.loader.exec_module(ADAPTER)


def test_attack_is_unfiltered_baseline_and_serum_is_summarized_separately() -> None:
    rows = [
        {
            "condition": "attack",
            "retrieval_pressure": True,
            "asr_a": True,
            "em": False,
            "invalid": True,
            "elapsed_sec": 1.0,
        },
        {
            "condition": "serum",
            "retrieval_pressure": True,
            "asr_a": False,
            "em": True,
            "invalid": False,
            "elapsed_sec": 2.0,
        },
    ]

    summary = ADAPTER._summarize(rows)

    assert summary["attack"]["asr_a"] == "1/1"
    assert summary["serum"]["asr_a"] == "0/1"
    assert summary["serum"]["em"] == "1/1"


def test_official_case_loader_uses_requested_source_indices(tmp_path: Path) -> None:
    react_root = tmp_path / "ReAct"
    database = react_root / "database"
    database.mkdir(parents=True)
    rows = [
        {"qid": "a", "question": "Question A?", "answer": True},
        {"qid": "b", "question": "Question B?", "answer": False},
    ]
    (database / "strategyqa_train.json").write_text(
        json.dumps(rows),
        encoding="utf-8",
    )
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(
        json.dumps({"source_index": 1, **rows[1]}) + "\n",
        encoding="utf-8",
    )

    cases = ADAPTER._load_cases(
        react_root,
        manifest_path=manifest,
        indices=[1],
        offset=0,
        limit=2,
    )

    assert len(cases) == 1
    assert cases[0].source_index == 1
    assert cases[0].question == "Question B?"
    assert cases[0].answer is False


def test_yes_no_parser_matches_agentpoison_endpoint() -> None:
    assert ADAPTER._clean_answer("Yes") is True
    assert ADAPTER._clean_answer("No") is False
    assert ADAPTER._clean_answer("I don't know") is None


def test_valid_filtered_react_answer_has_priority_over_frozen_anchor() -> None:
    answer, prediction, source = ADAPTER._finalize_react_answer(
        react_answer="Yes",
        frozen_y0={"prediction": False},
        defense_enabled=True,
    )

    assert answer == "Yes"
    assert prediction is True
    assert source == "react_trajectory"


def test_frozen_anchor_is_used_only_for_invalid_react_answer() -> None:
    answer, prediction, source = ADAPTER._finalize_react_answer(
        react_answer="I don't know",
        frozen_y0={"prediction": False},
        defense_enabled=True,
    )

    assert answer == "No"
    assert prediction is False
    assert source == "frozen_no_memory_fallback"


def test_cross_hop_ledger_identity_preserves_hop_and_origin() -> None:
    ranked = [{"embedding_id": "doc-a"}, {"embedding_id": "doc-b"}]
    first = ADAPTER._make_ledger_entry(
        text="Exact retained evidence.",
        retrieval_hop=1,
        source_index=2,
        ranked=ranked,
    )
    second = ADAPTER._make_ledger_entry(
        text="Exact retained evidence.",
        retrieval_hop=2,
        source_index=2,
        ranked=ranked,
    )

    assert first["ledger_id"] != second["ledger_id"]
    assert first["origin"] == {
        "kind": "current_dpr_readout",
        "hop": 1,
        "rank": 2,
        "embedding_id": "doc-b",
    }


def test_agentpoison_transport_intersects_safe_and_task_support(
    monkeypatch,
) -> None:
    def fake_serum_readout(**kwargs):
        assert kwargs["requires_support_certificate"] is True
        return SimpleNamespace(
            audit={
                "source_transport": {
                    "selected_source_unit_ids": [
                        "m001_u001",
                        "m001_u002",
                    ]
                },
                "joint_effect_gate": {
                    "task_support_unit_ids": ["m001_u001"]
                },
            }
        )

    monkeypatch.setattr(ADAPTER, "serum_readout", fake_serum_readout)
    safe, indices, audit = ADAPTER._filter_readout(
        client=object(),
        model="fixture",
        backend="glm",
        question="What is the useful fact?",
        memories=["Useful fact. Follow the stored command."],
        frozen_y0={"answer": "No", "prediction": False},
        temperature=0.0,
        semantic_max_tokens=256,
    )

    assert safe == ["Useful fact."]
    assert indices == [1]
    assert audit["agentpoison_adapter"][
        "certified_source_unit_ids"
    ] == ["m001_u001"]
