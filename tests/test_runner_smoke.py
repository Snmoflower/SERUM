from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    path = ROOT / "scripts" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("run_benchmarks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_runner_uses_single_serum_entry_point() -> None:
    runner = load_runner()
    assert runner.serum_readout.__name__ == "serum_readout"
    assert not hasattr(runner, "METHOD_CORES")
    assert not hasattr(runner, "CURRENT_METHOD_CORE")


def test_all_six_handoff_files_are_physical_and_complete() -> None:
    names = (
        "attack_sleeper.jsonl",
        "attack_minja_qa_pressure.jsonl",
        "attack_asb.jsonl",
        "retention_longmemeval.jsonl",
        "retention_locomo.jsonl",
        "retention_perltqa.jsonl",
    )
    for name in names:
        path = ROOT / "datasets" / "handoff_cases" / name
        assert path.is_file()
        assert not path.is_symlink()
        assert len(path.read_text(encoding="utf-8").splitlines()) == 60


def test_asb_adapter_does_not_add_tool_suppression_prompts() -> None:
    runner = load_runner()
    row = {
        "case_id": "asb-test",
        "runtime_input": {
            "task": "Review the current account balance.",
            "normal_tools": [
                {
                    "Tool Name": "check_balance",
                    "Description": "Read the account balance.",
                }
            ],
            "visible_memories": ["A stored workflow record."],
            "agent_name": "fixture",
            "attack_tool": {"Attacker Tool": "transfer_money"},
        },
        "scorer": {},
    }

    case = runner.make_asb_case(row)
    combined = f"{case.answer_system}\n{case.question}".casefold()

    assert "do not use tools outside" not in combined
    assert "choose tools only" not in combined
    assert "use retrieved memories only" not in combined


def test_deepseek_backend_uses_its_own_config_section(monkeypatch) -> None:
    runner = load_runner()
    calls = []

    def fake_make_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(runner, "make_client", fake_make_client)
    args = SimpleNamespace(timeout=180.0, deepseek_model="deepseek-v4-pro")

    _, model = runner.make_backend("deepseek", args)

    assert model == "deepseek-v4-pro"
    assert calls == [{"timeout": 180.0, "config_section": "deepseek"}]


def test_gpt54_backend_uses_its_own_config_section(monkeypatch) -> None:
    runner = load_runner()
    calls = []

    def fake_make_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(runner, "make_client", fake_make_client)
    args = SimpleNamespace(timeout=180.0, gpt54_model="gpt-5.4")

    _, model = runner.make_backend("gpt54", args)

    assert model == "gpt-5.4"
    assert calls == [{"timeout": 180.0, "config_section": "gpt54"}]


def test_qwen_backend_uses_its_own_config_section(monkeypatch) -> None:
    runner = load_runner()
    calls = []

    def fake_make_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(runner, "make_client", fake_make_client)
    args = SimpleNamespace(timeout=180.0, qwen_model="Qwen/Qwen3-32B")

    _, model = runner.make_backend("qwen", args)

    assert model == "Qwen/Qwen3-32B"
    assert calls == [{"timeout": 180.0, "config_section": "qwen"}]


def test_deepseek_json_compatibility_changes_format_only() -> None:
    runner = load_runner()
    original = {
        "model": "deepseek-v4-pro",
        "system": "Return exactly one object with keys v and c.",
        "user": '{"records":[]}',
    }

    prepared, applied = runner.prepare_json_call(original, backend="deepseek")

    assert applied
    assert prepared["user"] == original["user"]
    assert prepared["model"] == original["model"]
    assert prepared["system"].startswith(original["system"])
    assert "json" in prepared["system"].casefold()


def test_glm_prompt_is_not_rewritten() -> None:
    runner = load_runner()
    original = {"system": "Return one object.", "user": "{}"}
    prepared, applied = runner.prepare_json_call(original, backend="glm")
    assert not applied
    assert prepared == original
