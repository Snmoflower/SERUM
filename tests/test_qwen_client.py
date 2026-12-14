from __future__ import annotations

from serum import llm_client


def test_qwen3_uses_reproducible_generation_defaults(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_create_completion(client, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(llm_client, "_create_completion", fake_create_completion)

    llm_client.chat_completion_create(
        object(),
        model="Qwen/Qwen3-32B",
        messages=[{"role": "user", "content": "Return OK."}],
        temperature=0.0,
    )

    assert len(calls) == 1
    assert calls[0]["temperature"] == 0.0
    assert calls[0]["extra_body"] == {"enable_thinking": False}
