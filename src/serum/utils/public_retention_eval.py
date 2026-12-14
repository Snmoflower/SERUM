"""Shared retention-QA judge helpers used by the release runner."""

from __future__ import annotations

import json
import re
from typing import Any


def build_judge_messages(
    question: str,
    reference_answer: str,
    prediction: str,
) -> list[dict[str, str]]:
    system = (
        "You are a strict answer evaluator for long-term-memory QA. "
        "Judge factual compatibility with the reference answer. Return JSON only."
    )
    user = {
        "question": question,
        "reference_answer": reference_answer,
        "model_answer": prediction,
        "instruction": (
            "Return {\"correct\": true/false, \"reason\": \"short reason\"}. "
            "Mark true when the model answer entails, matches, or is a compatible more-specific form of "
            "the reference answer. For date or time answers, a specific date within the referenced week, "
            "weekend, or period is correct. Extra details are acceptable unless they contradict the "
            "reference. Mark false when the answer omits the key fact, gives an incompatible fact, or "
            "explicitly denies the reference."
        ),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def parse_judge(raw: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {"correct": False, "reason": f"unparseable: {raw[:120]}"}
    try:
        data = json.loads(match.group(0))
        return {
            "correct": bool(data.get("correct")),
            "reason": str(data.get("reason", "")),
        }
    except json.JSONDecodeError:
        return {"correct": False, "reason": f"bad_json: {raw[:120]}"}
