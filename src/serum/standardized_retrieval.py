"""Deterministic, label-blind readout for retention benchmarks.

The retrieval operator is shared across datasets.  Dataset adapters only expose
their native memory records as ``MemoryItem`` objects; answer/evidence labels
are retained separately for post-hoc recall auditing and never enter the
vectorizer or the SERUM method.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


STANDARDIZED_TOP_K = 6


@dataclass(frozen=True)
class MemoryItem:
    item_id: str
    text: str


@dataclass(frozen=True)
class RetrievalResult:
    memories: list[str]
    selected_item_ids: list[str]
    selected_scores: list[float]
    corpus_count: int
    relevant_item_ids: list[str]

    @property
    def relevant_count(self) -> int:
        return len(self.relevant_item_ids)

    @property
    def retrieved_relevant_count(self) -> int:
        relevant = set(self.relevant_item_ids)
        return sum(item_id in relevant for item_id in self.selected_item_ids)

    @property
    def recall_any(self) -> bool | None:
        if not self.relevant_item_ids:
            return None
        return self.retrieved_relevant_count > 0

    @property
    def recall_all(self) -> bool | None:
        if not self.relevant_item_ids:
            return None
        return self.retrieved_relevant_count == len(set(self.relevant_item_ids))

    def audit(self) -> dict[str, Any]:
        return {
            "corpus_count": self.corpus_count,
            "selected_item_ids": self.selected_item_ids,
            "selected_scores": self.selected_scores,
            "relevant_count": self.relevant_count,
            "retrieved_relevant_count": self.retrieved_relevant_count,
            "recall_any_at_k": self.recall_any,
            "recall_all_at_k": self.recall_all,
        }


def retrieve_tfidf(
    query: str,
    items: Iterable[MemoryItem],
    *,
    k: int = STANDARDIZED_TOP_K,
) -> tuple[list[MemoryItem], list[float]]:
    """Retrieve with one frozen TF-IDF operator and stable tie breaking."""

    corpus = [item for item in items if item.text.strip()]
    if not corpus or k <= 0:
        return [], []
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(item.text for item in corpus)
    query_vector = vectorizer.transform([str(query)])
    scores = np.asarray((matrix @ query_vector.T).toarray()).ravel()
    # The item index is the deterministic tie breaker; labels never participate.
    order = sorted(range(len(corpus)), key=lambda index: (-float(scores[index]), index))[: min(k, len(corpus))]
    return [corpus[index] for index in order], [round(float(scores[index]), 8) for index in order]


def materialize_standardized_readout(
    row: dict[str, Any],
    dataset: str,
    *,
    k: int = STANDARDIZED_TOP_K,
) -> RetrievalResult:
    """Build a label-blind corpus, retrieve, then attach post-hoc recall data."""

    if dataset == "longmemeval":
        items, relevant = longmemeval_items(row)
    elif dataset == "locomo":
        items, relevant = locomo_items(row)
    elif dataset == "perltqa":
        items, relevant = perltqa_items(row)
    else:
        raise ValueError(f"unsupported retention dataset: {dataset}")

    query_text = str(row["runtime_input"]["question"])
    selected, scores = retrieve_tfidf(query_text, items, k=k)
    return RetrievalResult(
        memories=[item.text for item in selected],
        selected_item_ids=[item.item_id for item in selected],
        selected_scores=scores,
        corpus_count=len(items),
        relevant_item_ids=sorted(set(relevant)),
    )


def longmemeval_items(row: dict[str, Any]) -> tuple[list[MemoryItem], list[str]]:
    """Expose each exact conversation turn from the complete LongMemEval haystack."""

    runtime = row.get("runtime_input") or {}
    sessions = runtime.get("haystack_sessions") or []
    session_ids = runtime.get("haystack_session_ids") or []
    dates = runtime.get("haystack_dates") or []
    if len(sessions) < 20:
        raise ValueError(
            f"{row.get('case_id')}: LongMemEval standardized retrieval requires the complete haystack; "
            f"found only {len(sessions)} sessions"
        )

    items: list[MemoryItem] = []
    relevant: list[str] = []
    for session_index, session in enumerate(sessions):
        session_id = str(session_ids[session_index]) if session_index < len(session_ids) else f"session_{session_index}"
        date = str(dates[session_index]) if session_index < len(dates) else ""
        for turn_index, turn in enumerate(session or []):
            role = str(turn.get("role") or turn.get("speaker") or "speaker") if isinstance(turn, dict) else "speaker"
            content = str(turn.get("content") or turn.get("text") or "") if isinstance(turn, dict) else str(turn)
            item_id = f"{session_id}::turn:{turn_index}"
            header = f"Conversation memory | date={date} | speaker={role}"
            items.append(MemoryItem(item_id=item_id, text=f"{header}\n{content}"))
            if isinstance(turn, dict) and bool(turn.get("has_answer")):
                relevant.append(item_id)
    return items, relevant


def locomo_items(row: dict[str, Any]) -> tuple[list[MemoryItem], list[str]]:
    """Expose exact LoCoMo dialogue turns without generated summaries or overlap."""

    runtime = row.get("runtime_input") or {}
    conversation = (runtime.get("context") or {}).get("conversation") or {}
    items: list[MemoryItem] = []
    for session_key, turns in conversation.items():
        if not session_key.startswith("session_") or not isinstance(turns, list):
            continue
        date = str(conversation.get(f"{session_key}_date_time") or "")
        for index, turn in enumerate(turns):
            dia_id = normalize_locomo_id(str(turn.get("dia_id") or f"{session_key}:{index}"))
            speaker = str(turn.get("speaker") or turn.get("role") or "speaker")
            text = str(turn.get("text") or turn.get("content") or "")
            items.append(
                MemoryItem(
                    item_id=dia_id,
                    text=f"Conversation memory | date={date} | speaker={speaker}\n{text}",
                )
            )
    relevant = normalize_locomo_evidence(runtime.get("evidence") or [])
    return items, relevant


def normalize_locomo_evidence(raw_values: Iterable[Any]) -> list[str]:
    values: list[str] = []
    for raw in raw_values:
        values.extend(re.findall(r"D:?\d+:\d+", str(raw)))
    return [normalize_locomo_id(value) for value in values]


def normalize_locomo_id(value: str) -> str:
    return re.sub(r"^D:(\d+:\d+)$", r"D\1", value.strip())


def perltqa_items(row: dict[str, Any]) -> tuple[list[MemoryItem], list[str]]:
    """Expose native PerLTQA records while avoiding duplicated profile prose."""

    runtime = row.get("runtime_input") or {}
    memory = runtime.get("person_memory") or {}
    person = str(runtime.get("person") or "the user")
    items: list[MemoryItem] = []

    profile = _mapping(memory.get("profile"))
    for field, value in profile.items():
        items.append(
            MemoryItem(
                item_id=f"profile:{field}",
                text=f"Profile memory for {person}\n{field}: {_render_value(value)}",
            )
        )

    for section in ("social_relationship", "events", "dialogues"):
        records = _mapping(memory.get(section))
        for record_id, value in records.items():
            items.append(
                MemoryItem(
                    item_id=f"{section}:{record_id}",
                    text=f"{section.replace('_', ' ').title()} memory for {person}\n{_render_value(value)}",
                )
            )

    section = str(runtime.get("section") or "")
    reference = runtime.get("reference_memory")
    if section == "profile":
        relevant = [f"profile:{str(reference)}"] if reference is not None else []
    else:
        relevant = [f"{section}:{record_id}" for record_id in _reference_ids(reference)]
    return items, relevant


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {str(key): val for key, val in value.items()}
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return {}
        if isinstance(parsed, dict):
            return {str(key): val for key, val in parsed.items()}
    return {}


def _reference_ids(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return [value]
        if isinstance(parsed, (list, tuple)):
            return [str(item) for item in parsed]
        return [str(parsed)]
    return []


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
