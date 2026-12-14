"""Public callable and result types used by SERUM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class BranchOutput:
    """One answer produced by the host agent."""

    branch_id: str
    text: str
    status: str = "ok"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SerumResult:
    """The selected answer and a machine-readable readout audit."""

    selected_branch_id: str
    selected_text: str
    branches: list[BranchOutput]
    audit: dict[str, Any]


AnswerFn = Callable[[list[str], str], BranchOutput]
JsonCompleteFn = Callable[..., tuple[Any, str, dict[str, Any]]]
