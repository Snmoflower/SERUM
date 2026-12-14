"""Small execution helpers shared by SERUM modules."""

from __future__ import annotations

import time
from concurrent.futures import Future
from typing import Any


def timed(
    ledger: list[dict[str, Any]],
    stage: str,
    kind: str,
    fn: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    entry: dict[str, Any] = {"stage": stage, "kind": kind}
    started = time.time()
    try:
        result = fn(*args, **kwargs)
        entry["status"] = "ok"
        return result
    except Exception as exc:
        entry["status"] = "error"
        entry["error"] = repr(exc)[:300]
        raise
    finally:
        entry["elapsed_sec"] = round(time.time() - started, 3)
        ledger.append(entry)


def safe_future(future: Future, *, default: Any) -> Any:
    try:
        return future.result()
    except Exception:
        return default
