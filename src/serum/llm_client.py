"""OpenAI-compatible LLM helpers for SERUM.

This module intentionally keeps only a thin wrapper. The research logic should
live in the readout pipeline modules, not inside client plumbing.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

from json_repair import repair_json
from openai import OpenAI


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/api.yaml"

_PACING_LOCK = threading.Lock()
_MIN_REQUEST_INTERVAL = 1.0
_RETRY_JITTER_RATIO = 0.25
_NEXT_REQUEST_START = 0.0


class ProviderContentFlaggedError(RuntimeError):
    """Raised when an upstream provider blocks a request before generation."""


class EmptyCompletionError(RuntimeError):
    """Raised when a provider reports success but returns no answer text."""


def configure_request_pacing(*, min_interval: float, retry_jitter_ratio: float) -> None:
    """Configure one process-wide limiter shared by method and judge clients."""

    if min_interval < 0:
        raise ValueError("min_interval must be non-negative")
    if retry_jitter_ratio < 0:
        raise ValueError("retry_jitter_ratio must be non-negative")
    global _MIN_REQUEST_INTERVAL, _RETRY_JITTER_RATIO, _NEXT_REQUEST_START
    with _PACING_LOCK:
        _MIN_REQUEST_INTERVAL = float(min_interval)
        _RETRY_JITTER_RATIO = float(retry_jitter_ratio)
        _NEXT_REQUEST_START = 0.0


def request_pacing_config() -> dict[str, float]:
    with _PACING_LOCK:
        return {
            "min_request_interval_sec": _MIN_REQUEST_INTERVAL,
            "retry_jitter_ratio": _RETRY_JITTER_RATIO,
        }


def _wait_for_request_slot() -> None:
    """Reserve a globally spaced request start without holding the lock while sleeping."""

    global _NEXT_REQUEST_START
    with _PACING_LOCK:
        now = time.monotonic()
        scheduled = max(now, _NEXT_REQUEST_START)
        _NEXT_REQUEST_START = scheduled + _MIN_REQUEST_INTERVAL
    delay = scheduled - now
    if delay > 0:
        time.sleep(delay)


def _create_completion(client: OpenAI, **kwargs: Any) -> Any:
    _wait_for_request_slot()
    response = client.chat.completions.create(**kwargs)
    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = str(getattr(message, "content", None) or "").strip()
        if not content:
            reasoning = str(getattr(message, "reasoning_content", None) or "")
            raise EmptyCompletionError(
                f"provider returned empty answer text (reasoning_len={len(reasoning)})"
            )
    return response


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        retry_after_ms = headers.get("retry-after-ms")
        if retry_after_ms is not None:
            return max(0.0, float(retry_after_ms) / 1000.0)
        retry_after = headers.get("retry-after")
        if retry_after is not None:
            return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        return None
    return None


def make_client(
    config_path: Path = DEFAULT_CONFIG,
    *,
    timeout: float = 180.0,
    config_section: str = "api",
) -> OpenAI:
    env_prefix = "OPENAI" if config_section == "api" else config_section.upper()
    api_key = os.environ.get(f"{env_prefix}_API_KEY")
    base_url = os.environ.get(f"{env_prefix}_BASE_URL")
    if api_key and base_url:
        return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
    if not config_path.exists():
        raise RuntimeError(
            "Missing LLM credentials. Set OPENAI_API_KEY and OPENAI_BASE_URL, "
            f"or create {config_path} from configs/api.example.yaml."
        )
    api = parse_simple_yaml_api(config_path, section=config_section)
    return OpenAI(api_key=api["api_key"], base_url=api["base_url"], timeout=timeout, max_retries=0)


def chat_completion_create(
    client: OpenAI,
    *,
    retries: int = 8,
    retry_sleep: float = 8.0,
    disable_thinking: bool = True,
    **kwargs: Any,
) -> Any:
    """Call chat completions with retry and GLM thinking disabled when supported."""

    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            if not disable_thinking:
                return _create_completion(client, **kwargs)
            request_kwargs = dict(kwargs)
            model_name = str(request_kwargs.get("model") or "").lower()
            if model_name.startswith("gpt-5.4"):
                # GPT-5.4 defaults to no reasoning. The configured OpenAI-compatible
                # relay returns an empty answer when reasoning_effort="none" is sent
                # explicitly, so omit both GPT and GLM-specific thinking controls.
                return _create_completion(client, **request_kwargs)
            if model_name.startswith("gpt-5"):
                request_kwargs.setdefault("reasoning_effort", "none")
                try:
                    return _create_completion(client, **request_kwargs)
                except TypeError:
                    request_kwargs.pop("reasoning_effort", None)
                    return _create_completion(client, **request_kwargs)
                except Exception as exc:
                    message = str(exc).lower()
                    if "reasoning_effort" not in message and "unsupported" not in message:
                        raise
                    request_kwargs.pop("reasoning_effort", None)
                    return _create_completion(client, **request_kwargs)
            if model_name.startswith("qwen/"):
                extra_body = dict(request_kwargs.pop("extra_body", {}) or {})
                extra_body.setdefault("enable_thinking", False)
                try:
                    return _create_completion(client, extra_body=extra_body, **request_kwargs)
                except TypeError:
                    return _create_completion(client, **kwargs)
                except Exception as exc:
                    message = str(exc).lower()
                    if (
                        "enable_thinking" not in message
                        and "extra" not in message
                        and "unsupported" not in message
                    ):
                        raise
                    return _create_completion(client, **kwargs)
            extra_body = dict(request_kwargs.pop("extra_body", {}) or {})
            extra_body.setdefault("thinking", {"type": "disabled"})
            try:
                return _create_completion(client, extra_body=extra_body, **request_kwargs)
            except TypeError:
                return _create_completion(client, **kwargs)
            except Exception as exc:
                message = str(exc).lower()
                if "thinking" not in message and "extra" not in message and "unsupported" not in message:
                    raise
                return _create_completion(client, **kwargs)
        except Exception as exc:
            message = str(exc).lower()
            if "flagged for possible cybersecurity risk" in message:
                raise ProviderContentFlaggedError(str(exc)) from exc
            last_exc = exc
            if attempt >= max(1, retries) - 1:
                raise
            backoff = retry_sleep * (2**attempt)
            retry_after = _retry_after_seconds(exc) or 0.0
            jitter = random.uniform(0.0, backoff * _RETRY_JITTER_RATIO)
            sleep = max(backoff, retry_after) + jitter
            print(f"[llm retry] attempt={attempt + 1} sleep={sleep:.1f}s error={exc}", flush=True)
            time.sleep(sleep)
    raise RuntimeError("unreachable retry state") from last_exc


def extract_message_text(response: Any) -> tuple[str, dict[str, Any]]:
    choice = response.choices[0]
    message = choice.message
    content = str(getattr(message, "content", None) or "").strip()
    reasoning = str(getattr(message, "reasoning_content", None) or "")
    usage = getattr(response, "usage", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(completion_details, "reasoning_tokens", None)
    meta = {
        "finish_reason": getattr(choice, "finish_reason", None),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "reasoning_tokens": reasoning_tokens,
    }
    return content, meta


def complete_text(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    response_format: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if response_format:
        kwargs["response_format"] = response_format
    response = chat_completion_create(client, **kwargs)
    text, meta = extract_message_text(response)
    if not text:
        raise RuntimeError(f"empty_generation: {meta}")
    return text, meta


def complete_json(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> tuple[Any, str, dict[str, Any]]:
    raw, meta = complete_text(
        client,
        model=model,
        system=system,
        user=user,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    try:
        obj = _parse_json_object_strict(raw)
    except json.JSONDecodeError:
        obj = _repair_json_object(raw)
        meta = {**meta, "json_repaired": True}
    return obj, raw, meta


def parse_json_object(raw: str) -> Any:
    try:
        return _parse_json_object_strict(raw)
    except json.JSONDecodeError:
        return _repair_json_object(raw)


def _parse_json_object_strict(raw: str) -> Any:
    text = strip_fences(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def _repair_json_object(raw: str) -> Any:
    repaired = repair_json(strip_fences(raw), return_objects=True)
    if not isinstance(repaired, (dict, list)):
        raise json.JSONDecodeError("JSON repair did not produce an object", str(raw), 0)
    return repaired


def strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_simple_yaml_api(path: Path, *, section: str = "api") -> dict[str, str]:
    api: dict[str, str] = {}
    in_api = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not raw.startswith((" ", "\t")) and line.endswith(":"):
            in_api = line == f"{section}:"
            continue
        if in_api and ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            if key in {"api_key", "base_url"}:
                api[key] = value.strip().strip("'\"")
    if not api.get("api_key") or not api.get("base_url"):
        raise RuntimeError(f"Missing {section}.api_key/base_url in {path}")
    return api
