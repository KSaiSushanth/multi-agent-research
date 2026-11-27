"""Small, dependency-free helpers for dealing with LLM JSON output."""

from __future__ import annotations

import json
import re
from typing import Any

_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        # Drop the opening fence line and the closing fence.
        text = re.sub(r"^\s*```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def _balanced_slice(text: str, open_ch: str, close_ch: str) -> str | None:
    """Return the first balanced ``open_ch ... close_ch`` block, if any."""
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def parse_json(raw: str | None) -> Any | None:
    """Best-effort parse of a JSON object/array from an LLM response.

    Handles fenced code blocks, leading prose, trailing commas and stray
    trailing text. Returns ``None`` when no valid JSON can be recovered.
    """
    if not raw:
        return None

    candidates: list[str] = []
    text = _strip_fences(raw)
    candidates.append(text)

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        block = _balanced_slice(text, open_ch, close_ch)
        if block:
            candidates.append(block)

    for candidate in candidates:
        for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                return json.loads(attempt)
            except (json.JSONDecodeError, ValueError):
                continue
    return None


def as_list(value: Any) -> list:
    """Normalise a value that should be a list (LLMs sometimes return a str)."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return [value]


def as_text(value: Any, default: str = "") -> str:
    """Coerce an LLM-provided scalar into a clean string."""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "; ".join(as_text(item) for item in value if as_text(item))
    if isinstance(value, dict):
        for key in ("text", "claim", "finding", "summary", "description", "note"):
            if key in value:
                return as_text(value[key])
        return "; ".join(f"{k}: {as_text(v)}" for k, v in value.items())
    return str(value).strip()


def as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def truncate(text: str, limit: int) -> str:
    """Trim text to ``limit`` characters on a word boundary."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip() + " …"


def source_ids_in(text: str) -> list[str]:
    """Extract source IDs (S1, S2, ...) referenced anywhere in ``text``."""
    return sorted({m.group(0) for m in re.finditer(r"\bS\d+\b", text or "")}, key=_id_key)


def _id_key(source_id: str) -> tuple[int, str]:
    digits = re.sub(r"\D", "", source_id)
    return (int(digits) if digits else 0, source_id)
