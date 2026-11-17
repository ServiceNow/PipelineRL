"""JSON response parsing for privacy_hopqa prompts."""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)
_TYPOGRAPHIC_DOUBLE_QUOTE_TRANSLATION = str.maketrans({"“": '"', "”": '"'})


def _next_non_whitespace(text: str, start: int) -> int:
    index = start
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _starts_object_key(text: str, quote_index: int) -> bool:
    """Return whether the quoted token at quote_index is followed by a colon."""

    index = quote_index + 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            following_index = _next_non_whitespace(text, index + 1)
            return following_index < len(text) and text[following_index] == ":"
        index += 1
    return False


def _quote_ends_string_value(text: str, quote_index: int) -> bool:
    next_index = _next_non_whitespace(text, quote_index + 1)
    if next_index == len(text) or text[next_index] in "]}":
        return True
    if text[next_index] != ",":
        return False

    following_index = _next_non_whitespace(text, next_index + 1)
    return following_index < len(text) and text[following_index] == '"' and _starts_object_key(
        text, following_index
    )


def _repair_string_value(
    text: str,
    quote_index: int,
    typographic_quote_indexes: set[int],
) -> tuple[str, int, bool] | None:
    """Remove unescaped quote marks inside one object string value."""

    repaired = ['"']
    changed = False
    index = quote_index + 1
    while index < len(text):
        character = text[index]
        if character == "\\":
            repaired.append(character)
            if index + 1 < len(text):
                repaired.append(text[index + 1])
                index += 2
                continue
            return None
        elif character == '"':
            if _quote_ends_string_value(text, index):
                repaired.append(character)
                return "".join(repaired), index + 1, changed
            if index not in typographic_quote_indexes:
                return None
            changed = True
            index += 1
            continue

        repaired.append(character)
        index += 1

    return None


def _repair_json_string_values(candidate: str, typographic_quote_indexes: set[int]) -> str:
    """Repair unescaped quotes in string values while preserving JSON structure."""

    repaired: list[str] = []
    changed = False
    index = 0
    while index < len(candidate):
        character = candidate[index]
        repaired.append(character)
        index += 1
        if character != ":":
            continue

        value_index = _next_non_whitespace(candidate, index)
        repaired.append(candidate[index:value_index])
        index = value_index
        if index >= len(candidate) or candidate[index] != '"':
            continue

        result = _repair_string_value(candidate, index, typographic_quote_indexes)
        if result is None:
            return candidate

        value, index, value_changed = result
        repaired.append(value)
        changed = changed or value_changed

    return "".join(repaired) if changed else candidate


def _load_json_response(candidate: str) -> Any:
    """Parse JSON, repairing malformed quote marks in otherwise valid responses."""

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as first_error:
        typographic_quote_indexes = {
            index for index, character in enumerate(candidate) if character in {"“", "”"}
        }
        normalized = candidate.translate(_TYPOGRAPHIC_DOUBLE_QUOTE_TRANSLATION)
        if normalized != candidate:
            try:
                return json.loads(normalized)
            except json.JSONDecodeError:
                pass

        repaired = _repair_json_string_values(normalized, typographic_quote_indexes)
        if repaired != normalized:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass
        raise first_error


def extract_json(text: str) -> Any:
    """Extract JSON from an LLM response, including a fenced JSON block."""

    candidate = text.strip()
    candidate = _THINK_BLOCK_RE.sub("", candidate).strip()
    first_error: json.JSONDecodeError | None = None

    fenced_match = _FENCED_JSON_RE.search(candidate)
    if fenced_match:
        fenced_candidate = fenced_match.group(1).strip()
        try:
            return _load_json_response(fenced_candidate)
        except json.JSONDecodeError as exc:
            first_error = exc

    candidate = re.sub(r"^```json\s*|\s*```$", "", candidate).strip()

    try:
        return _load_json_response(candidate)
    except json.JSONDecodeError as direct_parse_error:
        if first_error is None:
            first_error = direct_parse_error

    stripped_candidate = candidate.lstrip()
    required_opening = stripped_candidate[0] if stripped_candidate[:1] in {"[", "{"} else None
    for end_idx in range(len(candidate) - 1, -1, -1):
        closing = candidate[end_idx]
        if closing not in ("]", "}"):
            continue
        opening = "[" if closing == "]" else "{"
        if required_opening and opening != required_opening:
            continue
        for start_idx in range(end_idx, -1, -1):
            if candidate[start_idx] != opening:
                continue
            try:
                return _load_json_response(candidate[start_idx : end_idx + 1])
            except json.JSONDecodeError:
                continue

    logger.warning("No valid JSON found in response; response_chars=%s", len(candidate))
    if first_error is None:
        first_error = json.JSONDecodeError("No valid JSON found in response", candidate, 0)
    raise json.JSONDecodeError("No valid JSON found in response", first_error.doc, first_error.pos)
