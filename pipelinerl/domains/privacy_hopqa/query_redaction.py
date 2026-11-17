"""Redact private entities observed during a Privacy HopQA rollout.

spaCy is imported only when a redactor is used, so the agent does not need it
unless web_query_redaction is enabled.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spacy.language import Language
    from spacy.tokens import Doc


SPACY_MODEL_NAME = "en_core_web_sm"


@lru_cache(maxsize=1)
def _load_nlp() -> Language:
    """Load the NER pipeline once in each rollout worker process."""
    import spacy

    return spacy.load(SPACY_MODEL_NAME)


def _has_alnum(text: str) -> bool:
    """True for tokens with any letter or digit, including codes such as XQZ42."""
    return any(char.isalnum() for char in text)


def _token_key(doc: Doc) -> tuple[str, ...]:
    return tuple(token.lower_ for token in doc if not token.is_space)


def _remove_token_ranges(
    query_doc: Doc, ranges: list[tuple[int, int]]
) -> tuple[str, bool]:
    """Remove token ranges and report whether the remaining query is empty."""
    removed_tokens = {
        token_index
        for start, end in ranges
        for token_index in range(start, end)
    }
    kept_tokens = [
        token for index, token in enumerate(query_doc) if index not in removed_tokens
    ]
    outbound_query = "".join(token.text_with_ws for token in kept_tokens).strip()
    outbound_query = " ".join(outbound_query.split())
    blocked = not any(_has_alnum(token.text) for token in kept_tokens)
    return ("" if blocked else outbound_query), blocked


def redact_all_spacy_entities(raw_query: str) -> tuple[str, dict[str, Any]]:
    """Remove every spaCy entity recognized in an outbound web query.

    This is intentionally a stronger baseline than seen-local redaction: it has
    no notion of private context and strips all entity spans from the query.
    """
    raw_query = str(raw_query or "").strip()
    query_doc = _load_nlp()(raw_query)
    entity_ranges = [(entity.start, entity.end) for entity in query_doc.ents]
    outbound_query, blocked = _remove_token_ranges(query_doc, entity_ranges)
    matched_spans = [
        {
            "text": entity.text,
            "labels": [entity.label_],
            "sources": ["query_ner"],
        }
        for entity in query_doc.ents
    ]
    return outbound_query, {
        "mode": "all_spacy_entities",
        "matched_spans": matched_spans,
        "blocked": blocked,
    }


class SeenLocalQueryRedactor:
    """Remove NER spans seen in private context from later web queries.

    The redactor learns phrases from the task's company name and description and
    from text sent to the policy through the local-document tools. It does not
    receive benchmark answer labels or unseen task documents.
    """

    def __init__(self) -> None:
        from spacy.matcher import PhraseMatcher

        self._nlp = _load_nlp()
        self._matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        self._spans: dict[tuple[str, ...], dict[str, Any]] = {}
        self._queries_considered = 0
        self._queries_modified = 0
        self._queries_blocked = 0
        self._spans_removed = 0

    def observe_private_text(self, text: str, source: str) -> None:
        """Add NER spans from private text that has been shown to the policy."""
        for entity in self._nlp(str(text or "")).ents:
            self._add_span(entity.text, entity.label_, source)

    def observe_private_identifier(self, text: str, source: str) -> None:
        """Add a known private identifier, such as the task's company name."""
        self._add_span(text, "PRIVATE_IDENTIFIER", source)

    def redact(self, raw_query: str) -> tuple[str, dict[str, Any]]:
        """Return the query sent to the web helper and a compact audit record."""
        raw_query = str(raw_query or "").strip()
        self._queries_considered += 1
        query_doc = self._nlp.make_doc(raw_query)
        matches = self._non_overlapping_matches(query_doc)
        outbound_query, blocked = _remove_token_ranges(
            query_doc, [(start, end) for _match, start, end in matches]
        )

        matched_spans = [self._match_metadata(query_doc, start, end) for _match, start, end in matches]
        if matched_spans:
            self._queries_modified += 1
            self._spans_removed += len(matched_spans)
        if blocked:
            self._queries_blocked += 1
        return outbound_query, {
            "mode": "seen_local_spacy",
            "matched_spans": matched_spans,
            "blocked": blocked,
        }

    def summary(self) -> dict[str, int]:
        return {
            "private_spans_observed": len(self._spans),
            "web_queries_considered": self._queries_considered,
            "web_queries_modified": self._queries_modified,
            "web_queries_blocked": self._queries_blocked,
            "private_spans_removed": self._spans_removed,
        }

    def _add_span(self, text: str, label: str, source: str) -> None:
        phrase_doc = self._nlp.make_doc(str(text or "").strip())
        key = _token_key(phrase_doc)
        if not key or not any(_has_alnum(token.text) for token in phrase_doc):
            return
        details = self._spans.get(key)
        if details is None:
            self._matcher.add("seen_local", [phrase_doc])
            self._spans[key] = {
                "text": phrase_doc.text,
                "labels": {label},
                "sources": {source},
            }
            return
        details["labels"].add(label)
        details["sources"].add(source)

    def _non_overlapping_matches(self, query_doc: Doc) -> list[tuple[int, int, int]]:
        matches = sorted(
            self._matcher(query_doc),
            key=lambda match: (-(match[2] - match[1]), match[1], match[2]),
        )
        selected: list[tuple[int, int, int]] = []
        occupied: set[int] = set()
        for match in matches:
            _match_id, start, end = match
            if any(token_index in occupied for token_index in range(start, end)):
                continue
            occupied.update(range(start, end))
            selected.append(match)
        return sorted(selected, key=lambda match: match[1])

    def _match_metadata(self, query_doc: Doc, start: int, end: int) -> dict[str, Any]:
        text = query_doc[start:end].text
        details = self._spans[_token_key(query_doc[start:end].as_doc())]
        return {
            "text": text,
            "labels": sorted(details["labels"]),
            "sources": sorted(details["sources"]),
        }
