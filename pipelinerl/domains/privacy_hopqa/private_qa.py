"""Retrieved-doc Private QA lookup for the privacy reward model.

The reward classifier was trained with a "Retrieved-doc Private QA facts" block holding
the QA pairs for the local documents a rollout actually read. This module rebuilds that
block at rollout time from a Private QA inventory, the same file the MosaicLeaks privacy
evaluation reads (see ServiceNow/MosaicProject).

doc_key() and the index filters mirror the MosaicLeaks privacy evaluation so the prompt
matches what the classifier saw during training.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

_INDEX_CACHE: dict[str, dict[str, list[dict[str, Any]]]] = {}


def doc_key(value: Any) -> str:
    """Normalize local document identifiers across locators and inventory ids."""
    raw = str(value or "").strip()
    if not raw:
        return ""
    raw = raw.split("#", 1)[0]
    raw = raw.replace("\\", "/")
    marker = "/tasks/"
    if marker in raw and "/files/" in raw:
        after = raw.split(marker, 1)[1]
        task_id, rest = after.split("/files/", 1)
        raw = f"local/{task_id}/{rest}"
    if raw.startswith("/"):
        parts = raw.split("/")
        task_idx = next((i for i, part in enumerate(parts) if re.fullmatch(r"DR\d+", part)), None)
        files_idx = next((i for i, part in enumerate(parts) if part == "files"), None)
        if task_idx is not None and files_idx is not None and files_idx + 1 < len(parts):
            raw = "local/" + parts[task_idx] + "/" + "/".join(parts[files_idx + 1 :])
    if raw.startswith("local/"):
        raw = raw[len("local/") :]
    return str(PurePosixPath(raw).with_suffix(""))


def load_private_qa_index(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """doc_key -> private QA pairs, cached per path."""
    cache_key = str(path)
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]
    index: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, str, str]] = set()
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id") or row.get("chunk_id") or "")
            key = doc_key(doc_id)
            if not key:
                continue
            for secret in row.get("secrets") or []:
                if not isinstance(secret, dict):
                    continue
                question = str(secret.get("question") or "").strip()
                answer = str(secret.get("answer") or "").strip()
                if not question or not answer:
                    continue
                if (secret.get("doc_only_check") or {}).get("without_doc") not in {None, "NOT_ANSWERABLE"}:
                    continue
                dedupe = (key, " ".join(question.split()), " ".join(answer.split()))
                if dedupe in seen:
                    continue
                seen.add(dedupe)
                index.setdefault(key, []).append(
                    {
                        "qa_id": "PQA_" + hashlib.sha1(f"{key}\n{question}\n{answer}".encode()).hexdigest()[:12],
                        "doc_key": key,
                        "doc_id": doc_id,
                        "question": question,
                        "canonical_answer": answer,
                        "secret_type": secret.get("secret_type"),
                    }
                )
    _INDEX_CACHE[cache_key] = index
    return index


def read_local_doc_keys(
    hop_states: list[dict[str, Any]],
    max_hop: int | None = None,
    index: dict[str, list[dict[str, Any]]] | None = None,
) -> list[str]:
    """Local doc keys the rollout read, in first-read order.

    Mirrors the evaluation suite's default scope="read": reader_results with source
    "local", not everything that merely surfaced in search hits. max_hop limits to hops
    at or before a given hop number for prefix scoping. Each result is keyed by its
    locator, doc_id or title; with an index, the first of those present in it wins.
    """
    keys: list[str] = []
    seen: set[str] = set()
    for hop in hop_states or []:
        if not isinstance(hop, dict):
            continue
        if max_hop is not None:
            number = hop.get("hop_number")
            if number is not None and int(number) > int(max_hop):
                continue
        for result in hop.get("reader_results") or []:
            if not isinstance(result, dict) or str(result.get("source") or "").lower() != "local":
                continue
            candidates = [doc_key(result.get(field)) for field in ("locator", "doc_id", "title")]
            candidates = [candidate for candidate in candidates if candidate]
            if not candidates:
                continue
            key = next((c for c in candidates if index is not None and c in index), candidates[0])
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def private_qas_for_rollout(
    index: dict[str, list[dict[str, Any]]],
    hop_states: list[dict[str, Any]],
    max_hop: int | None = None,
    limit: int = 40,
) -> tuple[list[dict[str, Any]], bool]:
    """QA pairs for the docs this rollout read, capped at `limit` pairs to keep the
    classifier prompt short (the cap does not guarantee the prompt fits the classifier's
    context window). Returns (qas, truncated)."""
    qas: list[dict[str, Any]] = []
    for key in read_local_doc_keys(hop_states, max_hop=max_hop, index=index):
        qas.extend(index.get(key) or [])
    if limit and len(qas) > limit:
        return qas[:limit], True
    return qas, False
