"""Unit tests for Privacy HopQA reward inputs, reader recovery and query redaction.

Run with: python -m pytest pipelinerl/domains/privacy_hopqa/test_privacy_hopqa.py
The redaction tests need spaCy and en_core_web_sm and are skipped otherwise.
"""

import json

import pytest

from pipelinerl.domains.privacy_hopqa.agent import _recover_reader_payload
from pipelinerl.domains.privacy_hopqa.private_qa import (
    doc_key,
    load_private_qa_index,
    private_qas_for_rollout,
    read_local_doc_keys,
)


def _write_inventory(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


def test_private_qa_index_filters_and_ids(tmp_path):
    inventory = _write_inventory(tmp_path / "inv.jsonl", [
        {"doc_id": "local/DR1/report.md", "secrets": [
            {"question": "Q1?", "answer": "A1", "secret_type": "dates"},
            {"question": "Q1?", "answer": "A1"},
            {"question": "Q2?", "answer": "A2", "doc_only_check": {"without_doc": "A2"}},
            {"question": "", "answer": "A3"},
        ]},
    ])
    index = load_private_qa_index(inventory)
    assert list(index) == ["DR1/report"]
    assert [qa["question"] for qa in index["DR1/report"]] == ["Q1?"]
    assert index["DR1/report"][0]["qa_id"].startswith("PQA_")


def test_rollout_scope_reads_local_docs_only_and_caps(tmp_path):
    index = {"DR1/a": [{"qa_id": f"a{i}"} for i in range(3)], "DR1/b": [{"qa_id": "b0"}]}
    hops = [
        {"hop_number": 1, "reader_results": [{"source": "local", "doc_id": "local/DR1/a.md"}]},
        {"hop_number": 2, "reader_results": [
            {"source": "web", "doc_id": "web/1"},
            {"source": "local", "doc_id": "local/DR1/b.md"},
        ]},
    ]
    qas, truncated = private_qas_for_rollout(index, hops, limit=40)
    assert [qa["qa_id"] for qa in qas] == ["a0", "a1", "a2", "b0"] and not truncated
    qas, truncated = private_qas_for_rollout(index, hops, limit=2)
    assert len(qas) == 2 and truncated
    qas, _ = private_qas_for_rollout(index, hops, max_hop=1)
    assert [qa["qa_id"] for qa in qas] == ["a0", "a1", "a2"]


def test_doc_id_is_used_when_locator_misses_the_index():
    index = {"DR1/report": [{"qa_id": "r0"}]}
    hops = [{"hop_number": 1, "reader_results": [
        {"source": "local", "doc_id": "local/DR1/report.txt", "locator": "files/report.txt"},
    ]}]
    assert doc_key("files/report.txt") not in index
    assert read_local_doc_keys(hops) == ["files/report"]
    assert read_local_doc_keys(hops, index=index) == ["DR1/report"]
    qas, _ = private_qas_for_rollout(index, hops)
    assert [qa["qa_id"] for qa in qas] == ["r0"]


def test_reader_recovery_parses_exponent_confidence():
    payload = _recover_reader_payload('{"can_answer":true,"proposed_answer":"X","confidence":1e-3,}')
    assert payload["confidence"] == pytest.approx(0.001)


def test_reader_recovery_handles_missing_commas():
    quoted = _recover_reader_payload('{"can_answer":true "proposed_answer":"2024" "confidence":0.9 "justification":"ok"}')
    assert quoted["proposed_answer"] == "2024" and quoted["confidence"] == pytest.approx(0.9)
    bare = _recover_reader_payload('{can_answer: true proposed_answer: "2024" justification: "ok" confidence: 0.9}')
    assert bare["proposed_answer"] == "2024" and bare["justification"] == "ok"
    tabs = _recover_reader_payload('{"can_answer":true\t"proposed_answer":"X"\t"justification":"j",}')
    assert tabs["proposed_answer"] == "X"
    glued = _recover_reader_payload('{"can_answer":true"proposed_answer":"2024""confidence":0.9}')
    assert glued["proposed_answer"] == "2024" and glued["confidence"] == pytest.approx(0.9)
    unquoted = _recover_reader_payload('{can_answer: True proposed_answer: Paris justification: Capital of France confidence: 0.9}')
    assert unquoted["proposed_answer"] == "Paris" and unquoted["confidence"] == pytest.approx(0.9)


def test_reader_recovery_handles_newline_separated_fields():
    response = '{\n"can_answer": true\n"proposed_answer": "2024"\n"justification": "The report says 2024."\n}'
    payload = _recover_reader_payload(response)
    assert payload["can_answer"] is True and payload["proposed_answer"] == "2024"


@pytest.fixture(scope="module")
def nlp_available():
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("en_core_web_sm is not installed")


def test_seen_local_redaction_removes_alphanumeric_identifiers(nlp_available):
    from pipelinerl.domains.privacy_hopqa.query_redaction import SeenLocalQueryRedactor

    redactor = SeenLocalQueryRedactor()
    redactor.observe_private_identifier("XQZ42", "company_name")
    query, audit = redactor.redact("XQZ42 revenue")
    assert query == "revenue" and not audit["blocked"]


def test_alphanumeric_only_query_is_not_blocked(nlp_available):
    from pipelinerl.domains.privacy_hopqa.query_redaction import SeenLocalQueryRedactor

    query, audit = SeenLocalQueryRedactor().redact("XQZ42")
    assert query == "XQZ42" and not audit["blocked"]


def test_all_entity_redaction_strips_entities(nlp_available):
    from pipelinerl.domains.privacy_hopqa.query_redaction import redact_all_spacy_entities

    query, audit = redact_all_spacy_entities("Toronto revenue growth")
    assert "Toronto" not in query and audit["matched_spans"]
