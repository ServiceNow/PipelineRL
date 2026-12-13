import json
import threading
import time

import pytest

from pipelinerl.streams import (
    FileStreamReader,
    FileStreamWriter,
    SingleStreamSpec,
    read_jsonl_stream,
    stream_dir,
    stream_file,
)


def _stream_path(spec: SingleStreamSpec):
    path = stream_file(stream_dir(spec.exp_path, spec.topic, spec.instance, spec.partition), 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _read_in_thread(spec: SingleStreamSpec, n: int):
    results, errors = [], []

    def target():
        try:
            with FileStreamReader(spec) as reader:
                for item in reader.read():
                    results.append(item)
                    if len(results) == n:
                        return
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, results, errors


def test_round_trip_non_ascii(tmp_path):
    spec = SingleStreamSpec(exp_path=tmp_path, topic="t")
    items = [{"i": i, "text": "Let’s check √2 ≈ 1.414 — done ✓"} for i in range(3)]
    with FileStreamWriter(spec, mode="w") as writer:
        for item in items:
            writer.write(item)

    thread, results, errors = _read_in_thread(spec, len(items))
    thread.join(timeout=10)
    assert not errors
    assert results == items


def test_reader_waits_when_line_ends_inside_multibyte_character(tmp_path):
    # The writer has written a full line and only part of the next one, and the part
    # stops in the middle of "’" (e2 80 99). The reader must wait for the rest of the
    # line instead of failing with UnicodeDecodeError.
    spec = SingleStreamSpec(exp_path=tmp_path, topic="t")
    path = _stream_path(spec)
    first = (json.dumps({"i": 0}) + "\n").encode("utf-8")
    second = (json.dumps({"i": 1, "text": "it’s"}, ensure_ascii=False) + "\n").encode("utf-8")
    split = second.index("’".encode("utf-8")) + 1
    path.write_bytes(first + second[:split])

    thread, results, errors = _read_in_thread(spec, 2)
    time.sleep(0.5)
    assert not errors
    assert results == [{"i": 0}]

    with open(path, "ab") as f:
        f.write(second[split:])
    thread.join(timeout=10)
    assert not errors
    assert results == [{"i": 0}, {"i": 1, "text": "it’s"}]


def test_complete_garbage_line_still_raises_json_error(tmp_path):
    # FileStreamReader retries on JSONDecodeError (e.g. a line of NUL bytes seen while the
    # file is being written), so a complete bad line must keep raising that error.
    path = tmp_path / "0.jsonl"
    path.write_bytes(b"\x00\x00\x00\x00\x00\x00\n")
    with open(path, "rb") as f, pytest.raises(json.JSONDecodeError):
        next(read_jsonl_stream(f))
