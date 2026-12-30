import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipelinerl.streams import (
    FileStreamReader,
    FileStreamWriter,
    SingleStreamSpec,
    read_jsonl_stream,
    stream_dir,
    stream_file,
)


class FileStreamTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.stream = SingleStreamSpec(exp_path=Path(self.temp.name), topic="test")
        directory = stream_dir(self.stream.exp_path, self.stream.topic, 0, 0)
        directory.mkdir(parents=True)
        self.path = stream_file(directory, 0)

    def test_multibyte_character_split_across_appends(self):
        first = '{"text":"既存"}\n'.encode("utf-8")
        second = '{"text":"€"}\n'.encode("utf-8")
        start = second.index("€".encode("utf-8"))
        for split in (start + 1, start + 2, len(second) - 1):
            with self.subTest(split=split):
                self.path.write_bytes(first + second[:split])

                def finish_write(_delay):
                    with self.path.open("ab") as writer:
                        writer.write(second[split:])

                with FileStreamReader(self.stream) as reader, patch(
                    "pipelinerl.streams.time.sleep", side_effect=finish_write
                ) as wait:
                    records = reader.read()
                    self.assertEqual(next(records), {"text": "既存"})
                    wait.assert_not_called()
                    self.assertEqual(next(records), {"text": "€"})
                    wait.assert_called_once()

    def test_incomplete_ascii_waits_for_newline(self):
        self.path.write_bytes(b'{"n":1}')

        def finish_write(_delay):
            with self.path.open("ab") as writer:
                writer.write(b'\n{"n":2}\n')

        with FileStreamReader(self.stream) as reader, patch(
            "pipelinerl.streams.time.sleep", side_effect=finish_write
        ) as wait:
            records = reader.read()
            self.assertEqual(next(records), {"n": 1})
            self.assertEqual(next(records), {"n": 2})
            wait.assert_called_once()

    def test_completed_invalid_utf8_retries_from_byte_offset_then_fails(self):
        first = '{"text":"既存"}\n'.encode("utf-8")
        self.path.write_bytes(first + b'{"text":"\xe2"}\n')
        with FileStreamReader(self.stream) as reader, patch("pipelinerl.streams.time.sleep") as wait:
            records = reader.read()
            self.assertEqual(next(records), {"text": "既存"})
            with self.assertRaises(UnicodeDecodeError) as error:
                next(records)
            self.assertEqual(error.exception.position, len(first))
            self.assertEqual(wait.call_count, 10)

    def test_completed_invalid_json_still_retries_then_fails(self):
        first = '{"text":"既存"}\n'.encode("utf-8")
        self.path.write_bytes(first + b'invalid-json\n')
        with FileStreamReader(self.stream) as reader, patch("pipelinerl.streams.time.sleep") as wait:
            records = reader.read()
            self.assertEqual(next(records), {"text": "既存"})
            with self.assertRaises(json.JSONDecodeError) as error:
                next(records)
            self.assertEqual(error.exception.position, len(first))
            self.assertEqual(wait.call_count, 10)

    def test_recovers_completed_invalid_utf8_from_same_offset(self):
        first = '{"text":"既存"}\n'.encode("utf-8")
        self.path.write_bytes(first + b'{"text":"\xe2"}\n')

        def repair_write(_delay):
            with self.path.open("r+b") as writer:
                writer.seek(len(first))
                writer.write('{"text":"€"}\n{"text":"third"}\n'.encode("utf-8"))
                writer.truncate()

        with FileStreamReader(self.stream) as reader, patch(
            "pipelinerl.streams.time.sleep", side_effect=repair_write
        ) as wait:
            records = reader.read()
            self.assertEqual(next(records), {"text": "既存"})
            self.assertEqual(next(records), {"text": "€"})
            self.assertEqual(next(records), {"text": "third"})
            wait.assert_called_once()

    def test_writer_reader_round_trip_and_crlf(self):
        records = [{"text": "ascii"}, {"text": "€ 日本 😀", "controls": "\n\t\x00"}]
        with FileStreamWriter(self.stream, mode="w") as writer:
            for record in records:
                writer.write(record)
        with self.path.open("ab") as writer:
            writer.write(b'{"crlf":true}\r\n')
        with FileStreamReader(self.stream) as reader, patch("pipelinerl.streams.time.sleep") as wait:
            iterator = reader.read()
            self.assertEqual([next(iterator) for _ in range(3)], records + [{"crlf": True}])
            wait.assert_not_called()

    def test_text_stream_helper_still_accepts_text_io(self):
        iterator = read_jsonl_stream(io.StringIO('{"text":"既存"}\n'))
        self.assertEqual(next(iterator), {"text": "既存"})


if __name__ == "__main__":
    unittest.main()
