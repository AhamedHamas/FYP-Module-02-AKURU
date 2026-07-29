from __future__ import annotations

import json
import unittest
from pathlib import Path

from examples.orchestrate_three_modules import (
    IntegrationError,
    build_module03_payload,
    decode_error_body,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class IntegrationContractTests(unittest.TestCase):
    def load_fixture(self, name: str) -> dict:
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))

    def test_module01_lines_map_to_existing_module03_contract(self) -> None:
        module01 = self.load_fixture("module01_response.json")
        expected = self.load_fixture("module03_payload.json")
        calls: list[str] = []

        def process_line(text: str) -> dict:
            calls.append(text)
            if len(calls) == 2:
                raise IntegrationError("Example inference failure.")
            return {"input": text, "candidates": expected["results"][0]["candidates"]}

        actual = build_module03_payload(
            module01,
            process_line,
            batch_id="batch-001",
            document_id="document-001",
        )
        self.assertEqual(actual, expected)
        self.assertEqual(calls, [line["text"] for line in module01["lines"]])

    def test_empty_ocr_result_is_a_successful_empty_batch(self) -> None:
        response = {
            "filename": "empty.png",
            "size": {"width": 100, "height": 50},
            "line_count": 0,
            "lines": [],
            "checkpoint": "best_real.pt",
        }
        payload = build_module03_payload(
            response,
            lambda _: self.fail("No line should be processed."),
            batch_id="batch-empty",
            document_id="document-empty",
        )
        self.assertEqual(payload["results"], [])
        self.assertEqual(payload["filename"], "empty.png")

    def test_empty_line_is_preserved_as_explicit_error(self) -> None:
        response = {
            "filename": "leaf.png",
            "size": {"width": 100, "height": 50},
            "lines": [{"id": 1, "text": "", "confidence": None, "y0": 0, "y1": 10}],
            "checkpoint": "best_real.pt",
        }
        payload = build_module03_payload(
            response,
            lambda _: self.fail("Empty text should not be submitted."),
            batch_id="batch-1",
            document_id="document-1",
        )
        self.assertEqual(payload["results"][0]["status"], "error")
        self.assertEqual(payload["results"][0]["error"]["code"], "empty_ocr_text")

    def test_module01_error_detail_supports_string_and_array(self) -> None:
        self.assertEqual(
            decode_error_body(b'{"detail":"Empty upload."}'),
            "Empty upload.",
        )
        array_message = decode_error_body(
            b'{"detail":[{"type":"missing","loc":["body","file"]}]}'
        )
        self.assertIn('"type": "missing"', array_message)


if __name__ == "__main__":
    unittest.main()
