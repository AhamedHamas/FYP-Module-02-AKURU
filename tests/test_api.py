from __future__ import annotations

import json
import threading
import unittest
from http.client import HTTPConnection

from backend.server import AkuruHandler, create_server


class ApiContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        content_type: str = "application/json",
    ) -> tuple[int, bytes, dict[str, str]]:
        connection = HTTPConnection("127.0.0.1", self.port, timeout=60)
        headers = {"Content-Type": content_type} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        response_body = response.read()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        connection.close()
        return response.status, response_body, response_headers

    def post_json(self, payload: object) -> tuple[int, bytes, dict[str, str]]:
        return self.request(
            "POST",
            "/api/top3",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def test_health_contract(self) -> None:
        status, body, _ = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok"})

    def test_top3_contract_and_utf8_response(self) -> None:
        input_text = "අරලුවතුරබොන්න"
        status, body, headers = self.post_json({"text": input_text})
        payload = json.loads(body.decode("utf-8"))

        self.assertEqual(status, 200)
        self.assertEqual(payload["input"], input_text)
        self.assertGreaterEqual(len(payload["candidates"]), 1)
        self.assertLessEqual(len(payload["candidates"]), 3)
        self.assertIn("අරළු", payload["candidates"][0]["sentence"])
        self.assertIn(input_text.encode("utf-8"), body)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(
            set(payload["candidates"][0]),
            {
                "rank",
                "sentence",
                "score",
                "segmentation",
                "dictionary",
                "frequency",
                "context",
                "correction",
                "corrections",
            },
        )

    def test_empty_input_returns_bad_request(self) -> None:
        status, body, _ = self.post_json({"text": "   "})
        self.assertEqual(status, 400)
        self.assertEqual(
            json.loads(body),
            {"error": "Enter a continuous Sinhala string."},
        )

    def test_malformed_json_returns_bad_request(self) -> None:
        status, body, _ = self.request("POST", "/api/top3", b"{bad json")
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))

    def test_oversized_input_returns_bad_request(self) -> None:
        status, body, _ = self.post_json({"text": "අ" * 33_000})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body), {"error": "Input is too long."})

    def test_unknown_route_returns_json_not_found(self) -> None:
        status, body, _ = self.request("GET", "/")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "Not found."})


if __name__ == "__main__":
    unittest.main()
