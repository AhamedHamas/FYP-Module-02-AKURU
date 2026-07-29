from __future__ import annotations

import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

try:
    from .pipeline import get_top3_results
except ImportError:  # Supports running `python backend/server.py` locally.
    from pipeline import get_top3_results


def serialize_candidate(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": item["rank"],
        "sentence": item["sentence"],
        "score": round(float(item["final_score"]), 6),
        "segmentation": round(float(item["segmentation_confidence"]), 6),
        "dictionary": round(float(item["dictionary_score"]), 6),
        "frequency": round(float(item["word_frequency_score"]), 6),
        "context": round(float(item.get("context_score", 0.0)), 6),
        "correction": round(float(item["error_correction_score"]), 6),
        "corrections": item.get("corrections_applied", []),
    }


class AkuruHandler(BaseHTTPRequestHandler):
    server_version = "Akuru/1.0"

    def send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/top3":
            self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > 32_000:
                raise ValueError("Input is too long.")
            payload = json.loads(self.rfile.read(content_length) or b"{}")
            text = str(payload.get("text", "")).strip()
            if not text:
                raise ValueError("Enter a continuous Sinhala string.")

            candidates = [serialize_candidate(item) for item in get_top3_results(text)]
            self.send_json({"input": text, "candidates": candidates})
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            print(f"Inference error: {exc}", file=sys.stderr)
            self.send_json(
                {"error": "The inference pipeline could not process this line."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self.send_json({"status": "ok"})
            return
        self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[akuru] {self.address_string()} - {format % args}")


def create_server(host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    """Create the API server using explicit values or environment configuration."""
    resolved_host = host if host is not None else os.environ.get("AKURU_HOST", "127.0.0.1")
    resolved_port = port if port is not None else int(os.environ.get("AKURU_PORT", "8000"))
    return ThreadingHTTPServer((resolved_host, resolved_port), AkuruHandler)


def main() -> None:
    host = os.environ.get("AKURU_HOST", "127.0.0.1")
    port = int(os.environ.get("AKURU_PORT", "8000"))
    print("Loading Akuru inference assets…")
    print(f"Akuru is ready at http://{host}:{port}")
    create_server(host, port).serve_forever()


if __name__ == "__main__":
    main()
