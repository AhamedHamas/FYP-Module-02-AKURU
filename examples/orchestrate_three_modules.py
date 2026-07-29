#!/usr/bin/env python3
"""Reference-only synchronous integration for Modules 01, 02, and 03.

This script is not started by the Module 02 container. It demonstrates the
contract expected from the team-level orchestrator using only Python's standard
library.
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


MODULE01_URL = os.environ.get("MODULE01_URL", "http://module01:8000").rstrip("/")
MODULE02_URL = os.environ.get("MODULE02_URL", "http://module02:8000").rstrip("/")
MODULE03_URL = os.environ.get("MODULE03_URL", "").rstrip("/")
MODULE01_TIMEOUT_SECONDS = float(os.environ.get("MODULE01_TIMEOUT_SECONDS", "120"))
MODULE02_TIMEOUT_SECONDS = float(os.environ.get("MODULE02_TIMEOUT_SECONDS", "60"))
MODULE03_TIMEOUT_SECONDS = float(os.environ.get("MODULE03_TIMEOUT_SECONDS", "10"))


class IntegrationError(RuntimeError):
    """Raised when a neighboring module rejects or cannot process a request."""


def decode_error_body(body: bytes) -> str:
    """Return a readable error from either FastAPI string or array details."""
    if not body:
        return "No response body."
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body.decode("utf-8", errors="replace")
    detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
    if isinstance(detail, str):
        return detail
    return json.dumps(detail, ensure_ascii=False)


def request_json(request: Request, timeout: float) -> dict[str, Any]:
    """Execute an HTTP request and decode a JSON object response."""
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as exc:
        raise IntegrationError(
            f"{request.full_url} returned HTTP {exc.code}: "
            f"{decode_error_body(exc.read())}"
        ) from exc
    except URLError as exc:
        raise IntegrationError(f"Could not reach {request.full_url}: {exc.reason}") from exc

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IntegrationError(f"{request.full_url} returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise IntegrationError(f"{request.full_url} returned a non-object JSON response.")
    return payload


def get_json(url: str, timeout: float) -> dict[str, Any]:
    return request_json(Request(url, method="GET"), timeout)


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    return request_json(request, timeout)


def wait_for_module01(timeout_seconds: float = 120.0) -> None:
    """Wait until Module 01 reports that its OCR model is loaded."""
    deadline = time.monotonic() + timeout_seconds
    last_error = "Module 01 has not responded."
    while time.monotonic() < deadline:
        try:
            health = get_json(f"{MODULE01_URL}/health", timeout=5)
            if health.get("status") == "ok" and health.get("model_loaded") is True:
                return
            last_error = f"Health response was not ready: {health}"
        except IntegrationError as exc:
            last_error = str(exc)
        time.sleep(2)
    raise IntegrationError(f"Module 01 did not become ready: {last_error}")


def encode_multipart_file(image_path: Path) -> tuple[bytes, str]:
    """Build a multipart body containing one field named `file`."""
    boundary = f"----akuru-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    file_bytes = image_path.read_bytes()
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; '
            f'filename="{image_path.name}"\r\n'
        ).encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        file_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def process_image_with_module01(image_path: Path) -> dict[str, Any]:
    body, content_type = encode_multipart_file(image_path)
    query = urlencode({"ocr": "true"})
    request = Request(
        f"{MODULE01_URL}/process?{query}",
        data=body,
        method="POST",
        headers={"Content-Type": content_type},
    )
    return request_json(request, MODULE01_TIMEOUT_SECONDS)


def call_module02(text: str) -> dict[str, Any]:
    return post_json(
        f"{MODULE02_URL}/api/top3",
        {"text": text},
        MODULE02_TIMEOUT_SECONDS,
    )


def build_module03_payload(
    ocr_response: dict[str, Any],
    process_line: Callable[[str], dict[str, Any]],
    *,
    batch_id: str | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Map a Module 01 response and line processor into the Module 03 contract."""
    batch_id = batch_id or str(uuid.uuid4())
    document_id = document_id or str(uuid.uuid4())
    size = ocr_response.get("size") if isinstance(ocr_response.get("size"), dict) else {}
    raw_lines = ocr_response.get("lines")
    if not isinstance(raw_lines, list):
        raise IntegrationError("Module 01 response is missing the lines array.")

    results: list[dict[str, Any]] = []
    for line in raw_lines:
        if not isinstance(line, dict) or "id" not in line:
            raise IntegrationError("Module 01 returned a line without an id.")
        source_line_number = line["id"]
        line_id = f"{document_id}:{source_line_number}"
        text = str(line.get("text", "")).strip()
        base_result: dict[str, Any] = {
            "line_id": line_id,
            "source_line_number": source_line_number,
            "input": text,
            "ocr": {
                "confidence": line.get("confidence"),
                "y0": line.get("y0"),
                "y1": line.get("y1"),
            },
        }

        if not text:
            base_result.update({
                "status": "error",
                "error": {
                    "code": "empty_ocr_text",
                    "message": "Module 01 returned an empty OCR line.",
                },
            })
            results.append(base_result)
            continue

        try:
            module02_response = process_line(text)
            candidates = module02_response.get("candidates")
            if not isinstance(candidates, list):
                raise IntegrationError("Module 02 response is missing candidates.")
            base_result.update({
                "status": "success",
                "candidates": candidates[:3],
            })
        except Exception as exc:
            base_result.update({
                "status": "error",
                "error": {
                    "code": "module02_inference_failed",
                    "message": str(exc),
                },
            })
        results.append(base_result)

    return {
        "batch_id": batch_id,
        "document_id": document_id,
        "module": "module02",
        "filename": ocr_response.get("filename", ""),
        "ocr_checkpoint": ocr_response.get("checkpoint", ""),
        "image_size": {
            "width": size.get("width"),
            "height": size.get("height"),
        },
        "results": results,
    }


def send_to_module03(payload: dict[str, Any]) -> dict[str, Any]:
    if not MODULE03_URL:
        raise IntegrationError("Set MODULE03_URL before running the orchestrator.")
    return post_json(
        f"{MODULE03_URL}/api/v1/segmentation-batches",
        payload,
        MODULE03_TIMEOUT_SECONDS,
    )


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {Path(sys.argv[0]).name} IMAGE_PATH", file=sys.stderr)
        return 2

    image_path = Path(sys.argv[1]).expanduser().resolve()
    if not image_path.is_file():
        print(f"Image not found: {image_path}", file=sys.stderr)
        return 2

    try:
        wait_for_module01()
        ocr_response = process_image_with_module01(image_path)
        payload = build_module03_payload(ocr_response, call_module02)
        send_to_module03(payload)
    except IntegrationError as exc:
        print(f"Integration failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
