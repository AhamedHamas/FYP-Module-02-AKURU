# Three-Module Synchronous Integration

## Architecture

There is no polling and no queue inside Module 02.

```text
Team orchestrator
    │
    ├─ POST image ────────────────► Module 01 /process
    │                               returns OCR lines
    │
    ├─ POST each lines[].text ───► Module 02 /api/top3
    │                               returns ranked candidates
    │
    └─ POST combined batch ──────► Module 03
                                    /api/v1/segmentation-batches
```

Module 02 is stateless and has no neighboring-service URLs.

## Docker addressing

| Service | Host allocation | Docker-internal URL |
|---|---|---|
| Module 01 | One port from `8001`–`8004` | `http://module01:8000` |
| Module 02 | `http://localhost:8005` | `http://module02:8000` |
| Module 03 | Existing team allocation | Configured by `MODULE03_URL` |

Module 02 uses `8005:8000`. Docker service calls must use container port `8000`,
not host port `8005`.

## Module 01 call

Wait for:

```http
GET http://module01:8000/health
```

Continue only when both are true:

```json
{"status": "ok", "model_loaded": true}
```

Submit:

```http
POST http://module01:8000/process?ocr=true
Content-Type: multipart/form-data
```

The multipart field name must be `file`. Use a 120-second timeout and submit
images sequentially because Module 01 serializes CPU inference.

Generate UUID values for `batch_id` and `document_id`. For each returned line,
set:

```text
line_id = <document_id>:<lines[].id>
```

Preserve:

- `filename`
- `size.width` and `size.height`
- `checkpoint`
- `lines[].id`
- `lines[].confidence`
- `lines[].y0` and `lines[].y1`

Module 01 errors contain `detail`, which may be a string or FastAPI validation
array. A `200` response with `line_count: 0` and `lines: []` is a valid
no-text result.

## Module 02 call

For each non-empty OCR line, submit sequentially:

```http
POST http://module02:8000/api/top3
Content-Type: application/json
```

```json
{"text": "<Module 01 lines[].text>"}
```

Keep every returned candidate, up to three. If one line fails, preserve it as
an explicit error and continue with the remaining lines.

## Module 03 payload

Submit the accumulated batch to:

```http
POST <MODULE03_URL>/api/v1/segmentation-batches
Content-Type: application/json
```

```json
{
  "batch_id": "generated-uuid",
  "document_id": "generated-uuid",
  "module": "module02",
  "filename": "leaf.png",
  "ocr_checkpoint": "best_real.pt",
  "image_size": {
    "width": 876,
    "height": 167
  },
  "results": [
    {
      "line_id": "generated-uuid:1",
      "source_line_number": 1,
      "input": "අඛණ්ඩසිංහලපෙළ",
      "ocr": {
        "confidence": 0.8793,
        "y0": 0,
        "y1": 56
      },
      "status": "success",
      "candidates": []
    }
  ]
}
```

Failed line:

```json
{
  "line_id": "generated-uuid:2",
  "source_line_number": 2,
  "input": "...",
  "ocr": {
    "confidence": 0.71,
    "y0": 35,
    "y1": 79
  },
  "status": "error",
  "error": {
    "code": "module02_inference_failed",
    "message": "Module 02 could not process this line."
  }
}
```

For no detected text, submit the same batch envelope with `results: []`.

## Reference implementation

[examples/orchestrate_three_modules.py](../examples/orchestrate_three_modules.py)
demonstrates the complete flow using only Python's standard library. It is not
part of Module 02 startup.

Configure:

```env
MODULE01_URL=http://module01:8000
MODULE02_URL=http://module02:8000
MODULE03_URL=http://module03:<agreed-port>
MODULE01_TIMEOUT_SECONDS=120
MODULE02_TIMEOUT_SECONDS=60
MODULE03_TIMEOUT_SECONDS=10
```

Run from the repository root:

```bash
python examples/orchestrate_three_modules.py /path/to/leaf.png
```
