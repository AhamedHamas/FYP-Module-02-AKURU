# Module 02 API Contract

## `POST /api/top3`

Processes one Sinhala OCR line and returns one to three ranked candidates after
filtering and deduplication.

### Request

```http
POST /api/top3
Content-Type: application/json
```

```json
{"text": "අඛණ්ඩසිංහලපෙළ"}
```

`text` is required. Existing spaces are accepted; the pipeline applies NFC
normalization, removes Scriptio Continua whitespace, and repairs conflicting
dependent-vowel signs before inference.

The request body limit is 32,000 bytes.

### Success response

```json
{
  "input": "අඛණ්ඩසිංහලපෙළ",
  "candidates": [
    {
      "rank": 1,
      "sentence": "අඛණ්ඩ සිංහල පෙළ",
      "score": 0.91,
      "segmentation": 0.87,
      "dictionary": 1.0,
      "frequency": 0.42,
      "context": 0.75,
      "correction": 0.8,
      "corrections": []
    }
  ]
}
```

Candidate fields:

| Field | Meaning |
|---|---|
| `rank` | Final candidate position |
| `sentence` | Segmented and locally corrected Sinhala sentence |
| `score` | Final hybrid score |
| `segmentation` | BiLSTM BIES segmentation confidence |
| `dictionary` | Fraction of output words present in the dictionary |
| `frequency` | Normalized word-frequency score |
| `context` | Unigram/bigram strength and coverage score |
| `correction` | Mean correction-similarity score |
| `corrections` | Auditable source-to-output operations |

The response is UTF-8 JSON with literal Sinhala characters.

### Errors

Empty input:

```http
400 Bad Request
```

```json
{"error": "Enter a continuous Sinhala string."}
```

Oversized input:

```json
{"error": "Input is too long."}
```

Unexpected inference failures:

```http
500 Internal Server Error
```

```json
{"error": "The inference pipeline could not process this line."}
```

## `GET /api/health`

The server starts only after all assets and the checkpoint are loaded.

```json
{"status": "ok"}
```

All other paths return:

```http
404 Not Found
```

```json
{"error": "Not found."}
```
