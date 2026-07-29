# Akuru Module 02 API

Self-contained Sinhala Scriptio Continua segmentation and error-correction
service. It accepts one recognized OCR line and returns up to three ranked word
segmentations with transparent component scores and correction details.

Module 02 is intentionally stateless. It does not poll, store jobs, or call
Module 01 or Module 03. A team-level orchestrator performs those calls
synchronously as described in [docs/INTEGRATION.md](docs/INTEGRATION.md).

## API

```http
POST /api/top3
Content-Type: application/json
```

```json
{"text": "අරලුවතුරබොන්න"}
```

```json
{
  "input": "අරලුවතුරබොන්න",
  "candidates": [
    {
      "rank": 1,
      "sentence": "අරළු වතුර බොන්න",
      "score": 0.295918,
      "segmentation": 0.9999,
      "dictionary": 0.666667,
      "frequency": 0.2,
      "context": 0.1,
      "correction": 0.8,
      "corrections": []
    }
  ]
}
```

See [docs/API.md](docs/API.md) for the complete contract.

## Docker quick start

```bash
docker build -t akuru-module02-api:1.0.0 .
docker run --rm --name akuru-module02 -p 8005:8000 akuru-module02-api:1.0.0
```

Check readiness:

```bash
curl http://localhost:8005/api/health
```

Run inference:

```bash
curl -X POST http://localhost:8005/api/top3 \
  -H "Content-Type: application/json" \
  -d '{"text":"අරලුවතුරබොන්න"}'
```

Alternatively:

```bash
docker compose up --build
```

Module 02 uses host port `8005` and container port `8000`. Module 01 owns host
ports `8001`–`8004`; port `8004` is deliberately not used by Module 02.

## Local development

Python 3.12 is required. Linux and Docker install the official PyTorch
`2.13.0+cpu` wheel; non-Linux development installs PyTorch `2.13.0`. NumPy
`2.3.5` and `regex` `2026.7.19` are pinned for reproducibility.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m backend.server
```

The local default URL is `http://127.0.0.1:8000`. To match Docker:

```bash
AKURU_HOST=0.0.0.0 AKURU_PORT=8000 python -m backend.server
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AKURU_HOST` | `127.0.0.1` | HTTP bind address |
| `AKURU_PORT` | `8000` | HTTP container/local port |
| `AKURU_ASSET_ROOT` | Repository `assets/` | Runtime asset directory |

The Docker image sets:

```env
AKURU_HOST=0.0.0.0
AKURU_PORT=8000
AKURU_ASSET_ROOT=/app/assets
```

## Runtime assets

The service requires exactly nine pipeline assets. Their sizes and SHA-256
checksums are recorded in [assets/manifest.json](assets/manifest.json).
Startup fails with the missing relative filename and expected absolute location
when an asset cannot be found.

The repository does not require notebooks, training corpora, Google Drive,
Google Colab, external model downloads, or files from the original workspace.

## Repository layout

```text
backend/    REST server and inference pipeline
assets/     Checkpoint, vocabularies, dictionary, context, and confusion matrix
tests/      Asset, pipeline, API, and integration-contract tests
examples/   Reference team-level synchronous orchestrator
docs/       API and three-module integration contracts
```

## Troubleshooting

- **Missing asset:** confirm `AKURU_ASSET_ROOT` points to the directory that
  contains `bilstm/`, `dictionary/`, `context/`, and `error_correction/`.
- **Port already in use:** Module 02 is assigned host port `8005`; stop the
  existing listener or choose a different host-side mapping while leaving the
  container port at `8000`.
- **Container starting:** PyTorch and the model load before the server begins
  accepting requests. Wait for the Docker health check.
- **Sinhala looks incorrect in a terminal:** inspect the JSON in a browser,
  editor, or UI with a Sinhala-capable shaping engine. The API sends UTF-8.

## License

Copyright (c) 2026. All rights reserved. See [LICENSE](LICENSE).
