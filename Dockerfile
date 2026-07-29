FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AKURU_HOST=0.0.0.0 \
    AKURU_PORT=8000 \
    AKURU_ASSET_ROOT=/app/assets

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 600 --retries 10 -r requirements.txt \
    && groupadd --system akuru \
    && useradd --system --gid akuru --home-dir /app akuru

COPY --chown=akuru:akuru backend ./backend
COPY --chown=akuru:akuru assets ./assets

USER akuru

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)" || exit 1

CMD ["python", "-m", "backend.server"]
