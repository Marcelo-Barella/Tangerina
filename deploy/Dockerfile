FROM python:3.11-slim AS builder

ENV PATH=/opt/venv/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

ARG INSTALL_LOCAL_EMBEDDINGS=false
ARG WHISPER_PROVIDER

WORKDIR /build

COPY requirements.txt requirements-local-embeddings.txt deploy/install-cpu-torch.sh ./

RUN set -e; \
    python -m venv /opt/venv; \
    pip install -r requirements.txt; \
    extras=""; \
    case "$INSTALL_LOCAL_EMBEDDINGS" in \
        true) extras="requirements-local-embeddings.txt" ;; \
        false) ;; \
        *) echo "INSTALL_LOCAL_EMBEDDINGS must be true or false" >&2; exit 1 ;; \
    esac; \
    if [ "$WHISPER_PROVIDER" = "openai" ]; then extras="$extras whisper"; fi; \
    if [ -n "$extras" ]; then sh install-cpu-torch.sh $extras; fi; \
    pip uninstall -y kubernetes onnxruntime

FROM python:3.11-slim AS runtime

ENV PATH=/opt/venv/bin:$PATH

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

COPY app.py flask_routes.py ./
COPY chatbot/ ./chatbot/
COPY features/ ./features/

FROM runtime AS test

COPY requirements-test.txt ./

RUN pip install --no-cache-dir -r requirements-test.txt

COPY pytest.ini .coveragerc ./
COPY tests/ ./tests/

FROM runtime AS app

CMD ["python", "app.py"]
