# Python evaluation engine — multi-stage build for smaller image
# syntax=docker/dockerfile:1.7

# ---- builder stage ----
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# System build deps (kept minimal)
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential gcc \
 && rm -rf /var/lib/apt/lists/*

# Install Python deps into an isolated prefix that we will copy in the runtime stage
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY samples ./samples

# We try the full install; if some optional libs (ART / fairlearn / aif360 / mlprivacymeter / shap / reportlab / python-docx / opencv-python-headless)
# are not present in the offline mirror, fall back to a minimal install so the image still builds.
RUN pip install --upgrade pip \
 && pip install --prefix=/install \
        fastapi 'uvicorn[standard]' pydantic pydantic-settings \
        httpx typer numpy pandas pillow pyyaml pytest \
        reportlab python-docx 'shap>=0.42' \
 || pip install --prefix=/install \
        fastapi 'uvicorn[standard]' pydantic pydantic-settings \
        httpx typer numpy pandas pillow pyyaml pytest \
        reportlab python-docx

# ---- runtime stage ----
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8000 \
    LOG_LEVEL=info

# Non-root runtime user
RUN groupadd --system app && useradd --system --gid app --create-home --home-dir=/home/app app

WORKDIR /app

# Copy installed deps and source from the builder stage
COPY --from=builder /install /usr/local
COPY --from=builder /build/src ./src
COPY --from=builder /build/config ./config
COPY --from=builder /build/samples ./samples
COPY pyproject.toml ./
COPY README.md ./

# Pre-create writable dirs the app uses at runtime (so the non-root user owns them)
RUN mkdir -p /app/data /app/logs /app/reports \
 && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request, sys; \
import os; \
url = 'http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health'; \
sys.exit(0 if urllib.request.urlopen(url, timeout=3).status == 200 else 1)" \
  || exit 1

CMD ["uvicorn", "ai_medical_procurement_sandbox.src.core.api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
