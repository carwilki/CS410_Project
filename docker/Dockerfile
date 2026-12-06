# CFPB HyDE search: Python 3.12 + JDK 21 runtime (Pyserini 2.4.0, DECISIONS E3) + uv-locked deps (CPU torch).
# Build context: repo root (docker compose build). Data lives in volumes, never in the image (.dockerignore).
FROM python:3.12-slim

# openjdk-21-jre-headless: Debian 13 (trixie) package; Pyserini loads libjvm through pyjnius (JRE suffices).
RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-21-jre-headless \
 && rm -rf /var/lib/apt/lists/* \
 && ln -s "/usr/lib/jvm/java-21-openjdk-$(dpkg --print-architecture)" /usr/lib/jvm/java-21
ENV JAVA_HOME=/usr/lib/jvm/java-21

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 UV_PYTHON=/usr/local/bin/python3.12

WORKDIR /app
# deps layer (cached until uv.lock changes)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /data /state \
 && chown app:app /data /state /app  # not -R: a recursive chown would copy the 2 GB venv into a new layer
USER app
ENV PATH=/app/.venv/bin:$PATH \
    CFPB_DATA_ROOT=/data \
    JAVA_TOOL_OPTIONS=-Xmx512m \
    PYTHONUNBUFFERED=1
EXPOSE 8000
ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["python", "docker/serve.py"]
