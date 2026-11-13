FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /uvx /bin/

WORKDIR /app

# System libraries CadQuery / OpenCASCADE / VTK need at import time
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libxrender1 libxext6 libsm6 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Install dependencies (cached layer, only rebuilt when the lockfile changes)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

# Copy the project into the image
COPY . /app

# Install the project itself
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Agent settings, frozen with your commit (README: Configuration). After code freeze, the values in
# your handed-over <team>.env replace these.
# ENV OPENAI_BASE_URL=http://<your Brev instance>:8000/v1 \
#     OPENAI_API_KEY=<your vLLM --api-key> \
#     OPENAI_MODEL=<model>
# The API key is NOT in the image: it comes from the handed-over <team>.env.
ENV OPENAI_BASE_URL=https://api.anthropic.com/v1/ \
    OPENAI_MODEL=claude-sonnet-5-5 \
    LLM_ESCALATE_MODEL=claude-opus-5-5 \
    LLM_ESCALATE_MAX=1 \
    LLM_CHAINS=scratch,hull,scratch,hull \
    LLM_MAX_ITERS=5 \
    LLM_MAX_TOKENS=32000

CMD ["python", "scripts/main.py"]
