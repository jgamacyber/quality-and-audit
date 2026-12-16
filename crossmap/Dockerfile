# Ambiente reprodutível do projeto (CPU). A imagem com GPU para os LLMs entra na Fase 3.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git make poppler-utils && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.5.*
WORKDIR /work
COPY requirements.lock pyproject.toml README.md ./
COPY src ./src
RUN uv venv -p 3.13 .venv && uv pip sync --python .venv/bin/python requirements.lock \
    && uv pip install --python .venv/bin/python -e . --no-deps
COPY . .
CMD ["make", "all"]
