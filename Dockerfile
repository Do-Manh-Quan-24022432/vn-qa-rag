FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra app --extra docker

COPY configs ./configs
COPY data/tiny ./data/tiny
COPY src ./src
COPY app ./app
COPY scripts ./scripts

RUN uv sync --frozen --no-dev --extra app --extra docker && mkdir -p data/processed outputs/eval_logs

EXPOSE 8000 8501

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
