FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        stockfish \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.7 /uv /uvx /usr/local/bin/

WORKDIR /app
ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
COPY main.py ./
RUN uv sync --frozen --no-dev

COPY config/ config/

ENV PATH="/app/.venv/bin:${PATH}" \
    CHESS_VISION_HOST=0.0.0.0 \
    CHESS_VISION_PORT=8000

EXPOSE 8000

CMD ["chess-vision-web"]
