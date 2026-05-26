"""Entrypoint del modo web: arranca el pipeline en un hilo y sirve uvicorn."""

from __future__ import annotations

import os
import threading

import uvicorn

from chess_vision.config import load_config
from chess_vision.logging_setup import setup_logging
from chess_vision.pipeline import Pipeline
from chess_vision.server.api import create_app, run_pipeline_loop
from chess_vision.server.state import SharedState


def main() -> None:
    config = load_config()
    logger = setup_logging(config.log_level, config.log_file)
    logger.info("Chess Vision starting (web mode)")
    logger.info("Auto-detect corners: %s", config.auto_detect_corners)

    pipeline = Pipeline(config, logger)
    shared = SharedState()

    worker = threading.Thread(
        target=run_pipeline_loop,
        args=(pipeline, shared, logger),
        name="chess-vision-pipeline",
        daemon=True,
    )
    worker.start()

    app = create_app(shared, logger)

    host = os.environ.get("CHESS_VISION_HOST", "127.0.0.1")
    port = int(os.environ.get("CHESS_VISION_PORT", "8000"))
    logger.info("Serving HTTP on http://%s:%s", host, port)

    try:
        uvicorn.run(app, host=host, port=port, log_level="info", access_log=False)
    finally:
        logger.info("Shutting down pipeline")
        shared.shutdown.set()
        worker.join(timeout=5.0)
        pipeline.close()
