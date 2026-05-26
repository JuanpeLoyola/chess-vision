"""FastAPI app: endpoints + worker thread del pipeline.

Endpoints:
  GET  /                  → index.html
  GET  /static/{file}     → assets estáticos
  GET  /stream.mjpg       → MJPEG del frame original (con bboxes/HUD)
  GET  /board.mjpg        → MJPEG de la vista rectificada
  GET  /api/state         → snapshot JSON del estado
  GET  /api/events        → SSE con cambios del estado
  POST /api/command       → comando puntual (toggle_turn, rebase, ...)
  POST /api/corners       → registrar click de esquina
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import time
from pathlib import Path
from typing import Callable, Dict

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from chess_vision.pipeline import FrameResult, Pipeline
from chess_vision.server.schemas import (
    CommandRequest,
    CommandResponse,
    CornerClickRequest,
    SettingsRequest,
    StateResponse,
)
from chess_vision.server.state import SharedState


_STATIC_DIR = Path(__file__).resolve().parent / "static"
_JPEG_QUALITY = 80
_MJPEG_FRAME_INTERVAL_S = 1.0 / 30.0
_SSE_POLL_INTERVAL_S = 0.2

# Mapa de comandos "action" → callable que recibe el Pipeline.
_COMMANDS: Dict[str, Callable[[Pipeline], None]] = {
    "toggle_turn": lambda p: p.toggle_turn(),
    "toggle_bboxes": lambda p: p.toggle_bboxes(),
    "rebase": lambda p: p.rebase(),
    "reset": lambda p: p.reset(),
    "redetect_corners": lambda p: p.redetect_corners(),
    "save_pgn": lambda p: p.save_pgn(),
}


def _result_to_state(result: FrameResult) -> dict:
    return {
        "status": result.status,
        "fen": result.fen,
        "last_move": result.last_move,
        "suggestion": result.suggestion,
        "eval": result.eval,
        "is_stable": result.is_stable,
        "in_sync": result.in_sync,
        "side_to_move": result.side_to_move,
        "moves": result.moves,
        "show_bboxes": result.show_bboxes,
        "corners_locked": result.corners_locked,
        "castling_rights": result.castling_rights,
        "en_passant_allowed": result.en_passant_allowed,
    }


def run_pipeline_loop(
    pipeline: Pipeline,
    shared: SharedState,
    logger: logging.Logger,
) -> None:
    """Bucle del pipeline en un hilo separado.

    Drena la cola de comandos al inicio de cada iteración, ejecuta `step()`
    y publica los frames codificados + el estado en `SharedState`.
    """
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]
    while not shared.shutdown.is_set():
        try:
            while True:
                cmd = shared.command_queue.get_nowait()
                try:
                    cmd(pipeline)
                except Exception:
                    logger.exception("Pipeline command failed")
        except queue.Empty:
            pass

        try:
            result = pipeline.step()
        except Exception:
            logger.exception("Pipeline step crashed")
            time.sleep(0.1)
            continue

        ok1, buf1 = cv2.imencode(".jpg", result.frame_disp, encode_params)
        ok2, buf2 = cv2.imencode(".jpg", result.board_view, encode_params)

        with shared.lock:
            if ok1:
                shared.latest_orig_jpeg = buf1.tobytes()
            if ok2:
                shared.latest_board_jpeg = buf2.tobytes()
            shared.latest_state = _result_to_state(result)


def create_app(shared: SharedState, logger: logging.Logger | None = None) -> FastAPI:
    """Crea la aplicación FastAPI atada al `SharedState` dado."""
    del logger  # reservado para futuros middlewares; las rutas no lo usan
    app = FastAPI(title="Chess Vision", docs_url="/api/docs")

    _NO_CACHE = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
    }

    if _STATIC_DIR.exists():
        app.mount(
            "/static",
            StaticFiles(directory=_STATIC_DIR),
            name="static",
        )

    @app.middleware("http")
    async def _no_cache_static(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static") or request.url.path == "/":
            for k, v in _NO_CACHE.items():
                response.headers[k] = v
        return response

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(404, "index.html not found")
        return FileResponse(index_path)

    def _mjpeg_response(getter: Callable[[], "bytes | None"]) -> StreamingResponse:
        boundary = "frame"

        async def gen():
            while True:
                buf = getter()
                if buf is None:
                    await asyncio.sleep(0.05)
                    continue
                yield (
                    f"--{boundary}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(buf)}\r\n\r\n"
                ).encode("ascii") + buf + b"\r\n"
                await asyncio.sleep(_MJPEG_FRAME_INTERVAL_S)

        return StreamingResponse(
            gen(),
            media_type=f"multipart/x-mixed-replace; boundary={boundary}",
        )

    @app.get("/stream.mjpg", include_in_schema=False)
    def stream_orig() -> StreamingResponse:
        return _mjpeg_response(shared.get_orig_jpeg)

    @app.get("/board.mjpg", include_in_schema=False)
    def stream_board() -> StreamingResponse:
        return _mjpeg_response(shared.get_board_jpeg)

    @app.get("/api/state", response_model=StateResponse)
    def get_state() -> dict:
        snap = shared.snapshot_state()
        if not snap:
            raise HTTPException(503, "Pipeline not ready")
        return snap

    @app.get("/api/events", include_in_schema=False)
    def state_events() -> StreamingResponse:
        async def gen():
            last_payload: str | None = None
            # Send an initial event immediately so clients have state.
            while True:
                snap = shared.snapshot_state()
                payload = json.dumps(snap, sort_keys=True, default=str)
                if payload != last_payload:
                    yield f"event: state\ndata: {payload}\n\n"
                    last_payload = payload
                else:
                    # heartbeat keep-alive every few seconds
                    yield ": ping\n\n"
                await asyncio.sleep(_SSE_POLL_INTERVAL_S)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/api/command", response_model=CommandResponse)
    def post_command(req: CommandRequest) -> CommandResponse:
        fn = _COMMANDS.get(req.action)
        if fn is None:
            raise HTTPException(400, f"unknown action: {req.action}")
        shared.push_command(fn)
        return CommandResponse(ok=True, detail=req.action)

    @app.post("/api/corners", response_model=CommandResponse)
    def post_corner(req: CornerClickRequest) -> CommandResponse:
        x, y = req.x, req.y
        shared.push_command(lambda p: p.add_corner_click(x, y))
        return CommandResponse(ok=True, detail=f"corner ({x},{y})")

    @app.post("/api/settings", response_model=CommandResponse)
    def post_settings(req: SettingsRequest) -> CommandResponse:
        payload = req.model_dump(exclude_none=True)
        if not payload:
            raise HTTPException(400, "empty settings payload")
        shared.push_command(lambda p: p.apply_settings(payload))
        return CommandResponse(ok=True, detail="settings")

    return app
